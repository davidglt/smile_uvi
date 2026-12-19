"""SMILE orbit-file parsing and compact 3D orbit visualization."""

import bisect
import json
import math
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import cv2
from cdflib import CDF, cdfepoch
from PIL import Image, ImageDraw, ImageFilter
import astropy.units as u
from astropy.coordinates import (
    CartesianRepresentation, GCRS, ITRS, GeocentricMeanEcliptic, get_sun,
)
from astropy.time import Time
from astropy.utils import iers


EARTH_RADIUS_KM = 6371.0
ORBIT_DAY_SECONDS = 86400.0
MAX_ORBIT_RENDER_POINTS = 1441


def _utc_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _clock_label(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def select_orbit_product(products, start: datetime, end: datetime):
    """Choose the best GSE OEM product covering the full requested day."""
    priorities = {
        "PRED-ORBIT-GSE": 0,
        "PRED-ORBIT-LT-GSE": 1,
    }
    candidates = []
    for product in products:
        priority = priorities.get(product.get("descriptor", ""))
        if priority is None:
            continue
        try:
            begin = _utc_datetime(product["begin_time"])
            stop = _utc_datetime(product["end_time"])
        except (KeyError, TypeError, ValueError):
            continue
        if begin <= start and stop >= end:
            candidates.append((priority, -begin.timestamp(), product))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def select_nssdc_orbit_product(products, day: date):
    candidates = []
    for product in products:
        if (product.get("product_class") or "").upper() != "MEAS-ORBIT":
            continue
        try:
            product_day = _utc_datetime(product["data_time"]).date()
        except (KeyError, TypeError, ValueError):
            continue
        if product_day == day:
            candidates.append(product)
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda product: product.get("file_version", ""),
    )


def parse_oem_orbit(text: str, day: date, source_filename: str = "") -> dict:
    """Parse an Earth-centered UTC GSE OEM file into day-relative positions."""
    metadata = {}
    data_started = False
    points = []
    start = datetime.combine(day, time.min, tzinfo=timezone.utc)
    stop = start + timedelta(days=1)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("COMMENT"):
            continue
        if line == "META_START":
            continue
        if line == "META_STOP":
            data_started = True
            continue
        if not data_started:
            if "=" in line:
                key, value = line.split("=", 1)
                metadata[key.strip()] = value.strip()
            continue

        fields = line.split()
        if len(fields) < 4:
            continue
        try:
            timestamp = _utc_datetime(fields[0])
            position = tuple(float(value) for value in fields[1:4])
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in position):
            continue
        if start <= timestamp < stop:
            seconds = (timestamp - start).total_seconds()
            points.append([seconds, *position])

    if metadata.get("CENTER_NAME", "").upper() != "EARTH":
        raise ValueError("Orbit OEM file is not Earth-centered.")
    if metadata.get("TIME_SYSTEM", "").upper() != "UTC":
        raise ValueError("Orbit OEM file does not use UTC time.")
    coordinate_frame = metadata.get("REF_FRAME", "").upper()
    if coordinate_frame != "GSE":
        raise ValueError(
            f"Unsupported orbit coordinate frame: {coordinate_frame or 'unknown'}"
        )
    if len(points) < 2:
        raise ValueError(
            f"Orbit OEM file has fewer than two samples for {day.isoformat()}."
        )

    return {
        "date": day.isoformat(),
        "coordinate_frame": coordinate_frame,
        "source_agency": "ESA",
        "source_filename": source_filename,
        "points": points,
    }


def parse_nssdc_orbit_cdf(path: Path, day: date) -> dict:
    """Parse an NSSDC measured-orbit CDF file into day-relative GSE points."""
    cdf = CDF(str(path))
    variables = set(cdf.cdf_info().zVariables)
    if not {"EPOCH", "POSITION_GSE"}.issubset(variables):
        raise ValueError(
            "NSSDC orbit CDF must contain EPOCH and POSITION_GSE."
        )

    position_attributes = cdf.varattsget("POSITION_GSE")
    coordinate_frame = (
        position_attributes.get("COORDINATE_SYSTEM") or ""
    ).upper()
    if coordinate_frame != "GSE":
        raise ValueError(
            f"Unsupported NSSDC orbit coordinate frame: "
            f"{coordinate_frame or 'unknown'}"
        )

    epochs = np.asarray(cdf.varget("EPOCH"))
    positions = np.asarray(cdf.varget("POSITION_GSE"), dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("NSSDC POSITION_GSE must contain 3D vectors.")
    if len(epochs) != len(positions):
        raise ValueError("NSSDC orbit epoch and position counts differ.")

    timestamps = cdfepoch.to_datetime(epochs)
    start = np.datetime64(day.isoformat(), "ns")
    seconds = (
        (timestamps - start)
        .astype("timedelta64[ns]")
        .astype(np.float64)
        / 1_000_000_000
    )
    valid = (
        (seconds >= 0)
        & (seconds < ORBIT_DAY_SECONDS)
        & np.all(np.isfinite(positions), axis=1)
        & np.all(np.abs(positions) < 10_000_000, axis=1)
    )
    indices = np.flatnonzero(valid)
    if len(indices) < 2:
        raise ValueError(
            f"NSSDC orbit CDF has fewer than two valid GSE samples "
            f"for {day.isoformat()}."
        )
    if len(indices) > MAX_ORBIT_RENDER_POINTS:
        sample_indices = np.linspace(
            0,
            len(indices) - 1,
            MAX_ORBIT_RENDER_POINTS,
            dtype=int,
        )
        indices = indices[sample_indices]

    points = [
        [float(seconds[index]), *positions[index].tolist()]
        for index in indices
    ]
    return {
        "date": day.isoformat(),
        "coordinate_frame": coordinate_frame,
        "coverage_start": points[0][0],
        "coverage_end": points[-1][0],
        "product_type": "MEAS-ORBIT",
        "source_agency": "CNSA/NSSDC",
        "source_filename": Path(path).name,
        "points": points,
    }


def video_frame_time(track: dict, frame_index: int, frame_count: int):
    frame_times = track.get("frame_times")
    if frame_times:
        if len(frame_times) != frame_count:
            raise ValueError("Video timestamp count does not match its frames.")
        index = min(max(0, frame_index), frame_count - 1)
        return _utc_datetime(frame_times[index])
    if not track.get("date"):
        return None
    start = _utc_datetime(track["date"])
    index = min(max(0, frame_index), max(0, frame_count - 1))
    return start + timedelta(
        seconds=(index + 0.5) * ORBIT_DAY_SECONDS / max(frame_count, 1)
    )


def _video_frame_seconds(track, frame_index, frame_count):
    timestamp = video_frame_time(track, frame_index, frame_count)
    if timestamp is not None:
        start = _utc_datetime(track["date"])
        return (timestamp - start).total_seconds()
    fraction = min(1.0, max(0.0, frame_index / max(frame_count - 1, 1)))
    return fraction * ORBIT_DAY_SECONDS


def position_for_video_frame(track: dict, frame_index: int, frame_count: int):
    """Interpolate the GSE position corresponding to a video frame."""
    points = track.get("points") or []
    if len(points) < 2:
        return None

    seconds = _video_frame_seconds(track, frame_index, frame_count)
    times = [point[0] for point in points]
    if (
        track.get("product_type") == "MEAS-ORBIT"
        and (seconds < times[0] or seconds > times[-1])
    ):
        return None
    right = bisect.bisect_right(times, seconds)
    if right <= 0:
        return tuple(points[0][1:4])
    if right >= len(points):
        return tuple(points[-1][1:4])

    before = points[right - 1]
    after = points[right]
    span = after[0] - before[0]
    if span <= 0:
        return tuple(before[1:4])
    ratio = (seconds - before[0]) / span
    return tuple(
        before[index] + ratio * (after[index] - before[index])
        for index in range(1, 4)
    )


@lru_cache(maxsize=512)
def earth_fixed_from_gse(timestamp: datetime) -> np.ndarray:
    """Transform GSE directions to Earth-fixed ITRS at the observation UTC."""
    with iers.conf.set_temp("auto_download", False):
        instant = Time(timestamp, scale="utc")
        sun = get_sun(instant).cartesian.xyz.to_value(u.km)
        sun_direction = sun / np.linalg.norm(sun)
        ecliptic_north = GeocentricMeanEcliptic(
            CartesianRepresentation([0, 0, 1] * u.km),
            equinox=instant,
            obstime=instant,
        ).transform_to(GCRS(obstime=instant)).cartesian.xyz.to_value(u.km)
        gse_y = np.cross(ecliptic_north, sun_direction)
        gse_y /= np.linalg.norm(gse_y)
        gse_z = np.cross(sun_direction, gse_y)
        gse_in_gcrs = np.column_stack((sun_direction, gse_y, gse_z))
        return GCRS(
            CartesianRepresentation(gse_in_gcrs * u.km),
            obstime=instant,
        ).transform_to(ITRS(obstime=instant)).cartesian.xyz.to_value(u.km)


def _draw_land_ring(draw, ring, width, height):
    points = []
    offset = 0.0
    previous_longitude = None
    for longitude, latitude in ring:
        original_longitude = longitude
        if previous_longitude is not None:
            difference = original_longitude - previous_longitude
            if difference < -180:
                offset += 360
            elif difference > 180:
                offset -= 360
        longitude = original_longitude + offset
        x = (longitude + 180.0) / 360.0 * (width - 1)
        y = (90.0 - latitude) / 180.0 * (height - 1)
        points.append((int(round(x)), int(round(y))))
        previous_longitude = original_longitude
    for shift in (-width, 0, width):
        draw.polygon(
            [(x + shift, y) for x, y in points],
            fill=255,
        )


@lru_cache(maxsize=1)
def _earth_texture(width=720, height=360):
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    ocean = np.empty((height, width, 3), dtype=np.uint8)
    ocean[:, :, 0] = (5 + 7 * (1.0 - y)).astype(np.uint8)
    ocean[:, :, 1] = (23 + 22 * (1.0 - y)).astype(np.uint8)
    ocean[:, :, 2] = (48 + 48 * (1.0 - y)).astype(np.uint8)
    texture = Image.fromarray(ocean, "RGB")

    land_mask = Image.new("L", (width, height), 0)
    land_draw = ImageDraw.Draw(land_mask)
    land_file = (
        Path(__file__).parent / "assets" / "earth_land.geojson"
    )
    with land_file.open(encoding="utf-8") as handle:
        land_data = json.load(handle)
    for feature in land_data["features"]:
        geometry = feature.get("geometry") or {}
        geometry_type = geometry.get("type")
        coordinates = geometry.get("coordinates") or []
        if geometry_type == "Polygon":
            polygons = [coordinates]
        elif geometry_type == "MultiPolygon":
            polygons = coordinates
        else:
            continue
        for polygon in polygons:
            if polygon:
                _draw_land_ring(
                    land_draw, polygon[0], width, height
                )
    land = np.asarray(land_mask) > 0
    land_color = np.zeros_like(ocean)
    land_color[:, :, 0] = 54
    land_color[:, :, 1] = 132
    land_color[:, :, 2] = 101
    texture_array = np.asarray(texture).copy()
    texture_array[land] = land_color[land]
    texture = Image.fromarray(texture_array, "RGB")

    outline = Image.fromarray(land.astype(np.uint8) * 255, "L")
    expanded = outline.filter(ImageFilter.MaxFilter(3))
    coast = np.asarray(expanded) > 0
    coast_only = coast & ~land
    texture_array = np.asarray(texture).copy()
    texture_array[coast_only] = (71, 146, 153)
    texture = Image.fromarray(texture_array, "RGB")

    grid = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(grid)
    grid_color = (100, 177, 201, 32)
    for longitude in range(-150, 180, 30):
        x = int(round((longitude + 180) / 360 * (width - 1)))
        draw.line((x, 0, x, height - 1), fill=grid_color, width=1)
    for latitude in (-60, -30, 0, 30, 60):
        y_pos = int(round((90 - latitude) / 180 * (height - 1)))
        draw.line((0, y_pos, width - 1, y_pos), fill=grid_color, width=1)
    return Image.alpha_composite(texture.convert("RGBA"), grid).convert("RGB")


def _aurora_emission(uvi_frame, width, height):
    """Isolate the quick-look oval and unwrap its signal around the north pole."""
    emission = np.zeros((height, width), dtype=np.float32)
    if uvi_frame is None:
        return emission

    source = Image.fromarray(np.asarray(uvi_frame).astype(np.uint8)).convert("RGB")
    source = source.resize((512, 512), Image.Resampling.BILINEAR)
    gray = cv2.cvtColor(np.asarray(source), cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 5).astype(np.float32)
    # Remove the smooth planet/space background and suppress isolated stars.
    contrast = (
        cv2.GaussianBlur(gray, (0, 0), 1.5)
        - cv2.GaussianBlur(gray, (0, 0), 12)
    )
    mask = (contrast > 5).astype(np.uint8) * 255
    mask[440:] = 0
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
    )
    contours, _ = cv2.findContours(
        mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    candidates = []
    for contour in contours:
        if len(contour) < 30:
            continue
        ellipse = cv2.fitEllipse(contour)
        (center_x, center_y), (axis_x, axis_y), _ = ellipse
        if (
            30 < min(axis_x, axis_y)
            and max(axis_x, axis_y) < 180
            and min(axis_x, axis_y) / max(axis_x, axis_y) > 0.4
            and 80 < center_x < 430
            and 60 < center_y < 370
        ):
            candidates.append((len(contour), ellipse))
    if not candidates:
        return emission

    _, ellipse = max(candidates, key=lambda candidate: candidate[0])
    (center_x, center_y), (axis_x, axis_y), angle = ellipse
    latitude = np.linspace(90, -90, height, dtype=np.float32)[:, None]
    longitude = np.linspace(-math.pi, math.pi, width, dtype=np.float32)[None, :]
    # Illustrative polar registration: the fitted oval lies at ~70 degrees N.
    polar_radius = (90 - latitude) / 20
    ellipse_x = polar_radius * np.cos(longitude) * axis_x / 2
    ellipse_y = polar_radius * np.sin(longitude) * axis_y / 2
    rotation = math.radians(angle)
    map_x = center_x + ellipse_x * math.cos(rotation) - ellipse_y * math.sin(rotation)
    map_y = center_y + ellipse_x * math.sin(rotation) + ellipse_y * math.cos(rotation)
    signal = cv2.remap(
        contrast,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    polar_band = (
        np.clip((latitude - 58) / 4, 0, 1)
        * np.clip((82 - latitude) / 4, 0, 1)
    )
    return np.clip((signal - 3) / 16, 0, 0.9) * polar_band


def _texture_with_aurora(uvi_frame, width, height):
    texture = np.asarray(_earth_texture(width, height)).astype(np.float32)
    emission = _aurora_emission(uvi_frame, width, height)
    glow_color = np.array([65, 220, 245], dtype=np.float32)
    return np.clip(
        texture + emission[:, :, None] * glow_color, 0, 255
    ).astype(np.uint8)


def _camera_basis(current=None, follow_satellite=False, north=None):
    north = np.array([0.0, 0.0, 1.0]) if north is None else np.asarray(north)
    reference = np.array([0.0, 1.0, 0.0])
    reference -= np.dot(reference, north) * north
    reference /= np.linalg.norm(reference)
    reference_right = np.cross(reference, north)
    azimuth = 0.0
    if follow_satellite and current is not None:
        azimuth = math.atan2(
            np.dot(current, reference_right), np.dot(current, reference)
        )
    latitude = math.radians(65)
    right = math.cos(azimuth) * reference_right - math.sin(azimuth) * reference
    equatorial = math.sin(azimuth) * reference_right + math.cos(azimuth) * reference
    front = math.cos(latitude) * equatorial + math.sin(latitude) * north
    up = np.cross(right, front)
    return right, up, front


def _scene_geometry(width, height):
    center = (width // 2, height // 2 - 2)
    # The compressed orbit extends at most 1.58 Earth radii.
    radius = max(1, int(min(width - 40, height - 96) / 3.16))
    return center, radius


def _project_orbit_position(position, center, radius, max_radius, camera):
    distance = math.sqrt(sum(value * value for value in position))
    max_log = math.log1p(max_radius / EARTH_RADIUS_KM) or 1.0
    scale = 1.12 + 0.46 * (
        math.log1p(distance / EARTH_RADIUS_KM) / max_log
    )
    direction = np.asarray(position) / distance if distance else np.zeros(3)
    right, up, front = camera
    return (
        center[0] + float(np.dot(direction, right)) * scale * radius,
        center[1] - float(np.dot(direction, up)) * scale * radius,
        float(np.dot(direction, front)),
    )


def _orbit_screen_points(track, center, radius, camera):
    points = track.get("points") or []
    if not points:
        return []
    norms = [
        math.sqrt(point[1] ** 2 + point[2] ** 2 + point[3] ** 2)
        for point in points
    ]
    max_radius = max(norms) or EARTH_RADIUS_KM
    screen_points = []
    for point in points:
        screen_points.append(
            _project_orbit_position(
                point[1:4], center, radius, max_radius, camera
            ) + (point[0],)
        )
    return screen_points


def _split_orbit_segments(screen_points, current_seconds):
    trail = []
    remaining = []
    for first, second in zip(screen_points, screen_points[1:]):
        if current_seconds <= first[3]:
            remaining.append((first, second))
        elif current_seconds >= second[3]:
            trail.append((first, second))
        else:
            fraction = (current_seconds - first[3]) / (second[3] - first[3])
            current = tuple(
                first[index]
                + fraction * (second[index] - first[index])
                for index in range(3)
            ) + (current_seconds,)
            trail.append((first, current))
            remaining.append((current, second))
    return trail, remaining


def _draw_orbit_segments(
    draw, segments, back_color, front_color, width, front_layer
):
    for first, second in segments:
        in_front = (first[2] + second[2]) / 2 >= 0
        if in_front != front_layer:
            continue
        color = (
            front_color
            if in_front
            else back_color
        )
        draw.line(
            (first[0], first[1], second[0], second[1]),
            fill=color,
            width=width,
        )


def render_orbit_scene(
    uvi_frame,
    track,
    frame_index: int,
    frame_count: int,
    size: tuple[int, int],
    follow_satellite: bool = False,
) -> Image.Image:
    """Render a textured, illustrative Earth and the current orbit position."""
    width, height = max(160, size[0]), max(160, size[1])
    background = np.zeros((height, width, 3), dtype=np.uint8)
    vertical = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    background[:, :, 0] = (4 + 8 * vertical).astype(np.uint8)
    background[:, :, 1] = (8 + 14 * vertical).astype(np.uint8)
    background[:, :, 2] = (24 + 32 * vertical).astype(np.uint8)
    image = Image.fromarray(background, "RGB")
    draw = ImageDraw.Draw(image)

    random = np.random.default_rng(7)
    for x, y, brightness in zip(
        random.integers(8, width - 8, 70),
        random.integers(8, height - 8, 70),
        random.integers(70, 180, 70),
    ):
        draw.ellipse(
            (x, y, x + 1, y + 1),
            fill=(brightness, brightness, min(255, brightness + 30)),
        )

    current = position_for_video_frame(
        track or {}, frame_index, frame_count
    )
    timestamp = video_frame_time(track or {}, frame_index, frame_count)
    earth_matrix = (
        earth_fixed_from_gse(timestamp) if timestamp is not None else np.eye(3)
    )
    camera = _camera_basis(current, follow_satellite, earth_matrix[2])
    center, radius = _scene_geometry(width, height)
    globe_size = radius * 2 + 1
    texture = _texture_with_aurora(uvi_frame, 720, 360)
    axis = np.linspace(-1.0, 1.0, globe_size, dtype=np.float32)
    horizontal, vertical = np.meshgrid(axis, -axis)
    radius_squared = horizontal * horizontal + vertical * vertical
    visible = radius_squared <= 1.0
    depth = np.sqrt(np.clip(1.0 - radius_squared, 0.0, 1.0))
    right, up, front = camera
    world = (
        horizontal[:, :, None] * right
        + vertical[:, :, None] * up
        + depth[:, :, None] * front
    )
    earth_fixed = world @ earth_matrix.T
    longitude = np.arctan2(earth_fixed[:, :, 1], earth_fixed[:, :, 0])
    latitude = np.arcsin(np.clip(earth_fixed[:, :, 2], -1.0, 1.0))
    tex_x = np.clip(
        ((longitude + math.pi) / (2 * math.pi) * (texture.shape[1] - 1)).astype(int),
        0,
        texture.shape[1] - 1,
    )
    tex_y = np.clip(
        ((0.5 - latitude / math.pi) * (texture.shape[0] - 1)).astype(int),
        0,
        texture.shape[0] - 1,
    )
    globe = texture[tex_y, tex_x].copy()
    illumination = world[:, :, 0]
    shade = 0.38 + 0.62 * np.clip(illumination, 0.0, 1.0)
    base_texture = np.asarray(_earth_texture(720, 360))
    aurora_brightness = np.max(
        texture.astype(np.float32) - base_texture.astype(np.float32),
        axis=2,
    )
    emission = np.clip(aurora_brightness[tex_y, tex_x] / 100, 0, 1)
    shade = shade * (1 - emission) + emission
    globe[:, :, :3] = np.clip(
        globe[:, :, :3].astype(np.float32) * shade[:, :, None],
        0,
        255,
    ).astype(np.uint8)
    alpha = (visible.astype(np.uint8) * 255)
    globe_image = Image.fromarray(
        np.dstack((globe[:, :, :3], alpha)), "RGBA"
    )

    center_x, center_y = center
    glow = Image.new("RGBA", image.size, (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)
    glow_draw.ellipse(
        (
            center_x - radius - 9,
            center_y - radius - 9,
            center_x + radius + 9,
            center_y + radius + 9,
        ),
        outline=(30, 190, 255, 125),
        width=9,
    )
    image = Image.alpha_composite(
        image.convert("RGBA"),
        glow.filter(ImageFilter.GaussianBlur(10)),
    )
    draw = ImageDraw.Draw(image)

    orbit_seconds = _video_frame_seconds(track or {}, frame_index, frame_count)
    points = list((track or {}).get("points") or [])
    if current is not None and points:
        insert_at = bisect.bisect_left(
            [point[0] for point in points], orbit_seconds
        )
        if 0 < insert_at < len(points) and points[insert_at][0] != orbit_seconds:
            points.insert(insert_at, [orbit_seconds, *current])
    orbit_points = _orbit_screen_points(
        {"points": points}, center, radius, camera
    )
    trail_segments, remaining_segments = _split_orbit_segments(
        orbit_points, orbit_seconds
    )
    _draw_orbit_segments(
        draw,
        trail_segments,
        (42, 155, 190, 160),
        (73, 208, 244, 230),
        3,
        False,
    )
    _draw_orbit_segments(
        draw,
        remaining_segments,
        (57, 112, 145, 95),
        (79, 148, 180, 125),
        1,
        False,
    )

    image.alpha_composite(
        globe_image,
        (center_x - radius, center_y - radius),
    )
    draw = ImageDraw.Draw(image)
    _draw_orbit_segments(
        draw,
        remaining_segments,
        (57, 112, 145, 95),
        (79, 148, 180, 125),
        1,
        True,
    )
    _draw_orbit_segments(
        draw,
        trail_segments,
        (42, 155, 190, 160),
        (73, 208, 244, 230),
        3,
        True,
    )

    if current is not None:
        distance = math.sqrt(sum(value * value for value in current))
        max_distance = max(
            (
                math.sqrt(sum(point[index] ** 2 for index in (1, 2, 3)))
                for point in (track or {}).get("points", [])
            ),
            default=EARTH_RADIUS_KM,
        )
        sat_x, sat_y, sat_depth = _project_orbit_position(
            current, center, radius, max_distance, camera
        )
        occulted = (
            sat_depth < 0
            and (sat_x - center_x) ** 2 + (sat_y - center_y) ** 2
            < radius ** 2
        )
        if not occulted:
            draw.ellipse(
                (sat_x - 8, sat_y - 8, sat_x + 8, sat_y + 8),
                fill=(50, 210, 255, 55),
            )
            draw.ellipse(
                (sat_x - 4, sat_y - 4, sat_x + 4, sat_y + 4),
                fill=(226, 250, 255, 255),
                outline=(46, 214, 255, 255),
                width=2,
            )
        altitude = max(0.0, distance - EARTH_RADIUS_KM)
        time_label = (
            timestamp.strftime("%H:%M:%S UTC")
            if timestamp is not None else "UTC unavailable"
        )
        draw.text(
            (12, height - 31),
            f"{time_label}  |  altitude ~{altitude:,.0f} km",
            fill=(190, 224, 242, 255),
        )
    else:
        if track and track.get("product_type") == "MEAS-ORBIT":
            coverage_start = track.get("coverage_start", 0)
            coverage_end = track.get(
                "coverage_end", ORBIT_DAY_SECONDS
            )
            start_label = _clock_label(coverage_start)
            end_label = _clock_label(coverage_end)
            message = (
                f"NSSDC orbit coverage {start_label}-{end_label} UTC"
            )
        else:
            message = (
                "Select a video to view its orbit"
                if uvi_frame is None
                else "Orbit file unavailable for this video"
            )
        draw.text(
            (12, height - 31),
            message,
            fill=(242, 190, 141, 255),
        )

    source_agency = (track or {}).get("source_agency", "ESA")
    coordinate_frame = (track or {}).get("coordinate_frame", "GSE")
    draw.text(
        (12, 11),
        f"SMILE ORBIT   /   {coordinate_frame}   /   {source_agency}",
        fill=(121, 218, 247, 255),
    )
    if uvi_frame is not None:
        aurora_label = (
            "Aurora: illustrative, not geolocated"
            if np.any(aurora_brightness > 0)
            else "No auroral oval resolved"
        )
        draw.text(
            (12, 28), aurora_label, fill=(242, 190, 141, 255)
        )
    draw.text(
        (width - 92, 11),
        "NOT TO SCALE",
        fill=(156, 176, 199, 255),
    )
    return image.convert("RGB")
