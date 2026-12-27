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
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from scipy.optimize import least_squares

from smile_camera import camera_pixels_to_earth, fit_fixed_camera

import smile_caption
import astropy.units as u
from astropy.coordinates import (
    CartesianRepresentation, GCRS, ITRS, GeocentricMeanEcliptic, get_sun,
)
from astropy.time import Time
from astropy.utils import iers


EARTH_RADIUS_KM = 6371.0
ORBIT_DAY_SECONDS = 86400.0
MAX_ORBIT_RENDER_POINTS = 1441
OVERLAY_PARAMETERS = (
    ("utc", "UTC"), ("altitude", "Altitude"),
    ("x", "X GSE"), ("y", "Y GSE"), ("z", "Z GSE"),
    ("latitude", "Sub-satellite latitude"), ("longitude", "Sub-satellite longitude"),
    ("range", "Earth-centre distance"), ("eccentricity", "Image ellipse eccentricity"),
    ("attitude_x", "ATT X"),
    ("attitude_y", "ATT Y"), ("attitude_z", "ATT Z"),
    ("agency", "Agency"), ("orbit_type", "Orbit type"),
)
OVERLAY_GROUPS = (
    ("UTC", ("utc",)), ("Altitude", ("altitude",)),
    ("GSE", ("x", "y", "z")), ("Lat/Lon", ("latitude", "longitude")),
    ("Earth-centre distance", ("range",)),
    ("Image ellipse eccentricity", ("eccentricity",)),
    ("ATT", ("attitude_x", "attitude_y", "attitude_z")),
    ("Agency", ("agency",)), ("Orbit type", ("orbit_type",)),
)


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
        if start <= timestamp <= stop:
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
        "product_type": "PRED-ORBIT",
        "source_agency": "ESA",
        "source_filename": source_filename,
        "points": points,
    }


def _cdf_day_vectors(
    cdf, variable, day, max_value, components=3,
    max_points=MAX_ORBIT_RENDER_POINTS,
):
    epochs = np.asarray(cdf.varget("EPOCH")).reshape(-1)
    vectors = np.asarray(cdf.varget(variable), dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != components:
        raise ValueError(f"{variable} must contain {components}D vectors.")
    if len(epochs) != len(vectors):
        raise ValueError(f"{variable} epoch and vector counts differ.")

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
        & np.all(np.isfinite(vectors), axis=1)
        & np.all(np.abs(vectors) < max_value, axis=1)
    )
    indices = np.flatnonzero(valid)
    if len(indices) < 2:
        raise ValueError(
            f"{variable} has fewer than two valid samples for {day.isoformat()}."
        )
    if np.any(np.diff(seconds[indices]) <= 0):
        raise ValueError(f"{variable} timestamps must be strictly increasing.")
    gaps = [
        [float(seconds[before]), float(seconds[after])]
        for before, after in zip(indices, indices[1:])
        if after > before + 1
    ]
    if max_points is not None and len(indices) > max_points:
        sample_indices = np.linspace(
            0,
            len(indices) - 1,
            max_points,
            dtype=int,
        )
        indices = indices[sample_indices]

    points = [
        [float(seconds[index]), *vectors[index].tolist()]
        for index in indices
    ]
    return points, gaps


def parse_nssdc_orbit_cdf(path: Path, day: date) -> dict:
    """Parse an NSSDC measured-orbit CDF file into day-relative GSE points."""
    cdf = CDF(str(path))
    variables = set(cdf.cdf_info().zVariables)
    if not {"EPOCH", "POSITION_GSE"}.issubset(variables):
        raise ValueError("NSSDC orbit CDF must contain EPOCH and POSITION_GSE.")
    coordinate_frame = (
        cdf.varattsget("POSITION_GSE").get("COORDINATE_SYSTEM") or ""
    ).upper()
    if coordinate_frame != "GSE":
        raise ValueError(
            f"Unsupported NSSDC orbit coordinate frame: {coordinate_frame or 'unknown'}"
        )
    points, gaps = _cdf_day_vectors(cdf, "POSITION_GSE", day, 10_000_000)
    return {
        "date": day.isoformat(),
        "coordinate_frame": coordinate_frame,
        "coverage_start": points[0][0],
        "coverage_end": points[-1][0],
        "product_type": "MEAS-ORBIT",
        "source_agency": "CNSA/NSSDC",
        "source_filename": Path(path).name,
        "points": points,
        "gaps": gaps,
    }


def select_attitude_product(products, day: date):
    start = datetime.combine(day, time.min, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    candidates = []
    for product in products:
        descriptor = product.get("descriptor") or product.get("product_class")
        if descriptor != "MEAS-ATT":
            continue
        try:
            begin = _utc_datetime(product.get("begin_time") or product["data_time"])
            stop = (
                _utc_datetime(product["end_time"])
                if product.get("end_time") else begin + timedelta(days=1)
            )
        except (KeyError, TypeError, ValueError):
            continue
        if begin <= start and stop >= end:
            candidates.append(product)
    return max(
        candidates,
        key=lambda product: product.get("item_version") or product.get("file_version") or "",
        default=None,
    )


def parse_attitude_cdf(path: Path, day: date, source_agency="ESA") -> dict:
    """Read measured ATTITUDE_GSE components, in degrees."""
    cdf = CDF(str(path))
    if not {"EPOCH", "ATTITUDE_GSE"}.issubset(cdf.cdf_info().zVariables):
        raise ValueError("Attitude CDF must contain EPOCH and ATTITUDE_GSE.")
    attributes = cdf.varattsget("ATTITUDE_GSE")
    if attributes.get("COORDINATE_SYSTEM") != "GSE":
        raise ValueError("Measured attitude must use GSE coordinates.")
    if attributes.get("UNITS") not in {"degrees", "deg"}:
        raise ValueError("Measured attitude angles must use degrees.")
    points, gaps = _cdf_day_vectors(cdf, "ATTITUDE_GSE", day, 361, max_points=None)
    track = {
        "date": day.isoformat(),
        "coordinate_frame": "GSE",
        "units": "degrees",
        "source_agency": source_agency,
        "source_filename": Path(path).name,
        "points": points,
        "gaps": gaps,
    }
    try:
        if "Quaternion_GSE" not in cdf.cdf_info().zVariables:
            raise ValueError("MEAS-ATT has no Quaternion_GSE.")
        quaternion_attributes = cdf.varattsget("Quaternion_GSE")
        if quaternion_attributes.get("COORDINATE_SYSTEM") != "GSE":
            raise ValueError("Measured quaternions must use GSE coordinates.")
        labels_variable = quaternion_attributes.get("LABL_PTR_1")
        labels = (
            [str(label).strip().lower() for label in np.asarray(cdf.varget(labels_variable)).ravel()]
            if labels_variable else []
        )
        if labels != ["qx", "qy", "qz", "qw"]:
            raise ValueError("Quaternion_GSE component order is not verified as qx/qy/qz/qw.")
        quaternion_points, quaternion_gaps = _cdf_day_vectors(
            cdf, "Quaternion_GSE", day, 2, components=4, max_points=None
        )
        norms = np.linalg.norm(np.asarray(quaternion_points)[:, 1:5], axis=1)
        if np.any(np.abs(norms - 1) > 0.02):
            raise ValueError("MEAS-ATT contains non-unit GSE quaternions.")
        track["quaternions"] = quaternion_points
        track["quaternion_gaps"] = quaternion_gaps
    except (KeyError, ValueError) as error:
        track["quaternion_status"] = str(error)
    return track


def video_frame_time(track: dict, frame_index: int, frame_count: int):
    """Return the UTC instant of a video frame.

    The timestamps written beside the video are authoritative: the frame
    count reported by the player can differ from how many timestamps were
    stored, and the orbit view must keep working instead of failing.
    """
    frame_times = track.get("frame_times")
    if frame_times:
        index = min(max(0, int(frame_index)), len(frame_times) - 1)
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
    if timestamp is not None and track.get("date"):
        start = _utc_datetime(track["date"])
        return (timestamp - start).total_seconds()
    fraction = min(1.0, max(0.0, frame_index / max(frame_count - 1, 1)))
    return fraction * ORBIT_DAY_SECONDS


def position_at_seconds(track: dict, seconds: float):
    """Interpolate the GSE position of the track at seconds from its day.

    Seconds are measured from the start of the track's UTC day, the
    same basis the track points use.
    """
    points = track.get("points") or []
    if len(points) < 2:
        return None

    times = [point[0] for point in points]
    if seconds < times[0] or seconds > times[-1]:
        return None
    if any(before < seconds < after for before, after in track.get("gaps", [])):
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


def position_for_video_frame(track: dict, frame_index: int, frame_count: int):
    """Interpolate the GSE position corresponding to a video frame."""
    seconds = _video_frame_seconds(track, frame_index, frame_count)
    return position_at_seconds(track, seconds)


def attitude_for_video_frame(track, frame_index, frame_count):
    attitude = track.get("attitude") or {}
    points = attitude.get("points") or []
    if len(points) < 2:
        return None
    seconds = _video_frame_seconds(track, frame_index, frame_count)
    if seconds < points[0][0] or seconds > points[-1][0]:
        return None
    if any(before < seconds < after for before, after in attitude.get("gaps", [])):
        return None
    right = bisect.bisect_right(points, [seconds, math.inf])
    if right == len(points):
        return tuple(points[-1][1:4])
    before, after = points[max(0, right - 1)], points[right]
    ratio = (seconds - before[0]) / (after[0] - before[0])
    return tuple(
        (before[index] + ratio * ((after[index] - before[index] + 180) % 360 - 180) + 180)
        % 360 - 180
        for index in range(1, 4)
    )


def quaternion_for_video_frame(track, frame_index, frame_count):
    attitude = track.get("attitude") or {}
    points = attitude.get("quaternions") or []
    if len(points) < 2:
        return None
    seconds = _video_frame_seconds(track, frame_index, frame_count)
    if seconds < points[0][0] or seconds > points[-1][0]:
        return None
    if any(before < seconds < after for before, after in attitude.get("quaternion_gaps", [])):
        return None
    right = bisect.bisect_right(points, [seconds, math.inf])
    if right == len(points):
        quaternion = np.asarray(points[-1][1:5])
        return quaternion / np.linalg.norm(quaternion)
    before, after = points[max(0, right - 1)], points[right]
    ratio = (seconds - before[0]) / (after[0] - before[0])
    first, second = np.asarray(before[1:5]), np.asarray(after[1:5])
    first, second = first / np.linalg.norm(first), second / np.linalg.norm(second)
    dot = float(np.dot(first, second))
    if dot < 0:
        second, dot = -second, -dot
    angle = math.acos(np.clip(dot, -1, 1))
    quaternion = (
        (1 - ratio) * first + ratio * second
        if angle < 1e-6
        else (math.sin((1 - ratio) * angle) * first + math.sin(ratio * angle) * second)
        / math.sin(angle)
    )
    return quaternion / np.linalg.norm(quaternion)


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


def normalize_uvi_frame(uvi_frame):
    source = Image.fromarray(np.asarray(uvi_frame).astype(np.uint8)).convert("RGB")
    return np.asarray(ImageOps.pad(
        source, (512, 512), method=Image.Resampling.BILINEAR, color=(0, 0, 0)
    ))


AURORA_ROW_CUTOFF = 440


def caption_row_exclusion(normalized_frame):
    """Return the per-row exclusion map for the burned-in caption.

    Rows grouped into caption bands by the caption colour mask are excluded
    from aurora detection, each band widened by CAPTION_BAND_MARGIN.  This
    replaces the historical constant that discarded every row from
    AURORA_ROW_CUTOFF to the bottom of the frame.  When no caption band is
    found the fallback reproduces that fixed cut exactly, so a caption-less
    frame detects the identical ellipse (issue #33 criterion 8).
    """
    mask = smile_caption.caption_mask(normalized_frame)
    bands = smile_caption.caption_bands(mask)
    exclude = np.zeros(mask.shape[0], dtype=bool)
    if not bands:
        exclude[AURORA_ROW_CUTOFF:] = True
        return exclude
    margin = smile_caption.CAPTION_BAND_MARGIN
    for band in bands:
        top = max(0, band.top - margin)
        bottom = min(mask.shape[0] - 1, band.bottom + margin)
        exclude[top:bottom + 1] = True
    return exclude


def _earth_limb_mask(gray, ellipse, contrast, exclude_rows):
    """Mask a supported disk boundary only where it is well outside the oval."""
    mask = np.zeros(gray.shape, dtype=bool)
    smooth = cv2.GaussianBlur(gray, (0, 0), 3)
    small = cv2.resize(smooth, (256, 256), interpolation=cv2.INTER_AREA)
    circles = cv2.HoughCircles(
        small.astype(np.uint8), cv2.HOUGH_GRADIENT, 1.5, 40,
        param1=20, param2=30, minRadius=70, maxRadius=210,
    )
    if circles is None:
        return mask
    angles = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    cosine, sine = np.cos(angles), np.sin(angles)
    best = None
    for center_x, center_y, radius in circles[0][:4] * 2:
        if not (
            64 <= center_x <= 448 and 64 <= center_y <= 448 and 135 <= radius <= 420
        ):
            continue
        radii = radius + np.arange(-32, 33)
        map_x = center_x + radii[:, None] * cosine
        map_y = center_y + radii[:, None] * sine
        profile = cv2.remap(
            smooth, map_x.astype(np.float32), map_y.astype(np.float32),
            cv2.INTER_LINEAR,
        )
        gradient = profile[:-4] - profile[4:]
        peak = np.argmax(gradient, axis=0) + 2
        columns = np.arange(len(angles))
        x, y = map_x[peak, columns], map_y[peak, columns]
        valid = (
            (x >= 14) & (x < 498) & (y >= 14) & (y < 426)
            & (gradient[peak - 2, columns] > 2)
        )
        points = np.column_stack((x[valid], y[valid]))
        initial_error = np.abs(np.hypot(
            points[:, 0] - center_x, points[:, 1] - center_y
        ) - radius)
        points = points[initial_error <= 12]
        if len(points) < 100:
            continue

        def residual(parameters):
            cx, cy, r = parameters
            return np.hypot(points[:, 0] - cx, points[:, 1] - cy) - r

        fit = least_squares(
            residual, [center_x, center_y, radius],
            bounds=([0, 0, 135], [512, 512, 420]),
            loss="soft_l1", f_scale=2, max_nfev=60,
        )
        errors = np.abs(residual(fit.x))
        inliers = errors <= 5
        if fit.success and np.any(~inliers):
            if np.count_nonzero(inliers) < max(100, 0.7 * len(points)):
                continue
            points = points[inliers]
            fit = least_squares(
                residual, fit.x, bounds=([0, 0, 135], [512, 512, 420]),
                loss="soft_l1", f_scale=2, max_nfev=60,
            )
            errors = np.abs(residual(fit.x))
        if not fit.success or np.median(errors) > 2.5 or np.quantile(errors, 0.9) > 5:
            continue
        cx, cy, r = fit.x
        inner_x, inner_y = cx + (r - 14) * cosine, cy + (r - 14) * sine
        outer_x, outer_y = cx + (r + 14) * cosine, cy + (r + 14) * sine
        inner_row = np.clip(inner_y.astype(int), 0, gray.shape[0] - 1)
        outer_row = np.clip(outer_y.astype(int), 0, gray.shape[0] - 1)
        visible = (
            (inner_x >= 0) & (inner_x < 512) & (outer_x >= 0) & (outer_x < 512)
            & (inner_y >= 0) & (inner_y < 512) & (outer_y >= 0) & (outer_y < 512)
            & ~exclude_rows[inner_row] & ~exclude_rows[outer_row]
        )
        inside = cv2.remap(
            smooth, inner_x.astype(np.float32)[None, :],
            inner_y.astype(np.float32)[None, :], cv2.INTER_LINEAR,
        )[0]
        outside = cv2.remap(
            smooth, outer_x.astype(np.float32)[None, :],
            outer_y.astype(np.float32)[None, :], cv2.INTER_LINEAR,
        )[0]
        support = visible & (inside - outside > 5)
        if np.count_nonzero(visible) < 180 or np.count_nonzero(support) < max(
            100, 0.4 * np.count_nonzero(visible)
        ):
            continue
        score = np.count_nonzero(support) / (1 + np.median(errors))
        if best is None or score > best[0]:
            best = (score, cx, cy, r)
    if best is None:
        return mask
    _, cx, cy, radius = best
    y, x = np.indices(gray.shape)
    mask = np.abs(np.hypot(x - cx, y - cy) - radius) <= 12
    bright = cv2.morphologyEx(
        (contrast > 5).astype(np.uint8), cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    )
    bright[exclude_rows] = 0
    _, labels, statistics, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    seeded = np.unique(labels[mask & (bright > 0)])
    seeded = seeded[(seeded != 0) & (statistics[seeded, cv2.CC_STAT_AREA] >= 80)]
    mask |= np.isin(labels, seeded)
    (oval_x, oval_y), (axis_x, axis_y), angle = ellipse
    rotation = math.radians(angle)
    dx, dy = x - oval_x, y - oval_y
    ellipse_x = dx * math.cos(rotation) + dy * math.sin(rotation)
    ellipse_y = -dx * math.sin(rotation) + dy * math.cos(rotation)
    oval_radius = np.sqrt((ellipse_x / (axis_x / 2)) ** 2 + (ellipse_y / (axis_y / 2)) ** 2)
    # This conservative distance proxy underestimates separation along the major axis.
    separation = np.abs(oval_radius - 1) * min(axis_x, axis_y) / 2
    return mask & (separation > 20) & ~exclude_rows[y]


AURORA_CLIP_FLOOR = 3.0
AURORA_CLIP_SPAN = 16.0
AURORA_CLIP_CEILING = 0.9
AURORA_EXPOSURE_REFERENCE_SECONDS = 3.0
AURORA_EXPOSURE_FACTOR_MIN = 0.25
AURORA_EXPOSURE_FACTOR_MAX = 4.0


def aurora_display_clip(caption, floor=AURORA_CLIP_FLOOR, span=AURORA_CLIP_SPAN):
    """Return the (floor, span) window that scales the aurora glow on screen.

    The fixed window was tuned on raw quick-look counts.  When the caption
    read gives the frame exposure and the peak counts, the window moves
    with the exposure: quick-look counts accumulate linearly, so a 2 s
    frame displays as bright as a 3 s one.  The peak counts gate the
    adjustment (an unreadable caption keeps the fixed window) and are
    shown to the user; the peak cannot itself be the divisor because the
    quick-look PNG applies its own unknown stretch, so printed counts
    such as 6018 do not map onto these 8-bit pixel values.  This is
    display scaling, not radiometry.
    """
    exposure = (caption or {}).get("exposure_seconds")
    max_counts = (caption or {}).get("max_counts")
    try:
        exposure = float(exposure)
        max_counts = float(max_counts)
    except (TypeError, ValueError):
        return floor, span
    if exposure <= 0.0 or max_counts <= 0.0:
        return floor, span
    factor = AURORA_EXPOSURE_REFERENCE_SECONDS / exposure
    factor = min(
        max(factor, AURORA_EXPOSURE_FACTOR_MIN), AURORA_EXPOSURE_FACTOR_MAX
    )
    return floor * factor, span * factor


def _aurora_features(uvi_frame):
    """Extract contrast and a validated ellipse in normalized quick-look pixels."""
    if uvi_frame is None:
        return None, None

    rgb = normalize_uvi_frame(uvi_frame)
    exclude_rows = caption_row_exclusion(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 5).astype(np.float32)
    # Remove the smooth planet/space background and suppress isolated stars.
    contrast = (
        cv2.GaussianBlur(gray, (0, 0), 1.5)
        - cv2.GaussianBlur(gray, (0, 0), 12)
    )
    candidates = []
    for threshold in (5, 3):
        mask = (contrast > threshold).astype(np.uint8) * 255
        mask[exclude_rows] = 0
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
        )
        contours, _ = cv2.findContours(
            mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        for contour in contours:
            if len(contour) < 100:
                continue
            ellipse = cv2.fitEllipse(contour)
            (center_x, center_y), (axis_x, axis_y), angle = ellipse
            if not (
                12 < min(axis_x, axis_y)
                and 60 < max(axis_x, axis_y) < 260
                and min(axis_x, axis_y) / max(axis_x, axis_y) > 0.12
                and 80 < center_x < 430
                and 35 < center_y < 370
            ):
                continue
            points = contour[:, 0, :] - [center_x, center_y]
            rotation = math.radians(angle)
            oval_x = points[:, 0] * math.cos(rotation) + points[:, 1] * math.sin(rotation)
            oval_y = -points[:, 0] * math.sin(rotation) + points[:, 1] * math.cos(rotation)
            radius = np.sqrt((oval_x / (axis_x / 2)) ** 2 + (oval_y / (axis_y / 2)) ** 2)
            residual = np.abs(radius - 1)
            median_residual = float(np.median(residual))
            if median_residual >= 0.18 or np.quantile(residual, 0.8) >= 0.3:
                continue
            score = len(contour) * (1 - 4 * median_residual)
            candidates.append((score, ellipse))
    if not candidates:
        return contrast, None

    _, ellipse = max(candidates, key=lambda candidate: candidate[0])
    contrast[_earth_limb_mask(gray, ellipse, contrast, exclude_rows)] = 0
    return contrast, ellipse


def _aurora_emission(uvi_frame, width, height, features=None, caption=None):
    """Isolate the quick-look oval and unwrap its signal around the north pole."""
    contrast, ellipse = features if features is not None else _aurora_features(uvi_frame)
    if ellipse is None:
        return np.zeros((height, width), dtype=np.float32)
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
    floor, span = aurora_display_clip(caption)
    return np.clip(
        (signal - floor) / span, 0, AURORA_CLIP_CEILING
    ) * polar_band


def fit_camera_for_video(track, frames):
    observations = []
    frame_count = len(track["frame_times"])
    for index, frame in frames:
        position = position_for_video_frame(track, index, frame_count)
        quaternion = quaternion_for_video_frame(track, index, frame_count)
        _, ellipse = _aurora_features(frame)
        if position is None or quaternion is None or ellipse is None:
            continue
        timestamp = video_frame_time(track, index, frame_count)
        observations.append({
            "frame_index": index, "utc": timestamp.isoformat(),
            "position": position, "quaternion": quaternion,
            "fixed_from_gse": earth_fixed_from_gse(timestamp),
            "ellipse": ellipse,
        })
    model = fit_fixed_camera(observations)
    model["fit_observations"] = [{
        "frame_index": item["frame_index"], "utc": item["utc"],
        "ellipse": item["ellipse"],
    } for item in observations]
    return model


def _estimated_aurora_emission(
    uvi_frame, track, frame_index, frame_count, width, height, features=None,
    caption=None
):
    model = track.get("camera_model")
    position = position_for_video_frame(track, frame_index, frame_count)
    quaternion = quaternion_for_video_frame(track, frame_index, frame_count)
    if not model or position is None or quaternion is None:
        return None
    contrast, ellipse = features if features is not None else _aurora_features(uvi_frame)
    emission = np.zeros((height, width), dtype=np.float32)
    if ellipse is None:
        return emission
    exclude_rows = caption_row_exclusion(normalize_uvi_frame(uvi_frame))
    (cx, cy), (axis_x, axis_y), angle = ellipse
    y, x = np.indices(contrast.shape)
    rotation = math.radians(angle)
    dx, dy = x - cx, y - cy
    oval_x = dx * math.cos(rotation) + dy * math.sin(rotation)
    oval_y = -dx * math.sin(rotation) + dy * math.cos(rotation)
    radial = np.sqrt((oval_x / (axis_x / 2)) ** 2 + (oval_y / (axis_y / 2)) ** 2)
    selected = (radial > 0.6) & (radial < 1.4) & (contrast > 3) & ~exclude_rows[y]
    pixels = np.column_stack((x[selected], y[selected]))
    timestamp = video_frame_time(track, frame_index, frame_count)
    latitude, longitude, valid = camera_pixels_to_earth(
        model, position, quaternion, earth_fixed_from_gse(timestamp), pixels
    )
    valid &= latitude >= 50
    row = np.rint((90 - latitude[valid]) / 180 * (height - 1)).astype(int)
    column = np.rint((longitude[valid] + 180) / 360 * (width - 1)).astype(int)
    floor, span = aurora_display_clip(caption)
    intensity = np.clip(
        (contrast[selected][valid] - floor) / span, 0, AURORA_CLIP_CEILING
    )
    np.maximum.at(emission, (row, column), intensity)
    return np.maximum(emission, cv2.GaussianBlur(emission, (0, 0), 0.75))


def _texture_with_aurora(uvi_frame, width, height, emission=None):
    texture = np.asarray(_earth_texture(width, height)).astype(np.float32)
    if emission is None:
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


def _scene_geometry(width, height, footer_height=36, scene_box=None):
    left, top, right, bottom = (
        (20, 44, width - 20, height - footer_height - 16)
        if scene_box is None else scene_box
    )
    center = ((left + right) // 2, (top + bottom) // 2)
    # The compressed orbit extends at most 1.58 Earth radii.
    available_width = right - left - (16 if scene_box is not None else 0)
    radius = max(1, int(min(available_width, bottom - top - 16) / 3.16))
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


def satellite_overlay_lines(
    track, frame_index, frame_count, visible_parameters=None, ellipse=None
):
    visible = (
        {key for key, _ in OVERLAY_PARAMETERS}
        if visible_parameters is None else set(visible_parameters)
    )
    timestamp = video_frame_time(track, frame_index, frame_count)
    current = position_for_video_frame(track, frame_index, frame_count)
    attitude = attitude_for_video_frame(track, frame_index, frame_count)
    values = {}
    if timestamp is not None:
        estimated = not track.get("frame_times")
        flags = track.get("frame_time_estimated")
        if flags:
            index = min(max(0, int(frame_index)), len(flags) - 1)
            estimated = bool(flags[index])
        prefix = "~" if estimated else ""
        values["utc"] = prefix + timestamp.strftime("%H:%M:%S UTC")
    else:
        values["utc"] = "UTC unavailable"
    if current is not None:
        distance = math.sqrt(sum(value * value for value in current))
        values["altitude"] = f"Alt ~{max(0, distance - EARTH_RADIUS_KM):,.0f} km"
        values["range"] = f"Earth-centre dist. {distance:,.0f} km"
        for key, value in zip(("x", "y", "z"), current):
            values[key] = f"{key.upper()} {value:+,.0f} km"
        if timestamp is not None:
            fixed = earth_fixed_from_gse(timestamp) @ np.asarray(current)
            latitude = math.degrees(math.atan2(fixed[2], math.hypot(fixed[0], fixed[1])))
            longitude = math.degrees(math.atan2(fixed[1], fixed[0]))
            values["latitude"] = f"Subsat lat (geoc.) {latitude:+.2f} deg"
            values["longitude"] = f"Subsat lon {longitude:+.2f} deg"
    for key, label in OVERLAY_PARAMETERS:
        values.setdefault(key, f"{label}: no data")
    for key, value in zip(("attitude_x", "attitude_y", "attitude_z"), attitude or ()):
        values[key] = f"ATT {key[-1].upper()} {value:+.2f} deg"
    values["agency"] = f"Source: {track.get('source_agency', 'unavailable')}"
    product_type = track.get("product_type", "")
    orbit_type = (
        "measured" if product_type == "MEAS-ORBIT"
        else "predictive" if product_type.startswith("PRED-ORBIT")
        else "unavailable"
    )
    values["orbit_type"] = f"Orbit: {orbit_type}"
    if ellipse is None:
        values["eccentricity"] = "Eccentricity: no ellipse"
    else:
        axes = ellipse[1]
        eccentricity = math.sqrt(max(0, 1 - (min(axes) / max(axes)) ** 2))
        values["eccentricity"] = f"Eccentricity (image) {eccentricity:.3f}"
    left_keys = ("utc", "altitude", "x", "y", "z", "agency", "orbit_type")
    right_keys = tuple(key for key, _ in OVERLAY_PARAMETERS if key not in left_keys)
    return (
        [values[key] for key in left_keys if key in visible],
        [values[key] for key in right_keys if key in visible],
    )


def _side_overlay_lines(lines):
    result = []
    for text in lines:
        if text.endswith(" UTC"):
            result.append(text)
            continue
        if ": " in text:
            label, value = text.split(": ", 1)
        elif text == "UTC unavailable":
            label, value = "UTC", "unavailable"
        else:
            label, number, unit = text.rsplit(" ", 2)
            value = f"{number} {unit}"
        label = {
            "Sub-satellite latitude": "Subsat lat (geoc.)",
            "Sub-satellite longitude": "Subsat lon",
        }.get(label, label)
        result.extend((label, value))
    return result


def _overlay_layout(width, height, left, right):
    for font_size in range(10, 4, -1):
        font = ImageFont.load_default(size=font_size)
        left_width = max(
            font.getlength("-9,999,999 km"), font.getlength("CNSA/NSSDC"),
            max((font.getlength(line) for line in left), default=0),
        ) if left else 0
        right_width = max(
            font.getlength("Subsat lat (geoc.)"), font.getlength("-180.00 deg"),
            max((font.getlength(line) for line in right), default=0),
        ) if right else 0
        line_height = font_size + 2
        scene_box = (
            8 + math.ceil(left_width) + (8 if left else 0),
            44,
            width - 8 - math.ceil(right_width) - (8 if right else 0),
            height - 16,
        )
        if (
            scene_box[2] - scene_box[0] >= width * 0.45
            and max(len(left), len(right)) * line_height <= height - 60
        ):
            break
    return font, line_height, scene_box


def render_orbit_scene(
    uvi_frame,
    track,
    frame_index: int,
    frame_count: int,
    size: tuple[int, int],
    follow_satellite: bool = False,
    visible_parameters=None,
    experimental_projection: bool = False,
    caption=None,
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
    features = _aurora_features(uvi_frame)
    left_overlay, right_overlay = satellite_overlay_lines(
        track or {}, frame_index, frame_count, visible_parameters, features[1]
    )
    left_overlay = _side_overlay_lines(left_overlay)
    right_overlay = _side_overlay_lines(right_overlay)
    overlay_font, line_height, scene_box = _overlay_layout(
        width, height, left_overlay, right_overlay
    )
    center, radius = _scene_geometry(width, height, scene_box=scene_box)
    globe_size = radius * 2 + 1
    estimated_emission = (
        _estimated_aurora_emission(
            uvi_frame, track or {}, frame_index, frame_count, 720, 360,
            features, caption=caption,
        ) if experimental_projection else None
    )
    aurora_emission = (
        _aurora_emission(uvi_frame, 720, 360, features, caption=caption)
        if estimated_emission is None else estimated_emission
    )
    texture = _texture_with_aurora(uvi_frame, 720, 360, aurora_emission)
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
    left_top = 44 + max(0, (height - 60 - len(left_overlay) * line_height) // 2)
    right_top = 44 + max(0, (height - 60 - len(right_overlay) * line_height) // 2)
    for row, text in enumerate(left_overlay):
        draw.text(
            (8, left_top + row * line_height),
            text, font=overlay_font, fill=(190, 224, 242, 255),
        )
    for row, text in enumerate(right_overlay):
        draw.text(
            (width - 8 - overlay_font.getlength(text),
             right_top + row * line_height),
            text, font=overlay_font, fill=(190, 224, 242, 255),
        )
    coordinate_frame = (track or {}).get("coordinate_frame", "GSE")
    draw.text(
        (12, 11),
        f"SMILE ORBIT   /   {coordinate_frame}",
        fill=(121, 218, 247, 255),
    )
    if uvi_frame is not None:
        if not np.any(aurora_brightness > 0):
            aurora_label = "No auroral emission projected"
        elif estimated_emission is not None:
            aurora_label = "Aurora: EXPERIMENTAL / UNVALIDATED"
        elif experimental_projection:
            aurora_label = "Aurora: polar fallback / NOT GEOLOCATED"
        else:
            aurora_label = "Aurora: illustrative, not geolocated"
        draw.text(
            (12, 28), aurora_label, fill=(242, 190, 141, 255)
        )
    draw.text(
        (width - 92, 11),
        "NOT TO SCALE",
        fill=(156, 176, 199, 255),
    )
    return image.convert("RGB")
