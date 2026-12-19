"""Experimental fixed-camera fitting, not a calibrated UVI geolocation model."""

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


EARTH_RADIUS_KM = 6371.0
ASSUMED_EMISSION_HEIGHT_KM = 110.0
ASSUMED_OVAL_LATITUDE_DEG = 70.0


def _polar_circle():
    radius = EARTH_RADIUS_KM + ASSUMED_EMISSION_HEIGHT_KM
    latitude = math.radians(ASSUMED_OVAL_LATITUDE_DEG)
    phase = np.linspace(0, 2 * math.pi, 96, endpoint=False)
    return np.column_stack((
        radius * math.cos(latitude) * np.cos(phase),
        radius * math.cos(latitude) * np.sin(phase),
        np.full_like(phase, radius * math.sin(latitude)),
    ))


def _look_at(position, target, north):
    forward = target - position
    forward /= np.linalg.norm(forward)
    down = -north + np.dot(north, forward) * forward
    if np.linalg.norm(down) < 1e-8:
        down = np.array([0.0, 1.0, 0.0])
        down -= np.dot(down, forward) * forward
    down /= np.linalg.norm(down)
    right = np.cross(down, forward)
    return np.stack((right, down, forward))


def _body_from_gse(quaternions, direction):
    matrices = Rotation.from_quat(quaternions).as_matrix()
    return matrices if direction == "gse_to_body" else matrices.swapaxes(-1, -2)


def fit_fixed_camera(observations):
    """Fit one mounting rotation and pinhole intrinsics to several image ovals."""
    if len(observations) < 6:
        raise ValueError("Camera estimate needs at least 6 frames with orbit, quaternion and oval.")
    positions = np.asarray([item["position"] for item in observations], dtype=float)
    quaternions = np.asarray([item["quaternion"] for item in observations], dtype=float)
    fixed_from_gse = np.asarray([item["fixed_from_gse"] for item in observations])
    ellipses = [item["ellipse"] for item in observations]
    centers = np.asarray([ellipse[0] for ellipse in ellipses])
    axes = np.asarray([ellipse[1] for ellipse in ellipses]) / 2
    angles = np.radians([ellipse[2] for ellipse in ellipses])
    if (
        not np.all(np.isfinite(positions))
        or not np.all(np.isfinite(quaternions))
        or not np.all(np.isfinite(centers))
        or not np.all(np.isfinite(axes))
        or not np.all(np.isfinite(angles))
        or np.any(axes <= 0)
        or np.any(np.linalg.norm(quaternions, axis=1) < 1e-8)
    ):
        raise ValueError("Camera observations contain invalid geometry or quaternions.")
    circle = _polar_circle()
    world_circle = np.einsum("nji,kj->nki", fixed_from_gse, circle)
    relative = world_circle - positions[:, None, :]
    distances = np.linalg.norm(relative.mean(axis=1), axis=1)
    if np.any(distances < 1):
        raise ValueError("Camera observations are too close to the assumed oval.")
    reference = int(np.argmax(axes.min(axis=1) / axes.max(axis=1)))
    center_gse = world_circle[reference].mean(axis=0)
    initial_view = _look_at(
        positions[reference], center_gse, fixed_from_gse[reference, 2]
    )
    focal = np.clip(
        axes[reference].max() * distances[reference] / np.linalg.norm(circle[0, :2]),
        101, 19999,
    )
    parameter_scale = np.array([1, 1, 1, 1, 100, 100])
    best = None
    best_direction = None
    best_errors = None
    best_depth = None
    for direction in ("gse_to_body", "body_to_gse"):
        body_from_gse = _body_from_gse(quaternions, direction)
        body_circle = np.einsum("nij,nkj->nki", body_from_gse, relative)

        def geometry(parameters):
            rotation = Rotation.from_rotvec(parameters[:3]).as_matrix()
            camera_circle = body_circle @ rotation.T
            depth = camera_circle[:, :, 2]
            denominator = np.where(np.abs(depth) < 1, 1, depth)
            pixels = (
                camera_circle[:, :, :2] / denominator[:, :, None]
                * math.exp(parameters[3]) + parameters[4:6]
            )
            offset = pixels - centers[:, None, :]
            oval_x = offset[:, :, 0] * np.cos(angles)[:, None] + offset[:, :, 1] * np.sin(angles)[:, None]
            oval_y = -offset[:, :, 0] * np.sin(angles)[:, None] + offset[:, :, 1] * np.cos(angles)[:, None]
            radial = np.sqrt(
                (oval_x / axes[:, 0, None]) ** 2
                + (oval_y / axes[:, 1, None]) ** 2
            )
            errors = (radial - 1) * axes.min(axis=1)[:, None]
            behind = np.minimum(depth, 0) / distances[:, None] * 1000
            return errors, behind, depth

        def residual(parameters):
            errors, behind, _ = geometry(parameters)
            return np.concatenate((errors.ravel(), behind.ravel()))

        for roll in (0, 90, 180, -90):
            view = Rotation.from_rotvec([0, 0, math.radians(roll)]).as_matrix() @ initial_view
            initial_rotation = view @ body_from_gse[reference].T
            initial = np.concatenate((
                Rotation.from_matrix(initial_rotation).as_rotvec(),
                [math.log(focal)], centers[reference],
            ))
            result = least_squares(
                residual, initial,
                bounds=(
                    [-2 * math.pi] * 3 + [math.log(100), -128, -128],
                    [2 * math.pi] * 3 + [math.log(20000), 640, 640],
                ),
                x_scale=parameter_scale, loss="soft_l1", f_scale=3,
                max_nfev=180,
            )
            if result.success and (best is None or result.cost < best.cost):
                best = result
                best_direction = direction
                best_errors, _, best_depth = geometry(result.x)
    if best is None:
        raise ValueError("Camera estimate did not converge.")
    errors = np.abs(best_errors)
    median_error = float(np.median(errors))
    p90_error = float(np.quantile(errors, 0.9))
    if np.any(best_depth <= 0) or median_error > 5 or p90_error > 12:
        raise ValueError(
            f"Fixed-camera/oval model is inconsistent (median {median_error:.1f}, p90 {p90_error:.1f} px)."
        )
    singular = np.linalg.svd(best.jac * parameter_scale, compute_uv=False)
    if singular[-1] / singular[0] < 1e-6:
        raise ValueError("Camera estimate is ambiguous: insufficient variation between frames.")
    fitted_focal = math.exp(best.x[3])
    if fitted_focal <= 101 or fitted_focal >= 19999:
        raise ValueError("Camera focal estimate reached its allowed bounds.")
    return {
        "camera_from_body": Rotation.from_rotvec(best.x[:3]).as_matrix().tolist(),
        "quaternion_direction": best_direction,
        "focal_px": fitted_focal,
        "principal_point": best.x[4:6].tolist(),
        "image_size": 512,
        "emission_height_km": ASSUMED_EMISSION_HEIGHT_KM,
        "oval_latitude_deg": ASSUMED_OVAL_LATITUDE_DEG,
        "median_error_px": median_error,
        "p90_error_px": p90_error,
        "frames_used": len(observations),
    }


def camera_pixels_to_earth(model, position, quaternion, fixed_from_gse, pixels):
    """Intersect estimated camera rays with the assumed auroral emission shell."""
    camera_from_body = np.asarray(model["camera_from_body"])
    body_from_gse = _body_from_gse(quaternion, model["quaternion_direction"])
    camera_from_gse = camera_from_body @ body_from_gse
    coordinates = (np.asarray(pixels) - model["principal_point"]) / model["focal_px"]
    camera_rays = np.column_stack((coordinates, np.ones(len(coordinates))))
    rays = camera_rays @ camera_from_gse
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    position = np.asarray(position)
    radius = EARTH_RADIUS_KM + model["emission_height_km"]
    b = rays @ position
    discriminant = b * b - (position @ position - radius * radius)
    distance = -b - np.sqrt(np.maximum(discriminant, 0))
    valid = (discriminant >= 0) & (distance > 0)
    intersection = position + distance[:, None] * rays
    fixed = intersection @ np.asarray(fixed_from_gse).T
    latitude = np.degrees(np.arctan2(fixed[:, 2], np.linalg.norm(fixed[:, :2], axis=1)))
    longitude = np.degrees(np.arctan2(fixed[:, 1], fixed[:, 0]))
    return latitude, longitude, valid
