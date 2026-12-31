import json
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import cv2
from PIL import Image, ImageDraw
from cdflib import cdfepoch, cdfwrite
from scipy.spatial.transform import Rotation

from smile_uvi import (
    OrbitGlobeWidget,
    SmileUviData,
    VideoPlayerWidget,
    SOURCE_CNSA,
)
from smile_camera import _look_at, camera_pixels_to_earth, fit_fixed_camera
from smile_caption import CAPTION_BAND_MARGIN, CAPTION_COLOUR
from smile_orbit import (
    _camera_basis,
    _aurora_emission,
    aurora_display_clip,
    _aurora_features,
    AURORA_ROW_CUTOFF,
    caption_row_exclusion,
    _earth_texture,
    _orbit_screen_points,
    _scene_geometry,
    _overlay_layout,
    _side_overlay_lines,
    OVERLAY_GROUPS,
    _split_orbit_segments,
    _texture_with_aurora,
    earth_fixed_from_gse,
    attitude_for_video_frame,
    parse_attitude_cdf,
    parse_nssdc_orbit_cdf,
    parse_oem_orbit,
    position_for_video_frame,
    render_orbit_scene,
    select_nssdc_orbit_product,
    select_orbit_product,
    select_attitude_product,
    satellite_overlay_lines,
    video_frame_time,
)


OEM_TEXT = """CCSDS_OEM_VERS = 2.0
COMMENT SMILE Orbit Ephemeris Message
META_START
OBJECT_NAME = SMILE
CENTER_NAME = EARTH
REF_FRAME = GSE
TIME_SYSTEM = UTC
META_STOP
2026-12-05T00:00:00 100000 0 10000 0 0 0
2026-12-05T12:00:00 0 100000 20000 0 0 0
2026-12-06T00:00:00 -100000 0 30000 0 0 0
"""


class TestOrbitProductSelection(unittest.TestCase):
    def test_prefers_daily_product_over_long_term_product(self):
        start = datetime(2026, 12, 5, tzinfo=timezone.utc)
        end = start + timedelta(days=1)
        long_term = {
            "descriptor": "PRED-ORBIT-LT-GSE",
            "begin_time": "2026-06-21T00:00:00",
            "end_time": "2029-06-30T00:00:00",
            "filename": "long-term.oem",
        }
        daily = {
            "descriptor": "PRED-ORBIT-GSE",
            "begin_time": "2026-12-05T00:00:00",
            "end_time": "2026-12-06T00:00:00",
            "filename": "daily.oem",
        }

        selected = select_orbit_product(
            [long_term, daily], start, end
        )

        self.assertIs(selected, daily)

    def test_ignores_files_that_do_not_cover_the_whole_day(self):
        start = datetime(2026, 12, 5, tzinfo=timezone.utc)
        end = start + timedelta(days=1)
        partial = {
            "descriptor": "PRED-ORBIT-GSE",
            "begin_time": "2026-12-05T12:00:00",
            "end_time": "2026-12-06T12:00:00",
            "filename": "partial.oem",
        }

        self.assertIsNone(select_orbit_product([partial], start, end))


class TestOemOrbitParsing(unittest.TestCase):
    def test_parses_day_positions_and_interpolates_by_video_frame(self):
        track = parse_oem_orbit(
            OEM_TEXT, date(2026, 12, 5), "daily.oem"
        )

        self.assertEqual(track["coordinate_frame"], "GSE")
        self.assertEqual(track["source_filename"], "daily.oem")
        self.assertEqual(len(track["points"]), 3)
        self.assertEqual(track["points"][0][0], 0)
        self.assertEqual(track["points"][1][0], 43200)
        self.assertEqual(track["points"][2][0], 86400)
        self.assertEqual(
            position_for_video_frame(track, 1, 3),
            (0.0, 100000.0, 20000.0),
        )
        np.testing.assert_allclose(
            position_for_video_frame(track, 2, 3),
            (-100000 * 2 / 3, 100000 / 3, 20000 + 10000 * 2 / 3),
        )

    def test_predictive_positions_are_not_frozen_outside_retained_coverage(self):
        track = parse_oem_orbit(OEM_TEXT, date(2026, 12, 5))
        track["points"] = track["points"][:2]
        self.assertIsNone(position_for_video_frame(track, 2, 3))

    def test_rejects_an_unsupported_reference_frame(self):
        text = OEM_TEXT.replace("REF_FRAME = GSE", "REF_FRAME = J2000")
        with self.assertRaisesRegex(ValueError, "Unsupported orbit"):
            parse_oem_orbit(text, date(2026, 12, 5))


class TestNssdcOrbitParsing(unittest.TestCase):
    def test_selects_latest_measured_orbit_for_requested_day(self):
        products = [
            {
                "product_class": "MEAS-ORBIT",
                "data_time": "2026-12-18 00:00:00",
                "file_version": "V01",
            },
            {
                "product_class": "MEAS-ORBIT",
                "data_time": "2026-12-18 00:00:00",
                "file_version": "V02",
            },
            {
                "product_class": "MEAS-ATT",
                "data_time": "2026-12-18 00:00:00",
                "file_version": "V99",
            },
        ]

        selected = select_nssdc_orbit_product(
            products, date(2026, 12, 18)
        )

        self.assertIs(selected, products[1])

    def test_parses_gse_positions_and_discards_fill_values(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "measured-orbit.cdf"
            writer = cdfwrite.CDF(path, delete=True)
            writer.write_var(
                {
                    "Variable": "EPOCH",
                    "Data_Type": cdfwrite.CDF.CDF_TIME_TT2000,
                    "Num_Elements": 1,
                    "Rec_Vary": True,
                    "Dim_Sizes": [],
                },
                var_data=cdfepoch.compute_tt2000(
                    [
                        [2026, 12, 18, 0, 0, 0, 0, 0, 0],
                        [2026, 12, 18, 12, 0, 0, 0, 0, 0],
                        [2026, 12, 18, 23, 59, 59, 0, 0, 0],
                        [2026, 12, 19, 0, 0, 0, 0, 0, 0],
                    ]
                ),
            )
            writer.write_var(
                {
                    "Variable": "POSITION_GSE",
                    "Data_Type": cdfwrite.CDF.CDF_DOUBLE,
                    "Num_Elements": 1,
                    "Rec_Vary": True,
                    "Dim_Sizes": [3],
                },
                var_attrs={"COORDINATE_SYSTEM": "GSE"},
                var_data=np.array(
                    [
                        [10000.0, 0.0, 0.0],
                        [0.0, 20000.0, 0.0],
                        [-1e31, -1e31, -1e31],
                        [30000.0, 0.0, 0.0],
                    ]
                ),
            )
            writer.close()

            track = parse_nssdc_orbit_cdf(
                path, date(2026, 12, 18)
            )

        self.assertEqual(track["coordinate_frame"], "GSE")
        self.assertEqual(track["product_type"], "MEAS-ORBIT")
        self.assertEqual(track["source_filename"], "measured-orbit.cdf")
        self.assertEqual(
            track["points"],
            [
                [0.0, 10000.0, 0.0, 0.0],
                [43200.0, 0.0, 20000.0, 0.0],
            ],
        )
        self.assertEqual(
            position_for_video_frame(track, 12, 25),
            (0.0, 20000.0, 0.0),
        )
        self.assertIsNone(
            position_for_video_frame(track, 24, 25)
        )


class TestMeasuredAttitude(unittest.TestCase):
    def test_selects_latest_attitude_from_either_catalogue(self):
        for descriptor, version, begin in (
            ("descriptor", "item_version", "begin_time"),
            ("product_class", "file_version", "data_time"),
        ):
            products = [
                {descriptor: "MEAS-ATT", version: "V01", begin: "2026-12-18"},
                {descriptor: "MEAS-ATT", version: "V02", begin: "2026-12-18"},
                {descriptor: "MEAS-ORBIT", version: "V99", begin: "2026-12-18"},
                {descriptor: "MEAS-ATT", version: "V99", begin: "2026-12-19"},
            ]
            self.assertIs(select_attitude_product(products, date(2026, 12, 18)), products[1])

    def test_parses_column_epochs_and_respects_angular_wrap_and_missing_data(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "attitude.cdf"
            writer = cdfwrite.CDF(path, delete=True)
            writer.write_var(
                {
                    "Variable": "EPOCH", "Data_Type": cdfwrite.CDF.CDF_TIME_TT2000,
                    "Num_Elements": 1, "Rec_Vary": True, "Dim_Sizes": [1],
                },
                var_data=np.asarray(cdfepoch.compute_tt2000([
                    [2026, 12, 18, 0, 0, second, 0, 0, 0]
                    for second in (0, 10, 20, 30)
                ])).reshape(-1, 1),
            )
            writer.write_var(
                {
                    "Variable": "ATTITUDE_GSE", "Data_Type": cdfwrite.CDF.CDF_DOUBLE,
                    "Num_Elements": 1, "Rec_Vary": True, "Dim_Sizes": [3],
                },
                var_attrs={"COORDINATE_SYSTEM": "GSE", "UNITS": "degrees"},
                var_data=np.array([
                    [179, 20, 30], [-179, 30, 40], [-1e31] * 3, [-170, 40, 50],
                ]),
            )
            writer.close()
            attitude = parse_attitude_cdf(path, date(2026, 12, 18), "CNSA/NSSDC")
        track = {
            "date": "2026-12-18", "attitude": attitude,
            "frame_times": [
                "2026-12-18T00:00:05Z", "2026-12-18T00:00:20Z",
                "2026-12-18T00:00:35Z",
            ],
        }
        self.assertEqual(attitude_for_video_frame(track, 0, 3), (-180, 25, 35))
        self.assertIsNone(attitude_for_video_frame(track, 1, 3))
        self.assertIsNone(attitude_for_video_frame(track, 2, 3))
        self.assertEqual(attitude["source_agency"], "CNSA/NSSDC")
        self.assertIn("no Quaternion_GSE", attitude["quaternion_status"])

    def test_nssdc_attitude_uses_attitude_catalogue_not_orbit_catalogue(self):
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"success": True, "page": {"total": 1, "records": [{
                "product_class": "MEAS-ATT", "file_name": "attitude.cdf",
                "data_time": "2026-12-18", "file_version": "V01", "tsy_id": 477,
            }]}},
        )
        with patch("requests.Session.post", return_value=response) as post:
            import requests
            with requests.Session() as session:
                products = SmileUviData(Path("data")).query_attitude_products(
                    session, datetime(2026, 12, 18), datetime(2026, 12, 19), SOURCE_CNSA
                )
        self.assertEqual(post.call_args.kwargs["data"]["aux_type"], "MAF")
        self.assertEqual(products[0]["tsy_id"], 477)


class TestSatelliteOverlay(unittest.TestCase):
    def test_gse_attitude_and_subsatellite_groups_stay_on_one_side(self):
        track = {
            "date": "2026-12-18", "frame_times": ["2026-12-18T00:00:00Z"],
            "points": [[0, 10000, 20000, 30000], [86400, 10000, 20000, 30000]],
            "attitude": {"points": [[0, 10, 20, 30], [86400, 10, 20, 30]]},
        }
        for label, keys in OVERLAY_GROUPS:
            if label not in {"GSE", "ATT", "Lat/Lon"}:
                continue
            left, right = satellite_overlay_lines(track, 0, 1, set(keys))
            with self.subTest(group=label):
                self.assertEqual(len(left) + len(right), len(keys))
                if label == "GSE":
                    self.assertEqual(right, [])
                    self.assertEqual(left, ["X +10,000 km", "Y +20,000 km", "Z +30,000 km"])
                else:
                    self.assertEqual(left, [])

    def test_three_columns_keep_telemetry_outside_a_larger_central_scene(self):
        track = {
            "date": "2026-12-18", "frame_times": ["2026-12-18T12:00:00Z"],
            "points": [[0, 100000, -20000, 30000], [86400, 100000, -20000, 30000]],
            "source_agency": "CNSA/NSSDC", "product_type": "MEAS-ORBIT",
            "attitude": {"points": [[0, 10, 20, 30], [86400, 10, 20, 30]]},
        }
        left, right = satellite_overlay_lines(
            track, 0, 1, ellipse=((250, 200), (60, 100), 30)
        )
        left, right = _side_overlay_lines(left), _side_overlay_lines(right)
        for width, height in ((160, 160), (340, 240), (600, 240), (520, 540)):
            font, line_height, box = _overlay_layout(width, height, left, right)
            center, radius = _scene_geometry(width, height, scene_box=box)
            with self.subTest(size=(width, height)):
                self.assertLessEqual(8 + max(font.getlength(line) for line in left), box[0] - 8)
                self.assertGreaterEqual(
                    width - 8 - max(font.getlength(line) for line in right), box[2] + 8
                )
                self.assertGreaterEqual(center[0] - 1.58 * radius, box[0])
                self.assertLessEqual(center[0] + 1.58 * radius, box[2])
                self.assertLessEqual(max(len(left), len(right)) * line_height, height - 60)
                if (width, height) == (340, 240):
                    _, previous_radius = _scene_geometry(width, height, footer_height=114)
                    self.assertGreaterEqual(radius, previous_radius * 1.5)

    def test_coordinates_use_physical_distance_and_earth_fixed_subpoint(self):
        timestamp = datetime(2026, 12, 18, tzinfo=timezone.utc)
        latitude, longitude = np.radians([30, 45])
        fixed = 30000 * np.array([
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude), np.sin(latitude),
        ])
        position = earth_fixed_from_gse(timestamp).T @ fixed
        track = {
            "date": "2026-12-18", "frame_times": [timestamp.isoformat()],
            "points": [[0, *position], [86400, *position]],
            "source_agency": "ESA", "product_type": "PRED-ORBIT",
            "attitude": {"points": [[0, 10, 20, 30], [86400, 10, 20, 30]]},
        }
        left, right = satellite_overlay_lines(track, 0, 1)
        self.assertEqual(left[:2], ["00:00:00 UTC", "Alt ~23,629 km"])
        self.assertEqual(left[-2:], ["Source: ESA", "Orbit: predictive"])
        self.assertEqual(len(left), 7)
        self.assertEqual(right, [
            "Subsat lat (geoc.) +30.00 deg", "Subsat lon +45.00 deg", "Earth-centre dist. 30,000 km",
            "Eccentricity: no ellipse",
            "ATT X +10.00 deg", "ATT Y +20.00 deg", "ATT Z +30.00 deg",
        ])
        self.assertEqual(len(right), 7)
        selected_left, selected_right = satellite_overlay_lines(
            track, 0, 1, {"x", "latitude", "attitude_z", "agency"}
        )
        self.assertEqual(selected_left, [f"X {position[0]:+,.0f} km", "Source: ESA"])
        self.assertEqual(selected_right, [
            "Subsat lat (geoc.) +30.00 deg", "ATT Z +30.00 deg",
        ])
        self.assertEqual(satellite_overlay_lines(track, 0, 1, set()), ([], []))

    def test_image_ellipse_eccentricity_and_individual_visibility(self):
        for axes, expected in (((100, 100), "0.000"), ((60, 100), "0.800")):
            ellipse = ((250, 200), axes, 45)
            left, right = satellite_overlay_lines(
                {}, 0, 1, {"eccentricity"}, ellipse=ellipse
            )
            self.assertEqual(left, [])
            self.assertEqual(right, [f"Eccentricity (image) {expected}"])
            self.assertEqual(
                satellite_overlay_lines({}, 0, 1, set(), ellipse=ellipse), ([], [])
            )

    def test_missing_coverage_is_not_shown_as_frozen_measured_values(self):
        track = {
            "date": "2026-12-18", "frame_times": ["2026-12-18T23:00:00Z"],
            "points": [[0, 10000, 0, 0], [100, 20000, 0, 0]],
            "product_type": "MEAS-ORBIT", "source_agency": "CNSA/NSSDC",
            "attitude": {"points": [[0, 10, 20, 30], [100, 20, 30, 40]]},
        }
        left, right = satellite_overlay_lines(track, 0, 1, {"x", "attitude_x"})
        self.assertEqual(left, ["X GSE: no data"])
        self.assertEqual(right, ["ATT X: no data"])

    def test_estimated_slot_time_is_marked_and_status_count_mismatch_degrades(self):
        track = {
            "date": "2026-12-18", "frame_times": ["2026-12-18T01:00:00Z"],
            "frame_time_estimated": [True],
        }
        self.assertEqual(
            satellite_overlay_lines(track, 0, 1, {"utc"}), (["~01:00:00 UTC"], [])
        )
        # The player may report a frame count that differs from the number
        # of stored statuses; the overlay keeps using the stored ones.
        self.assertEqual(
            satellite_overlay_lines(track, 0, 7, {"utc"}), (["~01:00:00 UTC"], [])
        )
        track["frame_time_estimated"] = []
        self.assertEqual(
            satellite_overlay_lines(track, 0, 1, {"utc"}), (["01:00:00 UTC"], [])
        )

    def test_written_timestamps_stay_authoritative_when_the_count_differs(self):
        track = {
            "date": "2026-12-18",
            "frame_times": [
                "2026-12-18T00:00:00Z",
                "2026-12-18T12:00:00Z",
                "2026-12-18T23:00:00Z",
            ],
            "points": [[0, 100000, 0, 0], [86400, -100000, 0, 0]],
        }
        self.assertEqual(
            video_frame_time(track, 1, 5),
            datetime(2026, 12, 18, 12, tzinfo=timezone.utc),
        )
        self.assertEqual(
            video_frame_time(track, 9, 0),
            datetime(2026, 12, 18, 23, tzinfo=timezone.utc),
        )
        self.assertIsNotNone(position_for_video_frame(track, 1, 0))


class TestFixedCameraEstimate(unittest.TestCase):
    @staticmethod
    def _observations():
        radius, latitude = 6481, np.radians(70)
        phase = np.linspace(0, 2 * np.pi, 128, endpoint=False)
        circle = radius * np.column_stack((
            np.cos(latitude) * np.cos(phase),
            np.cos(latitude) * np.sin(phase),
            np.full_like(phase, np.sin(latitude)),
        ))
        mount = Rotation.from_euler("xyz", [7, -11, 13], degrees=True).as_matrix()
        observations = []
        for index in range(10):
            position = np.array([
                10000 + index * 1800, 8000 * np.sin(index * 0.7), 23000 + index * 700,
            ], dtype=float)
            camera_from_gse = (
                Rotation.from_rotvec([0, 0, index * 0.2]).as_matrix()
                @ _look_at(position, circle.mean(axis=0), np.array([0, 0, 1]))
            )
            body_from_gse = mount.T @ camera_from_gse
            quaternion = Rotation.from_matrix(body_from_gse).as_quat()
            projected = (circle - position) @ camera_from_gse.T
            pixels = projected[:, :2] / projected[:, 2:] * 900 + [255, 240]
            observations.append({
                "position": position, "quaternion": quaternion,
                "fixed_from_gse": np.eye(3),
                "ellipse": cv2.fitEllipse(pixels.astype(np.float32)),
                "pixels": pixels, "circle": circle,
            })
        return observations, mount

    def test_recovers_fixed_alignment_and_projects_only_earth_intersections(self):
        observations, mount = self._observations()
        model = fit_fixed_camera(observations)
        self.assertEqual(model["quaternion_direction"], "gse_to_body")
        self.assertAlmostEqual(model["focal_px"], 900, delta=0.2)
        np.testing.assert_allclose(model["camera_from_body"], mount, atol=0.001)
        observation = observations[4]
        pixels = np.vstack((observation["pixels"], [10000, 10000]))
        latitude, longitude, valid = camera_pixels_to_earth(
            model, observation["position"], observation["quaternion"], np.eye(3), pixels
        )
        self.assertTrue(np.all(valid[:-1]))
        self.assertFalse(valid[-1])
        np.testing.assert_allclose(latitude[:-1], 70, atol=0.02)
        expected = np.degrees(np.arctan2(
            observation["circle"][:, 1], observation["circle"][:, 0]
        ))
        delta = (longitude[:-1] - expected + 180) % 360 - 180
        np.testing.assert_allclose(delta, 0, atol=0.02)

    def test_rejects_insufficient_and_ambiguous_observations(self):
        observations, _ = self._observations()
        with self.assertRaisesRegex(ValueError, "at least 6"):
            fit_fixed_camera(observations[:5])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            fit_fixed_camera([observations[0]] * 6)


class TestOrbitRendering(unittest.TestCase):
    @staticmethod
    def _uvi_oval():
        y, x = np.indices((128, 128))
        frame = np.full((128, 128, 3), (20, 60, 100), dtype=np.uint8)
        radius = np.sqrt(((x - 74) / 16) ** 2 + ((y - 55) / 19) ** 2)
        frame[(radius > 0.87) & (radius < 1.08)] = (155, 200, 235)
        return frame

    def test_deep_space_and_legends_do_not_change_earth_texture(self):
        background = np.full((128, 128, 3), (20, 60, 100), dtype=np.uint8)
        background[115:] = (255, 180, 0)
        background[10, 10] = (255, 255, 255)
        background[20, 30] = (255, 255, 255)
        np.testing.assert_array_equal(
            _texture_with_aurora(background, 720, 360),
            np.asarray(_earth_texture(720, 360)),
        )

    def test_ellipse_eccentricity_is_not_distorted_by_rectangular_images(self):
        frame = Image.new("RGB", (320, 160), (20, 60, 100))
        ImageDraw.Draw(frame).ellipse(
            (100, 50, 220, 110), outline=(155, 200, 235), width=5
        )
        _, ellipse = _aurora_features(np.asarray(frame))
        self.assertIsNotNone(ellipse)
        axes = ellipse[1]
        eccentricity = np.sqrt(1 - (min(axes) / max(axes)) ** 2)
        self.assertAlmostEqual(eccentricity, np.sqrt(0.75), delta=0.03)

    def test_experimental_projection_requires_explicit_opt_in(self):
        with patch("smile_orbit._estimated_aurora_emission", return_value=None) as projection:
            render_orbit_scene(None, {}, 0, 1, (340, 360))
            projection.assert_not_called()
            render_orbit_scene(
                None, {}, 0, 1, (340, 360), experimental_projection=True
            )
            projection.assert_called_once()

    def test_oval_maps_only_to_a_circumpolar_band(self):
        emission = _aurora_emission(self._uvi_oval(), 720, 360)
        latitude = np.linspace(90, -90, 360)
        self.assertGreater(np.count_nonzero(emission > 0.1), 500)
        self.assertEqual(
            np.count_nonzero(emission[(latitude >= 82) | (latitude <= 58)]), 0
        )
        np.testing.assert_allclose(emission[:, 0], emission[:, -1], atol=1e-5)

    def test_flattened_and_partial_ovals_remain_visible(self):
        y, x = np.indices((512, 512))
        angle = np.radians(35)
        dx, dy = x - 270, y - 210
        oval_x = dx * np.cos(angle) + dy * np.sin(angle)
        oval_y = -dx * np.sin(angle) + dy * np.cos(angle)
        radius = np.sqrt((oval_x / 110) ** 2 + (oval_y / 22) ** 2)
        oval = (radius > 0.82) & (radius < 1.18)
        for partial in (False, True):
            frame = np.full((512, 512, 3), (20, 60, 100), dtype=np.uint8)
            visible = oval & ((oval_x < 60) if partial else True)
            frame[visible] = (155, 200, 235)
            emission = _aurora_emission(frame, 720, 360)
            with self.subTest(partial=partial):
                self.assertGreater(np.count_nonzero(emission > 0.1), 500)

    def test_planet_limb_without_aurora_is_not_projected(self):
        frame = Image.new("RGB", (512, 512), (20, 60, 100))
        ImageDraw.Draw(frame).arc(
            (8, 8, 502, 502), -70, 70, fill=(210, 240, 255), width=6
        )
        emission = _aurora_emission(np.asarray(frame), 720, 360)
        self.assertEqual(np.count_nonzero(emission), 0)

    @staticmethod
    def _oval_with_outer_arc(planet):
        frame = Image.new("RGB", (512, 512), (20, 60, 100))
        draw = ImageDraw.Draw(frame)
        if planet:
            draw.ellipse((106, 80, 406, 380), fill=(30, 90, 150))
        draw.ellipse(
            (146, 130, 366, 330), outline=(155, 200, 235), width=8
        )
        draw.arc(
            (106, 80, 406, 380), -80, 80, fill=(210, 240, 255), width=7
        )
        return np.asarray(frame)

    def test_luminous_planet_limb_does_not_form_a_second_polar_ring(self):
        emission = _aurora_emission(self._oval_with_outer_arc(True), 720, 360)
        latitude = np.linspace(90, -90, 360)
        self.assertLess(
            np.count_nonzero(emission[(latitude >= 58) & (latitude <= 66)] > 0.1),
            30,
        )
        self.assertGreater(
            np.count_nonzero(emission[(latitude >= 68) & (latitude <= 74)] > 0.1),
            500,
        )

    def test_outer_auroral_arc_on_uniform_background_is_not_removed_as_limb(self):
        emission = _aurora_emission(self._oval_with_outer_arc(False), 720, 360)
        latitude = np.linspace(90, -90, 360)
        self.assertGreater(
            np.count_nonzero(emission[(latitude >= 58) & (latitude <= 66)] > 0.1),
            200,
        )

    def test_limb_close_to_the_auroral_ellipse_is_preserved(self):
        frame = Image.new("RGB", (512, 512), (20, 60, 100))
        draw = ImageDraw.Draw(frame)
        draw.ellipse((116, 90, 396, 370), fill=(30, 90, 150))
        draw.ellipse((128, 107, 384, 353), outline=(155, 200, 235), width=8)
        draw.arc((116, 90, 396, 370), -40, 40, fill=(210, 240, 255), width=7)
        contrast, ellipse = _aurora_features(np.asarray(frame))
        self.assertIsNotNone(ellipse)
        self.assertGreater(float(contrast[230, 394]), 25)

    def test_reflected_arc_connected_to_limb_is_removed_away_from_oval(self):
        frame = Image.new("RGB", (512, 512), (20, 60, 100))
        draw = ImageDraw.Draw(frame)
        draw.ellipse((16, 16, 496, 496), fill=(30, 90, 150))
        draw.ellipse((255, 90, 365, 180), outline=(155, 200, 235), width=7)
        draw.arc((142, 70, 502, 430), -110, 110, fill=(210, 240, 255), width=6)
        source = np.asarray(frame)
        features = _aurora_features(source)
        emission = _aurora_emission(source, 720, 360, features=features)
        latitude = np.linspace(90, -90, 360)
        separation = np.abs((90 - latitude) / 20 - 1) * min(features[1][1]) / 2
        self.assertLess(
            np.count_nonzero(
                emission[(latitude >= 58) & (latitude <= 65) & (separation > 20)] > 0.1
            ), 30
        )
        self.assertGreater(
            np.count_nonzero(emission[(latitude >= 68) & (latitude <= 74)] > 0.1), 500
        )

    def test_earth_longitudes_follow_utc_in_the_gse_frame(self):
        noon = earth_fixed_from_gse(
            datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
        )
        midnight = earth_fixed_from_gse(
            datetime(2026, 12, 21, 0, tzinfo=timezone.utc)
        )
        noon_longitude = np.degrees(np.arctan2(noon[1, 0], noon[0, 0]))
        midnight_longitude = np.degrees(
            np.arctan2(midnight[1, 0], midnight[0, 0])
        )
        declination = np.degrees(np.arcsin(noon[2, 0]))
        self.assertLess(abs(noon_longitude), 3)
        self.assertGreater(abs(midnight_longitude), 177)
        self.assertAlmostEqual(declination, -23.44, delta=0.2)
        camera = _camera_basis(north=noon[2])
        self.assertGreater(np.dot(camera[2], noon[2]), 0.9)

    def test_satellite_uses_actual_nonuniform_frame_timestamps(self):
        track = {
            "date": "2026-12-05",
            "points": [[0, 10000, 0, 0], [86400, 96400, 0, 0]],
            "frame_times": [
                "2026-12-05T00:00:10+00:00",
                "2026-12-05T00:09:00+00:00",
                "2026-12-05T23:54:30+00:00",
            ],
        }
        self.assertEqual(position_for_video_frame(track, 1, 3), (10540, 0, 0))
        self.assertEqual(
            video_frame_time(track, 1, 3),
            datetime(2026, 12, 5, 0, 9, tzinfo=timezone.utc),
        )

    def test_camera_frames_whole_orbit_in_wide_and_narrow_panels(self):
        points = [
            [index * 3600, *position]
            for index, position in enumerate(
                [
                    (100000, 0, 0), (-100000, 0, 0),
                    (0, 100000, 0), (0, -100000, 0),
                    (0, 0, 100000), (0, 0, -100000),
                ]
            )
        ]
        for size in ((160, 160), (240, 600), (600, 240)):
            center, radius = _scene_geometry(*size)
            for follow in (False, True):
                camera = _camera_basis((100000, 0, 0), follow)
                projected = _orbit_screen_points(
                    {"points": points}, center, radius, camera
                )
                for x, y, _depth, _time in projected:
                    with self.subTest(size=size, follow=follow, x=x, y=y):
                        self.assertGreaterEqual(x - 8, 12)
                        self.assertLessEqual(x + 8, size[0] - 12)
                        self.assertGreaterEqual(y - 8, 36)
                        self.assertLessEqual(y + 8, size[1] - 36)

    def test_follow_camera_changes_view_but_keeps_north_pole_visible(self):
        stable = _camera_basis((100000, 0, 0), False)
        following = _camera_basis((100000, 0, 0), True)
        self.assertFalse(np.allclose(stable[0], following[0]))
        self.assertGreater(stable[2][2], 0.9)
        self.assertGreater(following[2][2], 0.9)

        track = parse_oem_orbit(OEM_TEXT, date(2026, 12, 5))
        normal = np.asarray(render_orbit_scene(None, track, 0, 3, (260, 280)))
        follow = np.asarray(render_orbit_scene(
            None, track, 0, 3, (260, 280), follow_satellite=True
        ))
        self.assertFalse(np.array_equal(normal, follow))

    def test_aurora_remains_prominent_in_polar_view(self):
        uvi = self._uvi_oval()
        base = np.asarray(render_orbit_scene(None, None, 0, 25, (420, 420)))
        aurora = np.asarray(render_orbit_scene(uvi, None, 0, 25, (420, 420)))
        brighter = aurora.astype(float) - base.astype(float)
        self.assertGreater(np.count_nonzero(brighter[:, :, 1] > 80), 200)

    def test_orbit_trail_stops_at_current_time(self):
        points = [
            (0.0, 0.0, -1.0, 0.0),
            (10.0, 10.0, 1.0, 10.0),
            (20.0, 20.0, 1.0, 20.0),
        ]

        trail, remaining = _split_orbit_segments(points, 15.0)

        self.assertEqual(len(trail), 2)
        self.assertEqual(trail[-1][1], (15.0, 15.0, 1.0, 15.0))
        self.assertEqual(
            remaining,
            [((15.0, 15.0, 1.0, 15.0), points[2])],
        )

    def test_renders_video_texture_and_orbit_to_requested_size(self):
        track = parse_oem_orbit(
            OEM_TEXT, date(2026, 12, 5), "daily.oem"
        )
        uvi_frame = np.zeros((96, 96, 3), dtype=np.uint8)
        uvi_frame[30:44, 38:62] = (220, 245, 255)

        rendered = render_orbit_scene(
            uvi_frame, track, 1, 3, (260, 280)
        )

        self.assertEqual(rendered.size, (260, 280))
        self.assertGreater(np.asarray(rendered).std(), 20)

    def test_continents_rotate_between_video_positions(self):
        morning = np.asarray(
            render_orbit_scene(None, {"date": "2026-12-05"}, 0, 25, (220, 220))
        )
        midday = np.asarray(
            render_orbit_scene(None, {"date": "2026-12-05"}, 12, 25, (220, 220))
        )

        self.assertFalse(np.array_equal(morning, midday))


class TestAuroraDisplayNormalization(unittest.TestCase):
    def test_no_caption_keeps_the_fixed_window(self):
        self.assertEqual(aurora_display_clip(None), (3.0, 16.0))
        self.assertEqual(
            aurora_display_clip({"max_counts": 6018}), (3.0, 16.0)
        )

    def test_exposure_moves_the_window(self):
        floor, span = aurora_display_clip(
            {"exposure_seconds": 2.0, "max_counts": 6018}
        )
        self.assertAlmostEqual(floor, 4.5)
        self.assertAlmostEqual(span, 24.0)

    def test_extreme_exposures_are_clamped(self):
        floor, span = aurora_display_clip(
            {"exposure_seconds": 100.0, "max_counts": 1}
        )
        self.assertAlmostEqual(floor, 0.75)
        self.assertAlmostEqual(span, 4.0)
        floor, span = aurora_display_clip(
            {"exposure_seconds": 0.01, "max_counts": 1}
        )
        self.assertAlmostEqual(floor, 12.0)
        self.assertAlmostEqual(span, 64.0)

    def test_broken_caption_values_fall_back(self):
        for caption_values in (
            {"exposure_seconds": 0, "max_counts": 5},
            {"exposure_seconds": None, "max_counts": None},
            {"exposure_seconds": "x", "max_counts": 5},
        ):
            self.assertEqual(
                aurora_display_clip(caption_values), (3.0, 16.0)
            )


class TestVideoPlayerOrbitSynchronization(unittest.TestCase):
    class FakeVideoCapture:
        def __init__(self):
            self.pos = 1
            self.frames = 25

        def get(self, prop):
            if prop == cv2.CAP_PROP_POS_FRAMES:
                return self.pos
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return self.frames
            if prop == cv2.CAP_PROP_FPS:
                return 5.0
            return 0

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_POS_FRAMES:
                self.pos = int(value)
            return True

        def read(self):
            self.pos += 1
            return True, np.zeros((8, 8, 3), dtype=np.uint8)

    def test_playback_and_seek_update_the_orbit_frame(self):
        track = {
            "date": "2026-12-05",
            "points": [
                [0, 100000, 0, 0],
                [86400, -100000, 0, 0],
            ],
        }
        capture = self.FakeVideoCapture()
        player = SimpleNamespace(
            _cap=capture,
            _playing=True,
            _after_id=None,
            _total_frames=25,
            _updating_seek=False,
            _set_seek=lambda value: player.seek_values.append(value),
            update_idletasks=lambda: None,
            after=lambda delay, callback: 1,
            stop_playback=lambda: setattr(player, "_playing", False),
        )
        player.seek_values = []
        player._tick = lambda: VideoPlayerWidget._tick(player)

        rendered_positions = []

        def show_frame(_frame, frame_index):
            rendered_positions.append(
                position_for_video_frame(track, frame_index, 25)
            )

        player._show_frame = show_frame

        VideoPlayerWidget._tick(player)
        playback_position = rendered_positions[-1]
        self.assertEqual(playback_position, (88000.0, 0.0, 0.0))
        self.assertEqual(player.seek_values, [2])

        player._updating_seek = False
        VideoPlayerWidget._on_seek(player, "12")
        seek_position = rendered_positions[-1]
        self.assertEqual(seek_position, (0.0, 0.0, 0.0))
        self.assertIsNot(playback_position, seek_position)

    def test_selecting_a_video_before_the_first_frame_keeps_the_view_usable(self):
        track = {
            "date": "2026-12-01",
            "frame_times": [
                "2026-12-01T00:00:16Z",
                "2026-12-01T01:00:16Z",
                "2026-12-01T02:00:16Z",
            ],
            "frame_time_estimated": [False, False, True],
            "points": [[0, 100000, 0, 0], [86400, -100000, 0, 0]],
        }
        globe = SimpleNamespace(
            _track=None,
            _uvi_frame=None,
            _frame_index=0,
            _frame_count=0,
        )
        rendered = []

        def redraw():
            rendered.append(
                render_orbit_scene(
                    globe._uvi_frame,
                    globe._track,
                    globe._frame_index,
                    globe._frame_count,
                    (200, 200),
                )
            )

        globe._redraw = redraw
        OrbitGlobeWidget.set_orbit(globe, track)
        self.assertEqual(globe._frame_count, 3)
        self.assertEqual(len(rendered), 1)
        self.assertEqual(rendered[0].size, (200, 200))

        OrbitGlobeWidget.set_orbit(globe, None)
        self.assertIsNone(globe._track)
        self.assertEqual(len(rendered), 2)


class TestVideoOrbitSidecar(unittest.TestCase):
    def test_create_video_copies_orbit_track_into_video_metadata(self):
        class FakeVideoWriter:
            def __init__(self, path, _codec, _fps, _size):
                self.path = Path(path)

            def isOpened(self):
                return True

            def write(self, _frame):
                pass

            def release(self):
                self.path.write_bytes(b"video")

        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            frames_dir = root / "frames_1samples"
            frames_dir.mkdir()
            Image.new("RGB", (4, 4), "navy").save(
                frames_dir / "frame_000000.png"
            )
            frame_times = ["2026-12-05T00:00:10+00:00"]
            camera_model = {"frames_used": 6, "median_error_px": 1.2}
            (frames_dir / "frame_meta.json").write_text(
                json.dumps({
                    "split": 2,
                    "date": "2026-12-05",
                    "frame_times": frame_times,
                    "frame_time_estimated": [False],
                    "camera_model": camera_model,
                    "camera_status": "Experimental camera candidate prepared.",
                }),
                encoding="utf-8",
            )
            orbit = {
                "date": "2026-12-05",
                "coordinate_frame": "GSE",
                "points": [[0, 100000, 0, 10000]],
            }
            (frames_dir / "orbit.json").write_text(
                json.dumps(orbit), encoding="utf-8"
            )
            attitude = {"points": [[0, 10, 20, 30], [86400, 20, 30, 40]]}
            (frames_dir / "attitude.json").write_text(
                json.dumps(attitude), encoding="utf-8"
            )
            video_path = root / "smile_uvi_20261205_1samples_1fps.mp4"

            with patch("smile_uvi.cv2.VideoWriter", FakeVideoWriter):
                SmileUviData(root).create_video(
                    frames_dir, video_path, 1, 1
                )

            sidecar = json.loads(
                video_path.with_suffix(".json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(sidecar["orbit"], orbit)
            self.assertEqual(sidecar["attitude"], attitude)
            self.assertEqual(sidecar["frame_times"], frame_times)
            player = SimpleNamespace()
            VideoPlayerWidget._load_frame_split(player, video_path)
            self.assertEqual(player._orbit_track["attitude"], attitude)
            self.assertEqual(player._orbit_track["camera_model"], camera_model)
            self.assertEqual(player._orbit_track["frame_time_estimated"], [False])
            self.assertEqual(
                video_frame_time(player._orbit_track, 0, 1),
                datetime(2026, 12, 5, 0, 0, 10, tzinfo=timezone.utc),
            )


if __name__ == "__main__":
    unittest.main()

class TestVideoPlayerLoadSequence(unittest.TestCase):
    """The orbit notification must not abort loading the first frame."""

    class FakeCapture:
        def __init__(self, frames=5):
            self.frames = frames
            self.pos = 0

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return self.frames
            if prop == cv2.CAP_PROP_POS_FRAMES:
                return self.pos
            return 0

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_POS_FRAMES:
                self.pos = int(value)
            return True

        def read(self):
            return True, np.zeros((10, 12, 3), dtype=np.uint8)

        def release(self):
            return None

    def test_load_video_reaches_the_first_frame_after_the_orbit_notify(self):
        with TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            video.write_bytes(b"placeholder file")
            (Path(tmp) / "clip.json").write_text(json.dumps({
                "split": 6,
                "date": "2026-12-01",
                "frame_times": [
                    "2026-12-01T00:00:16Z", "2026-12-01T01:00:16Z",
                    "2026-12-01T02:00:16Z", "2026-12-01T03:00:16Z",
                ],
                "frame_time_estimated": [False, False, False, False],
                "orbit": {"points": [[0, 100000, 0, 0], [86400, -100000, 0, 0]]},
            }), encoding="utf-8")
            events = []
            globe = SimpleNamespace(
                _track=None, _uvi_frame=None, _frame_index=0,
                _frame_count=0,
            )

            def redraw():
                render_orbit_scene(
                    globe._uvi_frame, globe._track, globe._frame_index,
                    globe._frame_count, (160, 160),
                )
                events.append(("render", globe._frame_count))

            globe._redraw = redraw
            player = SimpleNamespace(
                _cap=None, _video_path=None, _total_frames=0,
                _split=0, _orbit_track=None, _frame_index=0,
                on_orbit_loaded=lambda track: (
                    events.append(("orbit", len(track["frame_times"]))),
                    OrbitGlobeWidget.set_orbit(globe, track),
                ),
                seek_bar=SimpleNamespace(
                    config=lambda **kwargs: events.append(("scale", kwargs)),
                ),
                stop=lambda: None,
                _set_seek=lambda value: events.append(("seek", value)),
                _show_frame=lambda frame, index=None: events.append(
                    ("frame", index)
                ),
            )
            player._load_frame_split = lambda path: VideoPlayerWidget._load_frame_split(
                player, path
            )
            player._read_first_frame = lambda: VideoPlayerWidget._read_first_frame(player)

            # The player reports one frame more than stored
            # timestamps, which is the mismatch that used to abort.
            with patch("smile_uvi.cv2.VideoCapture", return_value=self.FakeCapture()):
                VideoPlayerWidget.load_video(player, video)

            self.assertEqual(player._total_frames, 5)
            self.assertEqual(
                [name for name, _ in events],
                ["orbit", "render", "scale", "seek", "frame"],
            )
            self.assertEqual(events[0][1], 4)
            self.assertEqual(events[1][1], 4)
            self.assertEqual(events[2][1], {"from_": 0, "to": 4})
            self.assertEqual(events[3][1], 0)
            self.assertEqual(events[4][1], 0)


class TestCaptionExclusion(unittest.TestCase):
    """The caption colour mask replaces the historical row-440 cut."""

    FIXTURE_DIR = Path("data/20261201/originals")
    GOLDEN_ELLIPSES = {
        "SMILE_UVI_QL_AURORA_20261201T000016_V01.png": (
            333.161, 187.625, 96.302, 113.839, 3.976),
        "SMILE_UVI_QL_AURORA_20261201T010016_V01.png": (
            333.232, 185.839, 96.639, 114.426, 31.438),
        "SMILE_UVI_QL_AURORA_20261201T020016_V01.png": (
            157.915, 61.975, 59.503, 207.862, 64.947),
        "SMILE_UVI_QL_AURORA_20261201T030016_V01.png": (
            327.179, 181.939, 92.208, 113.454, 38.749),
        "SMILE_UVI_QL_AURORA_20261201T040016_V01.png": (
            322.745, 177.831, 94.996, 117.387, 62.304),
        "SMILE_UVI_QL_AURORA_20261201T050016_V01.png": (
            319.536, 173.811, 96.124, 122.720, 68.633),
        "SMILE_UVI_QL_AURORA_20261201T060016_V01.png": (
            320.260, 172.595, 108.712, 126.833, 71.573),
        "SMILE_UVI_QL_AURORA_20261201T070016_V01.png": (
            315.219, 163.877, 109.130, 132.490, 89.937),
        "SMILE_UVI_QL_AURORA_20261201T080016_V01.png": (
            302.900, 139.287, 77.110, 114.208, 79.090),
        "SMILE_UVI_QL_AURORA_20261201T090016_V01.png": (
            310.647, 107.528, 36.804, 81.362, 95.446),
        "SMILE_UVI_QL_AURORA_20261201T100016_V01.png": (
            232.338, 35.982, 52.420, 195.573, 84.320),
        "SMILE_UVI_QL_AURORA_20261201T110020_V01.png": None,
        "SMILE_UVI_QL_AURORA_20261201T120020_V01.png": None,
        "SMILE_UVI_QL_AURORA_20261201T130020_V01.png": None,
        "SMILE_UVI_QL_AURORA_20261201T140020_V01.png": None,
        "SMILE_UVI_QL_AURORA_20261201T150020_V01.png": None,
        "SMILE_UVI_QL_AURORA_20261201T160020_V01.png": None,
        "SMILE_UVI_QL_AURORA_20261201T170021_V01.png": None,
        "SMILE_UVI_QL_AURORA_20261201T180021_V01.png": None,
        "SMILE_UVI_QL_AURORA_20261201T190021_V01.png": None,
    }

    @staticmethod
    def _oval_frame():
        frame = np.full((512, 512, 3), (20, 60, 100), dtype=np.uint8)
        y, x = np.indices((512, 512))
        tilt = np.radians(20)
        dx, dy = x - 256, y - 220
        oval_x = dx * np.cos(tilt) + dy * np.sin(tilt)
        oval_y = -dx * np.sin(tilt) + dy * np.cos(tilt)
        radius = np.sqrt((oval_x / 105.0) ** 2 + (oval_y / 30.0) ** 2)
        frame[(radius > 0.85) & (radius < 1.05)] = (155, 200, 235)
        return frame

    @staticmethod
    def _draw_caption(frame, top=452):
        for band_top, band_height in ((top, 10), (top + 20, 13), (top + 39, 14)):
            frame[band_top:band_top + band_height, 8:372:4] = CAPTION_COLOUR
        return frame

    def test_no_caption_falls_back_to_the_fixed_row_cut(self):
        exclude = caption_row_exclusion(self._oval_frame())
        expected = np.zeros(512, dtype=bool)
        expected[AURORA_ROW_CUTOFF:] = True
        np.testing.assert_array_equal(exclude, expected)

    def test_caption_bands_are_excluded_widened_by_the_margin(self):
        frame = self._draw_caption(self._oval_frame())
        exclude = caption_row_exclusion(frame)
        for row in (452, 472, 491):
            self.assertTrue(exclude[row], "row %d lies in a caption band" % row)
        self.assertTrue(exclude[452 - CAPTION_BAND_MARGIN])
        self.assertTrue(exclude[504 + CAPTION_BAND_MARGIN])
        for row in (AURORA_ROW_CUTOFF, 452 - CAPTION_BAND_MARGIN - 1, 511):
            self.assertFalse(exclude[row], "row %d stays outside every band" % row)
        self.assertEqual(
            np.count_nonzero(exclude),
            (504 + CAPTION_BAND_MARGIN) - (452 - CAPTION_BAND_MARGIN) + 1,
        )

    def test_ellipse_unchanged_when_caption_uses_its_historical_rows(self):
        _, plain = _aurora_features(self._oval_frame())
        _, captioned = _aurora_features(self._draw_caption(self._oval_frame()))
        self.assertIsNotNone(plain)
        self.assertIsNotNone(captioned)
        for value_a, value_b in zip(plain[0] + plain[1], captioned[0] + captioned[1]):
            self.assertAlmostEqual(float(value_a), float(value_b), delta=1.0)
        drift = abs(plain[2] - captioned[2])
        self.assertLess(min(drift, 180.0 - drift), 1.0)

    def test_caption_oval_above_the_old_cut_is_not_auroral_contrast(self):
        frame = self._oval_frame()
        ring = Image.fromarray(frame)
        ImageDraw.Draw(ring).ellipse(
            (140, 285, 380, 375), outline=CAPTION_COLOUR, width=6
        )
        frame = np.asarray(ring)
        exclude = caption_row_exclusion(frame)
        self.assertTrue(exclude[285])
        self.assertTrue(exclude[375])
        _, ellipse = _aurora_features(frame)
        self.assertIsNotNone(ellipse)
        self.assertLess(abs(ellipse[0][1] - 220.0), 10.0)
        self.assertLess(min(ellipse[1]), 90.0)

    @unittest.skipUnless(
        Path("data/20261201/originals").is_dir(),
        "the stored UVI fixtures are not present",
    )
    def test_stored_frame_ellipses_are_unchanged_by_the_mask(self):
        for name, expected in sorted(self.GOLDEN_ELLIPSES.items()):
            frame = np.asarray(Image.open(self.FIXTURE_DIR / name).convert("RGB"))
            _, ellipse = _aurora_features(frame)
            with self.subTest(name=name):
                if expected is None:
                    self.assertIsNone(ellipse)
                    continue
                self.assertIsNotNone(ellipse)
                (cx, cy), (axis_x, axis_y), angle = ellipse
                self.assertAlmostEqual(cx, expected[0], delta=0.05)
                self.assertAlmostEqual(cy, expected[1], delta=0.05)
                self.assertAlmostEqual(axis_x, expected[2], delta=0.05)
                self.assertAlmostEqual(axis_y, expected[3], delta=0.05)
                drift = abs(angle - expected[4])
                self.assertLess(min(drift, 180.0 - drift), 0.05)
