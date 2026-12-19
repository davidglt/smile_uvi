import json
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from cdflib import cdfepoch, cdfwrite

from smile_uvi import SmileUviData, VideoPlayerWidget
from smile_orbit import (
    _camera_basis,
    _aurora_emission,
    _earth_texture,
    _orbit_screen_points,
    _scene_geometry,
    _split_orbit_segments,
    _texture_with_aurora,
    earth_fixed_from_gse,
    parse_nssdc_orbit_cdf,
    parse_oem_orbit,
    position_for_video_frame,
    render_orbit_scene,
    select_nssdc_orbit_product,
    select_orbit_product,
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
        self.assertEqual(len(track["points"]), 2)
        self.assertEqual(track["points"][0][0], 0)
        self.assertEqual(track["points"][1][0], 43200)
        self.assertEqual(
            position_for_video_frame(track, 1, 3),
            (0.0, 100000.0, 20000.0),
        )
        self.assertEqual(
            position_for_video_frame(track, 2, 3),
            (0.0, 100000.0, 20000.0),
        )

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

    def test_oval_maps_only_to_a_circumpolar_band(self):
        emission = _aurora_emission(self._uvi_oval(), 720, 360)
        latitude = np.linspace(90, -90, 360)
        self.assertGreater(np.count_nonzero(emission > 0.1), 500)
        self.assertEqual(
            np.count_nonzero(emission[(latitude >= 82) | (latitude <= 58)]), 0
        )
        np.testing.assert_allclose(emission[:, 0], emission[:, -1], atol=1e-5)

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
            (frames_dir / "frame_meta.json").write_text(
                json.dumps({
                    "split": 2,
                    "date": "2026-12-05",
                    "frame_times": frame_times,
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
            self.assertEqual(sidecar["frame_times"], frame_times)
            player = SimpleNamespace()
            VideoPlayerWidget._load_frame_split(player, video_path)
            self.assertEqual(
                video_frame_time(player._orbit_track, 0, 1),
                datetime(2026, 12, 5, 0, 0, 10, tzinfo=timezone.utc),
            )


if __name__ == "__main__":
    unittest.main()
