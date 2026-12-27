"""Offline checks for the quick-look caption reader and its orbit comparison."""

import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

import smile_caption as caption


FIXTURE_DIR = Path("data/20261201/originals")
FIXTURE_CDF = Path("data/20261201/orbit")


def make_caption_image(path, colour=caption.CAPTION_COLOUR, rows=((452, 461), (472, 484), (491, 504)), glyph=(6, 9)):
    """Write a 512x512 image with glyph-sized blocks in the caption colour."""
    image = Image.new("RGB", (512, 512), (8, 8, 12))
    draw = ImageDraw.Draw(image)
    width, height = glyph
    for top, bottom in rows:
        x = 10
        while x + width < 400:
            draw.rectangle([x, top, x + width, bottom], fill=colour)
            x += width + 3
    image.save(path)
    return path


class TestCaptionMask(unittest.TestCase):
    def test_finds_three_bands(self):
        with TemporaryDirectory() as tmp:
            path = make_caption_image(Path(tmp) / "synthetic.png")
            with Image.open(path) as image:
                array = np.asarray(image)
            bands = caption.caption_bands(caption.caption_mask(array))
            self.assertEqual(len(bands), 3)
            self.assertEqual([band.top for band in bands], [452, 472, 491])
            self.assertEqual([band.bottom for band in bands], [461, 484, 504])
            self.assertTrue(all(band.pixel_count > 0 for band in bands))

    def test_no_caption_gives_no_bands(self):
        image = Image.new("RGB", (512, 512), (8, 8, 12))
        self.assertEqual(caption.caption_bands(caption.caption_mask(np.asarray(image))), [])

    def test_colour_tolerates_antialiasing(self):
        image = Image.new("RGB", (40, 40), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.rectangle([5, 5, 10, 10], fill=caption.CAPTION_COLOUR)
        draw.rectangle([11, 5, 16, 10], fill=(241, 136, 8))
        array = np.asarray(image)
        exact = caption.caption_mask(array, tolerance=0).sum()
        default = caption.caption_mask(array).sum()
        self.assertEqual(int(exact), 36)
        self.assertEqual(int(default), 72)

    def test_rejects_bad_arguments(self):
        array = np.zeros((8, 8, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            caption.caption_mask(array, tolerance=-1)
        with self.assertRaises(ValueError):
            caption.caption_mask(array, colour=(255, 140))
        with self.assertRaises(ValueError):
            caption.caption_mask(np.zeros((8, 8), dtype=np.uint8))


class TestCaptionParser(unittest.TestCase):
    bands = [
        caption.CaptionBand(452, 461, 300),
        caption.CaptionBand(472, 484, 300),
        caption.CaptionBand(491, 504, 300),
    ]
    header = "SMILE UVI 2026-12-01 00:00:16 UT"

    def parse(self, params, position, header=None):
        lines = [
            [caption.CaptionLine(header or self.header, 0.9, 11, 253, 450, 464)],
            [caption.CaptionLine(params, 0.8, 10, 303, 471, 484)],
            [caption.CaptionLine(position, 0.8, 10, 387, 491, 505)],
        ]
        return caption.parse_caption_lines(lines, "frame.png", self.bands)

    def test_reads_every_field(self):
        record = self.parse(
            "ITEN Exp=3s 512x512 Max Counts=6018",
            "SC Pos (J2000, X/Y/Z): 51565.4/-20294.9/110815.7 km",
        )
        self.assertTrue(record.parse_ok)
        self.assertEqual(record.utc, datetime(2026, 12, 1, 0, 0, 16, tzinfo=timezone.utc))
        self.assertEqual(record.exposure_seconds, 3.0)
        self.assertEqual((record.image_width, record.image_height), (512, 512))
        self.assertEqual(record.max_counts, 6018)
        self.assertEqual(
            record.position_j2000, (51565.4, -20294.9, 110815.7)
        )

    def test_mode_token_is_stored_raw(self):
        for token in ("ITEN", "FRAM", "AAAA", "QQQQ"):
            record = self.parse(
                f"{token} Exp=3s 512x512 Max Counts=6018",
                "SC Pos (J2000, X/Y/Z): 1.0/2.0/3.0 km",
            )
            self.assertEqual(record.mode_token, token)
            self.assertGreater(record.mode_confidence, 0.0)

    def test_missing_space_after_the_instrument_reads(self):
        # 2 of the 20 stored frames print "SMILE UVI2026-12-01 ..." without a
        # space, and the OCR keeps it that way.
        record = self.parse(
            "ITEN Exp=3s 512x512 Max Counts=6378",
            "SC Pos (J2000, X/Y/Z): 55434.2/-17022.2/107320.6 km",
            header="SMILE UVI2026-12-01 02:00:16 UT",
        )
        self.assertTrue(record.parse_ok, record.notes)
        self.assertEqual(
            record.utc, datetime(2026, 12, 1, 2, 0, 16, tzinfo=timezone.utc)
        )

    def test_digit_confusions_are_tolerated(self):
        record = self.parse(
            "ITEN Exp=3s 512x512 Max Counts=6Q18",
            "SC Pos (J2000, XfYfZ): 5O565.4f-2O294.9f11O815.7 km",
        )
        self.assertTrue(record.parse_ok)
        self.assertEqual(record.max_counts, 6018)
        self.assertEqual(record.position_j2000, (50565.4, -20294.9, 110815.7))

    def test_separators_and_spacing_variants(self):
        record = self.parse(
            "ITEN Exp: 3.0 s 512x512 Max Counts: 6018",
            "SC Pos (J2000, X/Y/Z): 51565.4 / -20294.9 / 110815.7 km",
        )
        self.assertTrue(record.parse_ok)
        self.assertEqual(record.max_counts, 6018)

    def test_lines_split_inside_one_band_are_joined(self):
        lines = [
            [caption.CaptionLine(self.header, 0.9, 11, 253, 450, 464)],
            [
                caption.CaptionLine("ITEN Exp=3s 512x512 Max", 0.87, 8, 205, 469, 485),
                caption.CaptionLine("x Counts=6018", 0.88, 197, 302, 470, 483),
            ],
            [
                caption.CaptionLine("SC Pos", 0.76, 9, 57, 490, 503),
                caption.CaptionLine(
                    "s (J2000, X/Y/Z): 51565.4/-20294.9/110815.7 km", 0.88, 52, 387, 488, 505
                ),
            ],
        ]
        record = caption.parse_caption_lines(lines, "frame.png", self.bands)
        self.assertTrue(record.parse_ok)
        self.assertEqual(record.max_counts, 6018)
        self.assertEqual(record.position_j2000, (51565.4, -20294.9, 110815.7))

    def test_negative_positions_are_read(self):
        record = self.parse(
            "ITEN Exp=0.5s 1024x1024 Max Counts=0",
            "SC Pos (J2000, X/Y/Z): -1.5/-2.5/-3.5 km",
        )
        self.assertTrue(record.parse_ok)
        self.assertEqual(record.position_j2000, (-1.5, -2.5, -3.5))
        self.assertEqual(record.max_counts, 0)

    def test_garbage_reports_what_is_missing(self):
        record = self.parse("HELLO WORLD", "NOT A CAPTION")
        self.assertFalse(record.parse_ok)
        self.assertIn("no SC Pos line", record.notes)
        self.assertIn("no Max Counts value", record.notes)

    def test_record_round_trips_through_a_dict(self):
        record = self.parse(
            "ITEN Exp=3s 512x512 Max Counts=6018",
            "SC Pos (J2000, X/Y/Z): 51565.4/-20294.9/110815.7 km",
        )
        restored = caption.CaptionRecord.from_dict(record.to_dict())
        self.assertEqual(restored.to_dict(), record.to_dict())
        self.assertEqual(restored.utc, record.utc)
        self.assertEqual(len(restored.bands), 3)
        self.assertEqual(restored.lines[0].text, self.header)


class TestRotationIsTranslationFree(unittest.TestCase):
    stamp = datetime(2026, 12, 1, 0, 0, 16, tzinfo=timezone.utc)

    def matrix(self):
        return np.array(caption.j2000_to_itrs_matrix(self.stamp)).reshape(3, 3)

    def test_zero_vector_stays_at_the_origin(self):
        moved = caption.rotate_j2000_to_itrs([0.0, 0.0, 0.0], self.stamp)
        np.testing.assert_allclose(moved, np.zeros(3), atol=0.0)

    def test_matrix_is_a_proper_rotation(self):
        matrix = self.matrix()
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(matrix)), 1.0, places=12)

    def test_rotation_preserves_the_norm(self):
        vector = [51565.4, -20294.9, 110815.7]
        moved = caption.rotate_j2000_to_itrs(vector, self.stamp)
        self.assertAlmostEqual(float(np.linalg.norm(moved)), float(np.linalg.norm(vector)), places=6)

    def test_naive_barycentric_semantics_would_shift_the_point(self):
        vector = [51565.4, -20294.9, 110815.7]
        moved = caption.rotate_j2000_to_itrs(vector, self.stamp)
        shift = float(np.linalg.norm(np.asarray(vector) - moved))
        self.assertLess(shift, 3.0e5)

    def test_naive_icrs_position_semantics_is_not_used(self):
        import astropy.units as u
        from astropy.coordinates import CartesianRepresentation, ICRS, ITRS
        from astropy.time import Time

        vector = [51565.4, -20294.9, 110815.7]
        instant = Time(self.stamp, scale="utc")
        naive = (
            ICRS(CartesianRepresentation(vector * u.km))
            .transform_to(ITRS(obstime=instant))
            .cartesian.xyz.to_value(u.km)
        )
        ours = caption.rotate_j2000_to_itrs(vector, self.stamp)
        self.assertGreater(float(np.linalg.norm(np.asarray(naive) - ours)), 1.0e8)


class TestSubSatellitePoint(unittest.TestCase):
    def test_axes_give_the_expected_point(self):
        point = caption.subsatellite_from_itrs([1.0, 0.0, 0.0])
        self.assertAlmostEqual(point.latitude_deg, 0.0, places=9)
        self.assertAlmostEqual(point.longitude_deg, 0.0, places=9)
        self.assertAlmostEqual(point.range_km, 1.0, places=9)
        north = caption.subsatellite_from_itrs([0.0, 0.0, 2.0])
        self.assertAlmostEqual(north.latitude_deg, 90.0, places=9)
        east = caption.subsatellite_from_itrs([0.0, 3.0, 0.0])
        self.assertAlmostEqual(east.longitude_deg, 90.0, places=9)

    def test_longitude_wraps(self):
        self.assertAlmostEqual(caption.wrap_longitude(359.0), -1.0, places=9)
        self.assertAlmostEqual(caption.wrap_longitude(-359.0), 1.0, places=9)
        self.assertAlmostEqual(caption.wrap_longitude(180.0), -180.0, places=9)


class TestAgreementStates(unittest.TestCase):
    utc = datetime(2026, 12, 1, 0, 0, 16, tzinfo=timezone.utc)
    bands = [caption.CaptionBand(452, 461, 300)]

    def record(self, position=(51565.4, -20294.9, 110815.7)):
        return caption.CaptionRecord(
            path="frame.png",
            bands=self.bands,
            lines=[],
            utc=self.utc,
            position_j2000=position,
            max_counts=6018,
            parse_ok=True,
        )

    def orbit_point(self, latitude_delta=0.0, longitude_delta=0.0, range_factor=1.0):
        point = caption.subsatellite_from_j2000([51565.4, -20294.9, 110815.7], self.utc)
        return caption.SubSatellitePoint(
            latitude_deg=point.latitude_deg + latitude_delta,
            longitude_deg=point.longitude_deg + longitude_delta,
            range_km=point.range_km * range_factor,
        )

    def test_agree_inside_both_thresholds(self):
        agreement = caption.compare_caption(self.record(), self.orbit_point(0.05, -0.09, 1.004))
        self.assertEqual(agreement.state, caption.STATE_AGREE)
        self.assertEqual(agreement.colour, "#4caf50")
        self.assertEqual(agreement.word, "AGREE")

    def test_default_thresholds_match_the_issue(self):
        self.assertEqual(caption.AGREE_LAT_LON_DEG, 0.10)
        self.assertEqual(caption.AGREE_RANGE_FRACTION, 0.005)

    def test_threshold_boundaries(self):
        # Binary thresholds keep the boundary exact; the defaults are not exact
        # binary fractions, so they are checked one step either side instead.
        inside = caption.compare_caption(
            self.record(), self.orbit_point(0.25, 0.25, 1.0625),
            lat_lon_threshold=0.25,
            range_fraction_threshold=0.0625,
        )
        outside = caption.compare_caption(
            self.record(), self.orbit_point(0.26, 0.0, 1.0),
            lat_lon_threshold=0.25,
        )
        self.assertEqual(inside.state, caption.STATE_AGREE)
        self.assertEqual(outside.state, caption.STATE_DISAGREE)
        near = caption.compare_caption(self.record(), self.orbit_point(0.09, -0.09, 1.004))
        beyond = caption.compare_caption(self.record(), self.orbit_point(0.11, 0.0, 1.0))
        range_beyond = caption.compare_caption(self.record(), self.orbit_point(0.0, 0.0, 1.006))
        self.assertEqual(near.state, caption.STATE_AGREE)
        self.assertEqual(beyond.state, caption.STATE_DISAGREE)
        self.assertEqual(range_beyond.state, caption.STATE_DISAGREE)

    def test_disagree_reports_the_differences(self):
        agreement = caption.compare_caption(self.record(), self.orbit_point(0.4, 0.2, 1.0))
        self.assertEqual(agreement.state, caption.STATE_DISAGREE)
        self.assertEqual(agreement.colour, "#e53935")
        self.assertAlmostEqual(agreement.latitude_delta_deg, -0.4, places=6)
        self.assertIn("lat", agreement.detail)

    def test_no_caption_states(self):
        empty = caption.CaptionRecord(path="p", bands=[], lines=[])
        self.assertEqual(caption.compare_caption(empty, self.orbit_point()).state, caption.STATE_NO_CAPTION)
        unparsed = caption.CaptionRecord(
            path="p", bands=self.bands, lines=[], notes=["no header line"]
        )
        self.assertEqual(caption.compare_caption(unparsed, self.orbit_point()).state, caption.STATE_NO_CAPTION)

    def test_unknown_states(self):
        self.assertEqual(caption.compare_caption(None, self.orbit_point()).state, caption.STATE_UNKNOWN)
        self.assertEqual(caption.compare_caption(self.record(), None).state, caption.STATE_UNKNOWN)
        self.assertEqual(caption.BULB_COLOURS[caption.STATE_UNKNOWN], "#90a4ae")

    def test_all_four_states_have_a_colour_and_a_word(self):
        for state in caption.AGREEMENT_STATES:
            self.assertTrue(caption.BULB_COLOURS[state].startswith("#"))
            self.assertTrue(caption.BULB_WORDS[state])


class StubEngine:
    """Minimal stand-in for the OCR engine: answers by image height."""

    def __init__(self, full_lines, scaled_lines=None):
        self.full_lines = full_lines
        self.scaled_lines = scaled_lines
        self.calls = []

    def __call__(self, array):
        height = array.shape[0]
        self.calls.append(height)
        if self.scaled_lines is not None and height != 512:
            return (self.scaled_lines, None)
        return (self.full_lines, None)


def boxes(text, y_min, y_max, x_min=10.0, x_max=300.0):
    return [[[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]], text, 0.9]


class TestReadCaption(unittest.TestCase):
    def test_reads_a_synthetic_frame_with_a_stub_engine(self):
        lines = [
            boxes("SMILE UVI 2026-12-01 00:00:16 UT", 452, 461),
            boxes("ITEN Exp=3s 512x512 Max Counts=6018", 472, 484),
            boxes("SC Pos (J2000, X/Y/Z): 51565.4/-20294.9/110815.7 km", 491, 504),
        ]
        with TemporaryDirectory() as tmp:
            path = make_caption_image(Path(tmp) / "frame.png")
            record = caption.read_caption(path, engine=StubEngine(lines))
        self.assertTrue(record.parse_ok, record.notes)
        self.assertEqual(len(record.bands), 3)
        self.assertEqual(record.max_counts, 6018)
        self.assertGreater(record.read_seconds, 0.0)

    def test_frame_without_a_band_never_calls_the_engine(self):
        engine = StubEngine([])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plain.png"
            Image.new("RGB", (64, 64), (5, 5, 5)).save(path)
            record = caption.read_caption(path, engine=engine)
        self.assertFalse(record.bands)
        self.assertEqual(record.notes, ["no caption band"])
        self.assertEqual(engine.calls, [])

    def test_scaled_engine_coordinates_map_back_to_the_frame(self):
        engine = StubEngine(
            [
                [
                    [[0, 0], [800, 0], [800, 72], [0, 72]],
                    "SMILE UVI 2026-12-01 00:00:16 UT",
                    0.9,
                ]
            ]
        )
        array = np.zeros((8, 100, 3), dtype=np.uint8)
        lines = caption.ocr_lines(array, y_offset=452, engine=engine, scale=8)
        self.assertEqual(len(lines), 1)
        self.assertAlmostEqual(lines[0].x_max, 100.0, places=6)
        self.assertAlmostEqual(lines[0].y_min, 452.0, places=6)
        self.assertAlmostEqual(lines[0].y_max, 461.0, places=6)

    def test_escalation_re_read_at_scale_eight(self):
        # The engine answers in the scaled-crop space: one crop row is eight
        # rows there, so the boxes sit at (frame row - band top) x 8 and the
        # module maps them back through the scale before grouping.
        good = [
            boxes("SMILE UVI 2026-12-01 00:00:16 UT", 0, 72),
            boxes("ITEN Exp=3s 512x512 Max Counts=6018", 160, 256),
            boxes("SC Pos (J2000, X/Y/Z): 51565.4/-20294.9/110815.7 km", 312, 416),
        ]
        bad = [boxes("SMILE UVI ???", 452, 461)]
        stub = StubEngine(bad, good)
        with TemporaryDirectory() as tmp:
            path = make_caption_image(Path(tmp) / "frame.png")
            record = caption.read_caption(path, engine=stub)
        self.assertTrue(record.parse_ok, record.notes)
        self.assertIn("parsed after x8 re-read", record.notes)
        self.assertEqual(len(stub.calls), 2)
        self.assertNotEqual(stub.calls[0], stub.calls[1])

    def test_escalation_failure_is_reported(self):
        bad = [boxes("not a caption", 452, 461)]
        with TemporaryDirectory() as tmp:
            path = make_caption_image(Path(tmp) / "frame.png")
            record = caption.read_caption(path, engine=StubEngine(bad, bad))
        self.assertFalse(record.parse_ok)
        self.assertIn("x8 re-read did not parse either", record.notes)


def _stored_frames():
    return sorted(FIXTURE_DIR.glob("SMILE_UVI_QL_*.png"))


def _orbit_cdf():
    if not FIXTURE_CDF.is_dir():
        return None
    for candidate in sorted(FIXTURE_CDF.iterdir()):
        if candidate.suffix.lower() == ".cdf":
            return candidate
    return None


class TestStoredFrames(unittest.TestCase):
    """Runs only where the untracked local UVI originals exist."""

    @unittest.skipUnless(FIXTURE_DIR.is_dir(), "stored UVI originals are not present")
    def test_every_stored_frame_parses(self):
        frames = _stored_frames()
        self.assertEqual(len(frames), 20, "expected the 20 quick-look frames")
        for path in frames:
            record = caption.read_caption(path)
            self.assertEqual(len(record.bands), 3, path.name)
            self.assertTrue(record.parse_ok, f"{path.name}: {record.notes}")
            self.assertEqual(record.image_width, 512, path.name)
            self.assertEqual(record.image_height, 512, path.name)
            self.assertGreater(record.max_counts, 0, path.name)
            self.assertEqual(record.utc.date().isoformat(), "2026-12-01", path.name)
            self.assertTrue(record.mode_token.isalpha(), path.name)


class TestStoredAgreement(unittest.TestCase):
    """Caption J2000 against the measured orbit CDF; needs both fixtures."""

    @unittest.skipUnless(
        FIXTURE_DIR.is_dir() and _orbit_cdf() is not None,
        "stored UVI originals or the orbit CDF are not present",
    )
    def test_caption_agrees_with_the_orbit_product(self):
        import math

        from cdflib import CDF, cdfepoch

        import smile_orbit

        cdf = CDF(str(_orbit_cdf()))
        names = {v.lower(): v for v in cdf.cdf_info().zVariables}
        epochs = cdfepoch.to_datetime(
            np.asarray(cdf.varget(names["epoch"])).reshape(-1)
        )
        position_gse = cdf.varget(names["position_gse"])
        position_j2000 = cdf.varget(names["position_j2000"])
        worst_degrees = 0.0
        for path in _stored_frames():
            record = caption.read_caption(path)
            self.assertTrue(record.parse_ok, f"{path.name}: {record.notes}")
            naive_utc = record.utc.replace(tzinfo=None)
            offsets = np.abs(
                (epochs - np.datetime64(naive_utc, "ns"))
                .astype("timedelta64[ns]")
                .astype(np.float64)
            ) / 1e9
            index = int(np.argmin(offsets))
            self.assertLess(float(offsets[index]), 2.0, path.name)
            for ours, stored in zip(record.position_j2000, position_j2000[index]):
                self.assertLess(abs(float(ours) - float(stored)), 1.0, path.name)
            rotation = np.array(
                smile_orbit.earth_fixed_from_gse(record.utc)
            ).reshape(3, 3)
            orbit_point = caption.subsatellite_from_itrs(
                rotation @ np.asarray(position_gse[index], dtype=float)
            )
            agreement = caption.compare_caption(record, orbit_point)
            self.assertEqual(
                agreement.state, caption.STATE_AGREE, f"{path.name}: {agreement.detail}"
            )
            delta = math.hypot(
                agreement.latitude_delta_deg, agreement.longitude_delta_deg
            )
            self.assertLess(delta, 0.05, path.name)
            worst_degrees = max(worst_degrees, delta)
        self.assertGreater(worst_degrees, 0.0)


class TestCaptionCache(unittest.TestCase):
    frame_lines = [
        boxes("SMILE UVI 2026-12-01 00:00:16 UT", 452, 461),
        boxes("ITEN Exp=3s 512x512 Max Counts=6018", 472, 484),
        boxes("SC Pos (J2000, X/Y/Z): 51565.4/-20294.9/110815.7 km", 491, 504),
    ]

    def day(self, tmp):
        root = Path(tmp)
        originals = root / "originals"
        originals.mkdir(parents=True, exist_ok=True)
        return root, originals

    def test_read_writes_and_reloads_the_cache(self):
        with TemporaryDirectory() as tmp:
            root, originals = self.day(tmp)
            path = make_caption_image(originals / "frame.png")
            engine = StubEngine(self.frame_lines)
            cache = caption.CaptionCache(root)
            first = cache.read(path, engine=engine)
            self.assertTrue(first["parse_ok"])
            self.assertTrue((root / "caption.json").is_file())
            self.assertEqual(len(engine.calls), 1)
            reuse = StubEngine(self.frame_lines)
            reloaded = caption.CaptionCache(root)
            second = reloaded.read(path, engine=reuse)
            self.assertEqual(second, first)
            self.assertEqual(reuse.calls, [])

    def test_changed_file_identity_invalidates_the_entry(self):
        with TemporaryDirectory() as tmp:
            root, originals = self.day(tmp)
            path = make_caption_image(originals / "frame.png")
            caption.CaptionCache(root).read(
                path, engine=StubEngine(self.frame_lines)
            )
            Image.new("RGB", (32, 32), (1, 1, 1)).save(path)
            cache = caption.CaptionCache(root)
            self.assertIsNone(cache.record_for(path))
            record = cache.read(path, engine=StubEngine([]))
            self.assertEqual(record["bands"], [])
            self.assertEqual(record["notes"], ["no caption band"])

    def test_corrupt_cache_file_starts_empty(self):
        with TemporaryDirectory() as tmp:
            root, originals = self.day(tmp)
            (root / "caption.json").write_text("not json", encoding="utf-8")
            cache = caption.CaptionCache(root)
            path = make_caption_image(originals / "frame.png")
            self.assertIsNone(cache.record_for(path))
            record = cache.read(path, engine=StubEngine(self.frame_lines))
            self.assertTrue(record["parse_ok"])
            reloaded = caption.CaptionCache(root)
            self.assertEqual(reloaded.record_for(path), record)

    def test_old_cache_version_starts_empty(self):
        with TemporaryDirectory() as tmp:
            root, originals = self.day(tmp)
            path = make_caption_image(originals / "frame.png")
            caption.CaptionCache(root).read(
                path, engine=StubEngine(self.frame_lines)
            )
            cache_file = root / "caption.json"
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            self.assertEqual(
                payload["version"], caption.CAPTION_CACHE_VERSION
            )
            payload["version"] = caption.CAPTION_CACHE_VERSION - 1
            cache_file.write_text(json.dumps(payload), encoding="utf-8")
            cache = caption.CaptionCache(root)
            self.assertIsNone(cache.record_for(path))
            record = cache.read(path, engine=StubEngine(self.frame_lines))
            self.assertTrue(record["parse_ok"])
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["version"], caption.CAPTION_CACHE_VERSION)

    def test_summary_exposes_only_the_small_fields(self):
        record = {
            "path": "frame.png",
            "utc": "2026-12-01T00:00:16+00:00",
            "mode_token": "ITEN",
            "exposure_seconds": 3.0,
            "image_width": 512,
            "image_height": 512,
            "max_counts": 6018,
            "position_j2000": [51565.4, -20294.9, 110815.7],
            "parse_ok": True,
            "lines": ["a lot"],
            "bands": ["a lot"],
        }
        summary = caption.caption_summary(record)
        self.assertEqual(
            set(summary),
            {
                "utc", "mode_token", "exposure_seconds", "image_width",
                "image_height", "max_counts", "position_j2000", "parse_ok",
            },
        )
        self.assertIsNone(caption.caption_summary(None))
        self.assertIsNone(caption.caption_summary({}))

    def test_slot_summaries_align_with_slots(self):
        selected = {0: {"filename": "a.png"}, 2: {"filename": "b.png"}}
        records = {"a.png": {"parse_ok": True, "max_counts": 5}}
        summaries = caption.slot_caption_summaries(selected, records, 3)
        self.assertEqual(len(summaries), 3)
        self.assertEqual(summaries[0]["max_counts"], 5)
        self.assertIsNone(summaries[1])
        self.assertIsNone(summaries[2])


class TestAgreementArtifact(unittest.TestCase):
    utc = datetime(2026, 12, 1, 0, 0, 16, tzinfo=timezone.utc)

    def record_dict(self):
        record = caption.CaptionRecord(
            path="frame.png",
            bands=[caption.CaptionBand(452, 461, 300)],
            lines=[],
            utc=self.utc,
            position_j2000=(51565.4, -20294.9, 110815.7),
            max_counts=6018,
            parse_ok=True,
        )
        return record.to_dict()

    def test_state_and_detail_survive_the_dict_round_trip(self):
        point = caption.subsatellite_from_j2000(
            [51565.4, -20294.9, 110815.7], self.utc
        )
        artifact = caption.agreement_record(self.record_dict(), point)
        self.assertEqual(artifact["state"], caption.STATE_AGREE)
        self.assertIn("lat", artifact["detail"])

    def test_missing_orbit_point_is_unknown(self):
        artifact = caption.agreement_record(self.record_dict(), None)
        self.assertEqual(artifact["state"], caption.STATE_UNKNOWN)


class TestHeaderSeparatorTolerance(unittest.TestCase):
    """The OCR misread header spaces as punctuation on real 2026-12-02
    quick-looks: a dot between date and time, a dash before UT."""

    bands = [
        caption.CaptionBand(452, 461, 300),
        caption.CaptionBand(472, 481, 300),
        caption.CaptionBand(491, 502, 300),
    ]
    params = "ITEN Exp=3s 512x512 Max Counts=3380"
    position = "SC Pos (J2000, X/Y/Z): 16615.3/-34447.2/104477.3 km"

    def parse_header(self, header):
        lines = [
            [caption.CaptionLine(header, 0.9, 11, 253, 450, 464)],
            [caption.CaptionLine(self.params, 0.9, 10, 303, 471, 484)],
            [caption.CaptionLine(self.position, 0.9, 10, 387, 491, 505)],
        ]
        return caption.parse_caption_lines(lines, "frame.png", self.bands)

    def test_dot_between_date_and_time_reads(self):
        record = self.parse_header("SMILE UVI 2026-12-02.14:00:16 UT")
        self.assertTrue(record.parse_ok)
        self.assertEqual(
            record.utc, datetime(2026, 12, 2, 14, 0, 16, tzinfo=timezone.utc)
        )

    def test_dash_before_ut_reads(self):
        record = self.parse_header("SMILE UVI 2026-12-02 22:00:16-UT")
        self.assertTrue(record.parse_ok)
        self.assertEqual(
            record.utc, datetime(2026, 12, 2, 22, 0, 16, tzinfo=timezone.utc)
        )

    def test_plain_header_still_reads(self):
        record = self.parse_header("SMILE UVI 2026-12-02 13:00:16 UT")
        self.assertTrue(record.parse_ok)
        self.assertEqual(
            record.utc, datetime(2026, 12, 2, 13, 0, 16, tzinfo=timezone.utc)
        )


if __name__ == "__main__":
    unittest.main()
