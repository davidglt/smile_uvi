# Created: 2027-01-01
# Updated: 2027-01-01
"""Tests for the MAG quick-look text reader (issue #34)."""

import importlib.util
import json
import os
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

import smile_caption as caption

FIXTURE_ENV = "SMILE_MAG_FIXTURE"
DEFAULT_FIXTURE = (
    Path(__file__).resolve().parent.parent
    / "data" / "20261201" / "originals" / "SMILE_MAG_QL_24H_20261201_V02.png"
)
FIXTURE = Path(os.environ.get(FIXTURE_ENV) or DEFAULT_FIXTURE)
WINDOW_TEXT = "SMILE MAG QUICKL00K: 2026-12-01 00:00:00-2026-12-02 00:00:00 UTC"
UTC = timezone.utc


def entry(text, x0, y0, x1, y1, score):
    box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return [box, text, score]


class StubEngine:
    def __init__(self, entries):
        self.entries = entries
        self.calls = 0

    def __call__(self, array):
        self.calls += 1
        return self.entries, None


def plot_entries():
    """Entries shaped like the measured 24 h fixture: 26 text lines."""
    entries = [entry(WINDOW_TEXT, 600, 40, 2400, 90, 0.94)]
    for index in range(9):
        label = "%02d:00" % ((index * 3) % 24)
        x = 500 + 387.5 * index
        entries.append(entry(label, x - 40, 1794, x + 40, 1830, 0.67 + 0.02 * index))
    for y in (730, 1133, 1531):
        entries.append(entry("(nT)", 80, y, 160, y + 30, 0.74))
    values = ["-40", "-20", "0", "20", "-40", "-20", "0", "20", "0", "20", "40"]
    for index, value in enumerate(values):
        y = 300 + index * 110
        entries.append(entry(value, 380, y, 450, y + 30, 0.69 + 0.01 * index))
    entries.append(entry("Time", 2000, 1880, 2100, 1920, 0.78))
    entries.append(entry("measurement range switch", 2800, 1500, 3400, 1540, 0.90))
    return entries


def parse(entries, width=4000):
    lines = [
        caption.CaptionLine(
            text=item[1],
            confidence=item[2],
            x_min=min(point[0] for point in item[0]),
            x_max=max(point[0] for point in item[0]),
            y_min=min(point[1] for point in item[0]),
            y_max=max(point[1] for point in item[0]),
        )
        for item in entries
    ]
    return caption.parse_mag_lines(lines, width)


class TestParseMagLines(unittest.TestCase):
    def test_printed_window_is_read_with_its_confidence(self):
        reading = parse(plot_entries())
        self.assertTrue(reading.window_found)
        self.assertEqual(reading.window_begin, datetime(2026, 12, 1, tzinfo=UTC))
        self.assertEqual(reading.window_end, datetime(2026, 12, 2, tzinfo=UTC))
        self.assertAlmostEqual(reading.window_confidence, 0.94)

    def test_labels_are_sorted_and_counted(self):
        reading = parse(plot_entries())
        self.assertEqual(len(reading.hour_labels), 9)
        self.assertEqual(len(reading.unit_labels), 3)
        self.assertEqual(len(reading.y_labels), 11)
        positions = [line.x_min for line in reading.hour_labels]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(
            [line.text for line in reading.hour_labels][:3], ["00:00", "03:00", "06:00"]
        )
        rows = [line.y_min for line in reading.unit_labels]
        self.assertEqual(rows, sorted(rows))

    def test_window_tolerates_digit_confusions(self):
        entries = [entry(
            "SMILE MAG QUICKL00K: 2026-12-O1 0O:00:00-2026-12-O2 00:00:00 UTC",
            600, 40, 2400, 90, 0.90,
        )]
        reading = parse(entries)
        self.assertEqual(reading.window_begin, datetime(2026, 12, 1, tzinfo=UTC))
        self.assertEqual(reading.window_end, datetime(2026, 12, 2, tzinfo=UTC))

    def test_low_confidence_lines_are_ignored(self):
        entries = [entry(WINDOW_TEXT, 600, 40, 2400, 90, 0.20)]
        entries.append(entry("12:00", 1500, 1794, 1580, 1830, 0.10))
        reading = parse(entries)
        self.assertFalse(reading.window_found)
        self.assertEqual(reading.hour_labels, ())

    def test_missing_or_reversed_window_does_not_raise(self):
        self.assertFalse(parse([]).window_found)
        reversed_text = "2026-12-02 00:00:00-2026-12-01 00:00:00 UTC"
        self.assertFalse(parse([entry(reversed_text, 0, 0, 900, 40, 0.9)]).window_found)
        impossible = "2026-13-01 00:00:00-2026-13-02 00:00:00 UTC"
        self.assertFalse(parse([entry(impossible, 0, 0, 900, 40, 0.9)]).window_found)

    def test_numbers_inside_the_plot_are_not_y_labels(self):
        entries = [
            entry("20", 380, 300, 450, 330, 0.8),
            entry("20", 2000, 300, 2070, 330, 0.8),
        ]
        reading = parse(entries)
        self.assertEqual(len(reading.y_labels), 1)
        self.assertLessEqual(reading.y_labels[0].x_max, 4000 * caption.MAG_YLABEL_MAX_WIDTH_FRACTION)

    def test_reading_is_json_serialisable(self):
        payload = parse(plot_entries()).to_dict()
        self.assertEqual(json.loads(json.dumps(payload)), payload)
        self.assertEqual(payload["window"]["begin"], "2026-12-01T00:00:00+00:00")


class TestReadMag(unittest.TestCase):
    def test_read_mag_runs_the_engine_once_on_the_image(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "plot.png"
            Image.new("RGB", (4000, 100), (255, 255, 255)).save(path)
            engine = StubEngine(plot_entries())
            reading = caption.read_mag(path, engine=engine)
        self.assertEqual(engine.calls, 1)
        self.assertTrue(reading.window_found)
        self.assertEqual(len(reading.hour_labels), 9)
        self.assertEqual(len(reading.y_labels), 11)


def _ocr_available():
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


@unittest.skipUnless(
    FIXTURE.is_file() and _ocr_available(),
    "the stored MAG plot (or SMILE_MAG_FIXTURE) or the OCR package is not present",
)
class TestStoredMagFixture(unittest.TestCase):
    def test_fixture_reading_matches_the_measured_text(self):
        reading = caption.read_mag(FIXTURE)
        self.assertEqual(reading.window_begin, datetime(2026, 12, 1, tzinfo=UTC))
        self.assertEqual(reading.window_end, datetime(2026, 12, 2, tzinfo=UTC))
        self.assertEqual(len(reading.hour_labels), 9)
        self.assertEqual(len(reading.unit_labels), 3)
        self.assertEqual(len(reading.y_labels), 11)


class TestMagWindowCheck(unittest.TestCase):
    ASSUMED_BEGIN = datetime(2026, 12, 1, tzinfo=UTC)
    ASSUMED_END = datetime(2026, 12, 2, tzinfo=UTC)
    NAME_24H = "SMILE_MAG_QL_24H_20261201_V02.png"
    NAME_02H = "SMILE_MAG_QL_02H_20261201T0200-20261201T0400_V02.png"

    def printed(self, begin, end, confidence=0.94):
        return caption.MagReading(
            window_begin=begin,
            window_end=end,
            window_confidence=confidence,
            hour_labels=(),
            unit_labels=(),
            y_labels=(),
        )

    def compare(self, reading=None, filename="", **options):
        return caption.compare_mag_window(
            self.ASSUMED_BEGIN, self.ASSUMED_END, reading, filename, **options
        )

    def test_matching_printed_window_is_confirmed(self):
        result = self.compare(parse(plot_entries()), self.NAME_24H)
        self.assertEqual(result.state, caption.WINDOW_MATCH)
        self.assertEqual(result.printed_begin, self.ASSUMED_BEGIN)
        self.assertEqual(result.printed_end, self.ASSUMED_END)
        self.assertEqual(result.printed_confidence, 0.94)
        self.assertEqual(caption.mag_window_note(result), "window verified")

    def test_mismatching_printed_window_is_reported(self):
        shifted = self.printed(
            datetime(2026, 12, 2, tzinfo=UTC), datetime(2026, 12, 3, tzinfo=UTC)
        )
        result = self.compare(shifted, self.NAME_24H)
        self.assertEqual(result.state, caption.WINDOW_MISMATCH)
        self.assertIn("printed window 2026-12-02 00:00:00 to 2026-12-03", result.detail)
        self.assertIn("assumed 2026-12-01 00:00:00 to 2026-12-02", result.detail)
        self.assertTrue(caption.mag_window_note(result).startswith("window mismatch"))

    def test_one_end_off_is_a_mismatch(self):
        reading = self.printed(self.ASSUMED_BEGIN, datetime(2026, 12, 1, 23, tzinfo=UTC))
        self.assertEqual(self.compare(reading).state, caption.WINDOW_MISMATCH)

    def test_tolerance_is_configurable(self):
        late = datetime(2026, 12, 2, 0, 0, 30, tzinfo=UTC)
        reading = self.printed(self.ASSUMED_BEGIN, late)
        self.assertEqual(self.compare(reading).state, caption.WINDOW_MATCH)
        strict = self.compare(reading, tolerance_seconds=10)
        self.assertEqual(strict.state, caption.WINDOW_MISMATCH)

    def test_file_name_window_is_compared_without_ocr(self):
        begin = datetime(2026, 12, 1, 2, tzinfo=UTC)
        end = datetime(2026, 12, 1, 4, tzinfo=UTC)
        same = caption.compare_mag_window(begin, end, None, self.NAME_02H)
        self.assertEqual(same.state, caption.WINDOW_MATCH)
        self.assertIn("file name", same.detail)
        later = caption.compare_mag_window(
            end, datetime(2026, 12, 1, 6, tzinfo=UTC), None, self.NAME_02H
        )
        self.assertEqual(later.state, caption.WINDOW_MISMATCH)
        self.assertIn("file name window 2026-12-01 02:00:00 to 2026-12-01 04:00:00", later.detail)

    def test_file_name_window_parsing(self):
        window = caption.filename_window(self.NAME_02H)
        self.assertEqual(
            window,
            (datetime(2026, 12, 1, 2, tzinfo=UTC), datetime(2026, 12, 1, 4, tzinfo=UTC)),
        )
        over_midnight = "SMILE_MAG_QL_02H_20261201T2200-20261202T0000_V02.png"
        self.assertEqual(
            caption.filename_window(over_midnight),
            (datetime(2026, 12, 1, 22, tzinfo=UTC), datetime(2026, 12, 2, tzinfo=UTC)),
        )
        for name in (self.NAME_24H, "", None, "SMILE_MAG_QL_02H_20261201T2500-20261201T2600_V02.png"):
            with self.subTest(name=name):
                self.assertIsNone(caption.filename_window(name))

    def test_nothing_readable_is_unknown_and_silent(self):
        result = self.compare(None, self.NAME_24H, read_error="OCR package is absent")
        self.assertEqual(result.state, caption.WINDOW_UNKNOWN)
        self.assertIn("OCR package is absent", result.detail)
        self.assertIsNone(caption.mag_window_note(result))
        unreadable = self.printed(None, None, None)
        self.assertEqual(self.compare(unreadable).state, caption.WINDOW_UNKNOWN)

    def test_any_differing_source_wins_over_a_matching_one(self):
        wrong = self.printed(
            datetime(2026, 12, 1, 2, tzinfo=UTC), datetime(2026, 12, 1, 4, tzinfo=UTC)
        )
        result = self.compare(wrong, self.NAME_02H)
        self.assertEqual(result.state, caption.WINDOW_MISMATCH)
        self.assertIn("printed window", result.detail)
        self.assertIn("file name window", result.detail)

    def test_naive_datetimes_count_as_utc(self):
        naive = caption.compare_mag_window(
            datetime(2026, 12, 1), datetime(2026, 12, 2), parse(plot_entries())
        )
        self.assertEqual(naive.state, caption.WINDOW_MATCH)
        self.assertEqual(naive.assumed_begin, self.ASSUMED_BEGIN)

    def test_record_is_json_serialisable_and_keeps_the_assumed_window(self):
        result = self.compare(parse(plot_entries()), self.NAME_24H)
        record = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(record["state"], caption.WINDOW_MATCH)
        self.assertEqual(record["assumed"]["begin"], self.ASSUMED_BEGIN.isoformat())
        self.assertEqual(record["printed"]["confidence"], 0.94)
        self.assertIsNone(record["filename"])
        self.assertIn(record["state"], caption.MAG_WINDOW_STATES)


class TestHourAxisCheck(unittest.TestCase):
    GRIDLINES = [500, 888, 1275, 1663, 2050, 2438, 2825, 3213, 3600]

    def labels(self):
        return list(parse(plot_entries()).hour_labels)

    def check(self, labels=None, gridlines=None, **options):
        return caption.check_hour_axis(
            self.labels() if labels is None else labels,
            self.GRIDLINES if gridlines is None else gridlines,
            3.0,
            **options
        )

    def test_fixture_shaped_labels_agree_with_the_gridlines(self):
        result = self.check()
        self.assertEqual(result.state, caption.STATE_AGREE)
        self.assertEqual((result.label_count, result.tick_count), (9, 9))
        self.assertTrue(result.count_ok and result.spacing_ok and result.hours_ok)
        self.assertAlmostEqual(result.label_spacing_px, 387.5, delta=0.01)
        self.assertAlmostEqual(result.tick_spacing_px, 387.5, delta=0.01)
        self.assertEqual(result.inferred_hours_per_tick, 3.0)
        self.assertLessEqual(result.max_spacing_difference_px, 1.0)

    def test_a_missing_label_is_a_count_mismatch(self):
        result = self.check(labels=self.labels()[:-1])
        self.assertEqual(result.state, caption.STATE_DISAGREE)
        self.assertFalse(result.count_ok)
        self.assertIsNone(result.spacing_ok)
        self.assertIn("8 hour labels but 9 gridlines", result.detail)

    def test_a_displaced_label_breaks_the_spacing(self):
        labels = self.labels()
        labels[4] = replace(labels[4], x_min=labels[4].x_min + 40, x_max=labels[4].x_max + 40)
        result = self.check(labels=labels)
        self.assertEqual(result.state, caption.STATE_DISAGREE)
        self.assertFalse(result.spacing_ok)
        self.assertGreater(result.max_spacing_difference_px, 10.0)
        self.assertIn("label spacing differs", result.detail)

    def test_pixel_tolerance_is_configurable(self):
        labels = self.labels()
        labels[4] = replace(labels[4], x_min=labels[4].x_min + 40, x_max=labels[4].x_max + 40)
        self.assertEqual(self.check(labels=labels, tolerance_px=50.0).state, caption.STATE_AGREE)
        self.assertEqual(self.check(tolerance_px=0.1).state, caption.STATE_DISAGREE)

    def test_wrong_hour_step_is_reported(self):
        labels = [
            replace(item, text="%02d:00" % (2 * index))
            for index, item in enumerate(self.labels())
        ]
        result = self.check(labels=labels)
        self.assertEqual(result.state, caption.STATE_DISAGREE)
        self.assertEqual(result.inferred_hours_per_tick, 2.0)
        self.assertFalse(result.hours_ok)
        self.assertIn("2 h per tick, expected 3 h", result.detail)

    def test_uneven_hour_labels_are_reported(self):
        labels = self.labels()
        labels[3] = replace(labels[3], text="10:00")
        result = self.check(labels=labels)
        self.assertEqual(result.state, caption.STATE_DISAGREE)
        self.assertIsNone(result.inferred_hours_per_tick)
        self.assertIn("do not step evenly", result.detail)

    def test_unreadable_hour_text_is_uneven(self):
        labels = self.labels()
        labels[2] = replace(labels[2], text="99:99")
        self.assertIsNone(caption.infer_hours_per_tick(labels))

    def test_the_step_past_midnight_wraps(self):
        self.assertEqual(caption.infer_hours_per_tick(self.labels()[-2:]), 3.0)

    def test_nothing_to_compare_is_unknown(self):
        self.assertEqual(self.check(labels=[]).state, caption.STATE_UNKNOWN)
        self.assertEqual(self.check(gridlines=[]).state, caption.STATE_UNKNOWN)

    def test_record_is_json_serialisable(self):
        record = json.loads(json.dumps(self.check().to_dict()))
        self.assertEqual(record["state"], caption.STATE_AGREE)
        self.assertEqual(record["label_count"], 9)
        self.assertEqual(record["inferred_hours_per_tick"], 3.0)


@unittest.skipUnless(
    FIXTURE.is_file() and importlib.util.find_spec("rapidocr_onnxruntime") is not None,
    "MAG fixture or the OCR package is not present",
)
class TestStoredMagAxisCheck(unittest.TestCase):
    def test_fixture_labels_agree_with_the_gridlines(self):
        from smile_uvi import gridline_columns

        with Image.open(FIXTURE) as image:
            columns = gridline_columns(np.asarray(image.convert("RGB")))
        self.assertEqual(columns, [500, 888, 1275, 1663, 2050, 2438, 2825, 3213, 3600])
        reading = caption.read_mag(FIXTURE)
        result = caption.check_hour_axis(reading.hour_labels, columns, 3.0)
        self.assertEqual(result.state, caption.STATE_AGREE, result.detail)
        self.assertEqual((result.label_count, result.tick_count), (9, 9))
        self.assertAlmostEqual(result.tick_spacing_px, 387.5, delta=0.01)
        self.assertAlmostEqual(result.label_spacing_px, 387.5, delta=3.0)


BANDS = [(239, 575), (641, 977), (1042, 1378), (1444, 1780)]
MEASURED_Y_CENTRES = [289, 439.5, 514.5, 817, 914, 1051.5, 1187, 1256, 1323, 1543.5, 1654]
MEASURED_Y_TEXT = [
    "1000", "-1000", "-2000", "-2000", "-4000", "1000",
    "-1000", "-2000", "-3000", "4000", "2000",
]
MEASURED_UNIT_CENTRES = [777, 1179, 1578.5]


def measured_reading(units=MEASURED_UNIT_CENTRES, extra=()):
    entries = [
        entry(text, 380, centre - 14, 480, centre + 14, 0.75)
        for centre, text in zip(MEASURED_Y_CENTRES, MEASURED_Y_TEXT)
    ]
    entries += [entry("(nT)", 320, c - 45, 370, c + 45, 0.75) for c in units]
    entries += list(extra)
    return parse(entries)


def spine_image(rows, size=(1000, 1000)):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    for row in rows:
        draw.line([(100, row), (900, row)], fill=(0, 0, 0))
    return np.asarray(image)


class TestPanelBands(unittest.TestCase):
    def test_two_spines_per_panel_give_the_bands(self):
        array = spine_image([100, 300, 400, 600])
        self.assertEqual(caption.panel_bands(array), [(100, 300), (400, 600)])

    def test_thick_spines_are_one_spine(self):
        array = spine_image([100, 101, 300, 301, 302])
        self.assertEqual(caption.panel_bands(array), [(100, 302)])

    def test_an_odd_number_of_spines_gives_no_bands(self):
        self.assertEqual(caption.panel_bands(spine_image([100, 300, 400])), [])

    def test_a_panel_that_is_too_short_gives_no_bands(self):
        self.assertEqual(caption.panel_bands(spine_image([100, 150])), [])

    def test_no_spines_give_no_bands(self):
        self.assertEqual(caption.panel_bands(spine_image([])), [])


class TestGroupYLabels(unittest.TestCase):
    def counts(self, record):
        return (
            [len(panel.y_labels) for panel in record.panels],
            [len(panel.unit_labels) for panel in record.panels],
        )

    def test_measured_positions_group_by_spine_band(self):
        record = caption.group_y_labels(measured_reading(), BANDS)
        self.assertEqual(self.counts(record), ([3, 2, 4, 2], [0, 1, 1, 1]))
        self.assertEqual(record.unassigned_y_labels, ())
        self.assertEqual(record.unassigned_unit_labels, ())

    def test_three_units_for_four_panels_is_recorded_not_guessed(self):
        record = caption.group_y_labels(measured_reading(), BANDS)
        self.assertTrue(record.ambiguous)
        self.assertEqual(len(record.panels), 4)
        self.assertIn("3 unit labels for 4 panels (no unit label in panel 1)", record.notes)

    def test_one_unit_per_panel_is_not_ambiguous(self):
        record = caption.group_y_labels(measured_reading(units=[400, 777, 1179, 1578.5]), BANDS)
        self.assertFalse(record.ambiguous)
        self.assertEqual(record.notes, ())

    def test_two_units_in_one_panel_are_noted(self):
        record = caption.group_y_labels(measured_reading(units=[400, 450, 777, 1179, 1578.5]), BANDS)
        self.assertTrue(any("panel 1 has 2 unit labels" in note for note in record.notes))

    def test_no_bands_leaves_every_label_unassigned(self):
        record = caption.group_y_labels(measured_reading(), [])
        self.assertEqual(record.panels, ())
        self.assertEqual(len(record.unassigned_y_labels), 11)
        self.assertEqual(len(record.unassigned_unit_labels), 3)
        self.assertIn("panel bands could not be resolved from the spines", record.notes)

    def test_a_label_on_the_spine_edge_belongs_to_the_panel(self):
        edge = [entry("3000", 380, 216, 480, 244, 0.75)]
        record = caption.group_y_labels(measured_reading(extra=edge), BANDS)
        self.assertEqual(len(record.panels[0].y_labels), 4)
        self.assertEqual(record.panels[0].y_labels[0].text, "3000")

    def test_a_label_between_panels_is_unassigned(self):
        gap = [entry("500", 380, 596, 480, 624, 0.75)]
        record = caption.group_y_labels(measured_reading(extra=gap), BANDS)
        self.assertEqual([item.text for item in record.unassigned_y_labels], ["500"])
        self.assertTrue(any("outside every panel" in note for note in record.notes))

    def test_margin_is_configurable(self):
        edge = [entry("3000", 380, 216, 480, 244, 0.75)]
        record = caption.group_y_labels(measured_reading(extra=edge), BANDS, margin_px=1)
        self.assertEqual(len(record.panels[0].y_labels), 3)
        self.assertEqual(len(record.unassigned_y_labels), 1)

    def test_record_keeps_text_and_confidence_and_serialises(self):
        record = caption.group_y_labels(measured_reading(), BANDS)
        data = json.loads(json.dumps(record.to_dict()))
        self.assertEqual(len(data["panels"]), 4)
        first = data["panels"][0]["y_labels"][0]
        self.assertEqual(first["text"], "1000")
        self.assertAlmostEqual(first["confidence"], 0.75, places=2)
        self.assertTrue(data["ambiguous"])

    def test_status_text_names_the_counts_and_the_ambiguity(self):
        text = caption.mag_y_labels_note(caption.group_y_labels(measured_reading(), BANDS))
        self.assertTrue(text.startswith("y axis: 11 labels in 4 panels, 3 unit labels"))
        self.assertIn("no unit label in panel 1", text)


@unittest.skipUnless(
    FIXTURE.is_file() and importlib.util.find_spec("rapidocr_onnxruntime") is not None,
    "MAG fixture or the OCR package is not present",
)
class TestStoredMagYLabels(unittest.TestCase):
    def test_fixture_groups_into_four_panels(self):
        with Image.open(FIXTURE) as image:
            bands = caption.panel_bands(np.asarray(image.convert("RGB")))
        self.assertEqual(bands, BANDS)
        record = caption.group_y_labels(caption.read_mag(FIXTURE), bands)
        self.assertEqual(
            [len(panel.y_labels) for panel in record.panels], [3, 2, 4, 2]
        )
        self.assertEqual(
            [len(panel.unit_labels) for panel in record.panels], [0, 1, 1, 1]
        )
        self.assertTrue(record.ambiguous)


class TestDocumentedDefaults(unittest.TestCase):
    """The defaults written in the comments of smile_caption.py."""

    def test_defaults(self):
        self.assertEqual(caption.MAG_LINE_CONFIDENCE, 0.40)
        self.assertEqual(caption.MAG_LINE_CONFIDENCE, caption.CAPTION_LINE_CONFIDENCE)
        self.assertEqual(caption.MAG_WINDOW_TOLERANCE_SECONDS, 60.0)
        self.assertEqual(caption.MAG_TICK_TOLERANCE_PX, 10.0)
        self.assertEqual(caption.MAG_PANEL_MIN_HEIGHT_PX, 100)
        self.assertEqual(caption.MAG_PANEL_LABEL_MARGIN_PX, 20)
        self.assertEqual(caption.MAG_SPINE_ROW_GAP, 3)
        self.assertEqual(caption.MAG_SPINE_DARK_LEVEL, 130)
        self.assertEqual(caption.MAG_SPINE_ROW_FRACTION, 0.7)


if __name__ == "__main__":
    unittest.main()
