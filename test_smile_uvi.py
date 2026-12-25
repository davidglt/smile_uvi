# SPDX-License-Identifier: GPL-3.0-or-later
# Updated: 2026-12-25
"""Offline checks for the sampler's plot calibration, timeline and downloads."""

import ast
import csv
import io
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from email.message import Message
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests
import numpy as np
from PIL import Image, ImageDraw
from urllib3 import HTTPResponse
from urllib3.connectionpool import HTTPSConnectionPool

import smile_uvi
from smile_uvi import (
    DEFAULT_AXIS_CACHE_MAXSIZE, FRAME_GAP, NSSDC_LIST_URL, ControlPanel,
    SmileUviData,
    axis_calibration, apply_axis_cache_env, axis_cache_maxsize_from_env,
    check_nssdc_status, configure_axis_cache, gridline_columns,
    mag_axis_calibration_cached, make_session, plan_layout,
)


class TestPlot(unittest.TestCase):
    def test_grid_uses_first_panel_and_groups_wide_lines(self):
        plot = Image.new("RGB", (121, 80), "white")
        draw = ImageDraw.Draw(plot)
        for y in (5, 45):
            draw.line((0, y, 120, y), fill="black")
        for x in (20, 40, 60, 80, 100):
            draw.rectangle((x - 1, 6, x + 1, 44), fill=(210, 210, 210))
        # A second panel has different labels; they must not move the cursor.
        draw.line((70, 48, 70, 79), fill=(210, 210, 210))
        self.assertEqual(gridline_columns(np.asarray(plot)), [20, 40, 60, 80, 100])
        self.assertEqual(axis_calibration(plot), {
            "left": 20, "right": 100, "ticks": 5,
            "step_hours": 3.0, "method": "gridlines",
        })

    def test_axis_falls_back_to_spines_then_image_edges(self):
        plot = Image.new("RGB", (80, 60), "white")
        self.assertEqual(gridline_columns(np.asarray(plot)), [])
        expected = {"left": 0, "right": 79, "ticks": 0, "step_hours": None,
                    "method": "edges"}
        self.assertEqual(axis_calibration(plot), expected)
        draw = ImageDraw.Draw(plot)
        for x in (7, 69):
            draw.line((x, 2, x, 57), fill="black")
        self.assertEqual(axis_calibration(plot), dict(expected, left=7, right=69,
                                                     method="spines"))

    def test_reference_layout_preserves_aspect_ratios_and_gap(self):
        self.assertEqual(plan_layout([(512, 512)], (4000, 2000)), {
            "width": 1596, "uvi_height": 1596, "mag_height": 798, "height": 2399,
        })

    def test_configure_axis_cache_rejects_negative_limits(self):
        configure_axis_cache(4)
        self.addCleanup(configure_axis_cache, DEFAULT_AXIS_CACHE_MAXSIZE)
        with self.assertRaises(ValueError):
            configure_axis_cache(-1)
        self.assertEqual(smile_uvi.AXIS_CACHE_MAXSIZE, 4)

    def test_axis_cache_maxsize_reads_environment(self):
        key = "SMILE_UVI_AXIS_CACHE_SIZE"
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(axis_cache_maxsize_from_env(), DEFAULT_AXIS_CACHE_MAXSIZE)
        for raw, expected in (("", 50), ("   ", 50), ("0", 0), ("7", 7)):
            with self.subTest(raw=raw):
                with patch.dict("os.environ", {key: raw}):
                    self.assertEqual(axis_cache_maxsize_from_env(), expected)
        for raw in ("many", "-3"):
            with self.subTest(raw=raw):
                with patch.dict("os.environ", {key: raw}):
                    with self.assertRaises(ValueError):
                        axis_cache_maxsize_from_env()

    def test_apply_axis_cache_env_falls_back_on_invalid_value(self):
        configure_axis_cache(4)
        self.addCleanup(configure_axis_cache, DEFAULT_AXIS_CACHE_MAXSIZE)
        with patch.dict("os.environ", {"SMILE_UVI_AXIS_CACHE_SIZE": "-3"}):
            with patch("sys.stderr", new_callable=io.StringIO) as stderr:
                self.assertEqual(apply_axis_cache_env(), DEFAULT_AXIS_CACHE_MAXSIZE)
            self.assertIn("SMILE_UVI_AXIS_CACHE_SIZE", stderr.getvalue())
        with patch.dict("os.environ", {"SMILE_UVI_AXIS_CACHE_SIZE": "3"}):
            self.assertEqual(apply_axis_cache_env(), 3)

    def test_axis_cache_evicts_lru_and_cache_hits_skip_scanning(self):
        configure_axis_cache(2)
        self.addCleanup(configure_axis_cache, DEFAULT_AXIS_CACHE_MAXSIZE)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name in ("old.png", "middle.png", "new.png"):
                path = Path(tmp) / name
                Image.new("RGB", (20, 10), "white").save(path)
                paths.append(path)

            with patch("smile_uvi.axis_calibration",
                       side_effect=lambda _image: {"left": 1}) as scan:
                mag_axis_calibration_cached(paths[0])
                mag_axis_calibration_cached(paths[1])
                mag_axis_calibration_cached(paths[0])
                mag_axis_calibration_cached(paths[2])

                self.assertEqual(scan.call_count, 3)
                mag_axis_calibration_cached(paths[0])
                mag_axis_calibration_cached(paths[2])
                self.assertEqual(scan.call_count, 3)
                mag_axis_calibration_cached(paths[1])
                self.assertEqual(scan.call_count, 4)


class TestTimeline(unittest.TestCase):
    def test_overlapping_windows_end_before_the_next_slot(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)

        def window(first, last):
            return {"begin_time": (start + timedelta(hours=first)).isoformat(),
                    "end_time": (start + timedelta(hours=last)).isoformat()}

        early, later = window(0, 6), window(3, 12)
        data = SmileUviData(Path("."))
        self.assertEqual(data.select_mag_products([later, early], start, 4),
                         {0: [early, later], 1: [later]})

    def test_cursor_uses_slot_midpoint_and_clamps_to_product_window(self):
        begin = datetime(2026, 1, 1, tzinfo=timezone.utc)
        hour = timedelta(hours=1)
        product = {"begin_time": begin.isoformat(),
                   "end_time": (begin + 8 * hour).isoformat()}
        for first, last, fraction in [(-2, 0, 0), (1, 3, 0.25), (8, 10, 1)]:
            with self.subTest(first=first):
                self.assertEqual(SmileUviData.mag_cursor_fraction(
                    product, begin + first * hour, begin + last * hour
                ), fraction)
        self.assertIsNone(SmileUviData.mag_cursor_fraction(None, begin, begin + hour))

    def test_manifest_is_written_atomically_with_documented_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = SmileUviData(Path(tmp))
            day = datetime(2026, 1, 1).date()
            selected = {
                0: {
                    "filename": "uvi.png",
                    "begin_time": "2026-01-01T00:15:00+00:00",
                    "end_time": "2026-01-01T00:30:00+00:00",
                    "item_version": "V01",
                },
            }
            path = data.write_manifest(
                day,
                2,
                selected,
                ["2026-01-01T00:15:00+00:00", "2026-01-01T12:30:00+00:00"],
                [False, True],
                "ESA",
            )

            self.assertEqual(path, data.manifest_path(day, 2))
            self.assertFalse(path.with_name(path.name + ".part").exists())
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)

            self.assertEqual(reader.fieldnames, [
                "slot", "slot_start_utc", "slot_end_utc",
                "observation_time_utc", "observation_time_estimated",
                "frame_filename", "uvi_filename", "uvi_begin_time",
                "uvi_end_time", "uvi_item_version", "source_agency",
            ])
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["uvi_filename"], "uvi.png")
            self.assertEqual(rows[1]["observation_time_estimated"], "True")
            self.assertEqual(rows[1]["uvi_filename"], "")

    def test_manifest_survives_an_interruption_without_orphan_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = SmileUviData(Path(tmp))
            day = datetime(2026, 1, 1).date()
            path = data.manifest_path(day, 2)
            with patch.object(Path, "replace",
                              side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    data.write_manifest(day, 2, {}, [], [], "ESA")
            self.assertFalse(path.exists())
            self.assertFalse(path.with_name(path.name + ".part").exists())

    def test_worker_download_writes_the_manifest_without_attitude_data(self):
        """The manifest call must not sit inside the attitude-track branch."""
        with open("smile_uvi.py", "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename="smile_uvi.py")
        worker = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_worker_download"
        )
        calls = [
            node for node in ast.walk(worker)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "write_manifest"
        ]
        self.assertEqual(len(calls), 1)
        call_line = calls[0].lineno
        guards = [
            ast.unparse(node.test)
            for node in ast.walk(worker)
            if isinstance(node, ast.If)
            and node.lineno <= call_line <= node.end_lineno
        ]
        self.assertEqual(guards, [], "write_manifest must run unconditionally")


class TestDownload(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = SmileUviData(self.root)
        self.product = {"filename": "daily.png", "filepath": "/data",
                        "download_url": "https://example.invalid/daily.png"}
        self.session = make_session()
        self.addCleanup(self.session.close)
        self.session.trust_env = False
        out = io.BytesIO()
        Image.new("RGB", (2, 3), "blue").save(out, "PNG")
        self.png = out.getvalue()

    @staticmethod
    def response(status, body):
        headers = Message()
        headers["Content-Length"] = str(len(body))
        return HTTPResponse(
            status=status, body=io.BytesIO(body), headers=dict(headers.items()),
            msg=headers, preload_content=False,
        )

    def test_transient_failure_retries_then_uses_valid_cache(self):
        # Mock below the adapter so its real retry policy is exercised.
        responses = [self.response(503, b""), self.response(200, self.png)]
        with patch.object(
            HTTPSConnectionPool, "_make_request", side_effect=responses
        ) as get:
            target = self.data.download_product(self.session, self.product, self.root)
            self.assertEqual(target, self.root / "daily.png")
            self.assertEqual(target.read_bytes(), self.png)
            cached = self.data.download_product(self.session, self.product, self.root)
            self.assertEqual(cached, target)
            self.assertEqual(get.call_count, 2)
        self.assertFalse((self.root / "daily.png.part").exists())

    def test_interrupted_png_leaves_neither_cache_nor_partial_file(self):
        # The signature is valid, but the file stops midway through its header.
        response = self.response(200, self.png[:20])
        with patch.object(HTTPSConnectionPool, "_make_request", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "Invalid PNG"):
                self.data.download_product(self.session, self.product, self.root)
        self.assertEqual(list(self.root.iterdir()), [])


class TestMagQuickLookQuery(unittest.TestCase):
    # Rows as returned by the ESA quick-look view for 2026-12-01.
    MAG_CSV = (
        "filepath,filename,begin_time,end_time,"
        "processing_level_name,item_version,filesize\n"
        "/smile/smileps/SMILE/quicklook/2026/12,"
        "SMILE_MAG_QL_24H_20261201_V02.png,2026-12-01T00:00:00.0,"
        "2026-12-02T00:00:00.0,QL,V02,232195\n"
        "/smile/smileps/SMILE/quicklook/2026/12,"
        "SMILE_MAG_QL_02H_20261201T0000-20261201T0200_V02.png,"
        "2026-12-01T00:00:00.0,2026-12-01T02:00:00.0,QL,V02,375303\n"
    )

    def test_mag_query_reads_the_view_that_holds_mag_products(self):
        session = MagicMock()
        session.get.return_value = MagicMock(text=self.MAG_CSV)
        data = SmileUviData(Path("."))

        products = data.query_mag_products(
            session,
            datetime(2026, 12, 1, tzinfo=timezone.utc),
            datetime(2026, 12, 2, tzinfo=timezone.utc),
        )

        query = session.get.call_args.kwargs["params"]["QUERY"]
        self.assertIn("FROM smile.v_ql_data_file_latest", query)
        self.assertNotIn("FROM smile.v_data_file_latest", query)
        self.assertEqual(smile_uvi.MAG_TABLE, "smile.v_ql_data_file_latest")
        session.get.return_value.raise_for_status.assert_called_once()
        self.assertEqual(
            [product["filename"] for product in products],
            [
                "SMILE_MAG_QL_24H_20261201_V02.png",
                "SMILE_MAG_QL_02H_20261201T0000-20261201T0200_V02.png",
            ],
        )

    def test_quick_look_products_cover_every_slot_of_the_day(self):
        start = datetime(2026, 12, 1, tzinfo=timezone.utc)
        hour = timedelta(hours=1)
        reader = csv.DictReader(io.StringIO(self.MAG_CSV))
        products = list(reader)
        data = SmileUviData(Path("."))

        by_slot = data.select_mag_products(products, start, 24)
        self.assertEqual(sorted(by_slot), list(range(24)))
        self.assertEqual(len(by_slot[0]), 2)
        self.assertEqual(len(by_slot[2]), 1)

        daily = data.pick_mag_daily_product(products)
        self.assertEqual(
            daily["filename"], "SMILE_MAG_QL_24H_20261201_V02.png"
        )
        self.assertAlmostEqual(
            data.mag_cursor_fraction(daily, start, start + hour), 1 / 48
        )
        self.assertAlmostEqual(
            data.mag_cursor_fraction(
                daily, start + 23 * hour, start + 24 * hour
            ),
            47 / 48,
        )


class TestMagDailyProductTieBreak(unittest.TestCase):
    # Two products can share a span; the winner must not depend on the
    # order in which the server returned the rows.

    def product(self, filename, begin, end, version):
        return {
            "filepath": "/smile/smileps/SMILE/quicklook/2026/12",
            "filename": filename,
            "begin_time": begin,
            "end_time": end,
            "processing_level_name": "QL",
            "item_version": version,
            "filesize": 1,
        }

    def assert_picked(self, products, filename):
        """The same winner whichever order the response used."""
        for order in (products, list(reversed(products))):
            with self.subTest(first=order[0]["filename"]):
                picked = SmileUviData(Path(".")).pick_mag_daily_product(order)
                self.assertEqual(picked["filename"], filename)

    def test_equal_span_prefers_the_highest_version(self):
        self.assert_picked(
            [
                self.product(
                    "SMILE_MAG_QL_24H_20261201_V02.png",
                    "2026-12-01T00:00:00.0",
                    "2026-12-02T00:00:00.0",
                    "V02",
                ),
                self.product(
                    "SMILE_MAG_QL_24H_20261201_V03.png",
                    "2026-12-01T00:00:00.0",
                    "2026-12-02T00:00:00.0",
                    "V03",
                ),
            ],
            "SMILE_MAG_QL_24H_20261201_V03.png",
        )

    def test_version_numbers_beat_text_order(self):
        self.assert_picked(
            [
                self.product(
                    "SMILE_MAG_QL_24H_20261201_V10.png",
                    "2026-12-01T00:00:00.0",
                    "2026-12-02T00:00:00.0",
                    "V10",
                ),
                self.product(
                    "SMILE_MAG_QL_24H_20261201_V09.png",
                    "2026-12-01T00:00:00.0",
                    "2026-12-02T00:00:00.0",
                    "V09",
                ),
            ],
            "SMILE_MAG_QL_24H_20261201_V10.png",
        )

    def test_equal_span_and_version_prefer_the_latest_window(self):
        self.assert_picked(
            [
                self.product(
                    "SMILE_MAG_QL_24H_20261201_V02.png",
                    "2026-12-01T00:00:00.0",
                    "2026-12-02T00:00:00.0",
                    "V02",
                ),
                self.product(
                    "SMILE_MAG_QL_24H_20261202_V02.png",
                    "2026-12-02T00:00:00.0",
                    "2026-12-03T00:00:00.0",
                    "V02",
                ),
            ],
            "SMILE_MAG_QL_24H_20261202_V02.png",
        )

    def test_equal_window_and_version_fall_back_to_filename(self):
        self.assert_picked(
            [
                self.product(
                    "SMILE_MAG_QL_24H_20261201_A_V02.png",
                    "2026-12-01T00:00:00.0",
                    "2026-12-02T00:00:00.0",
                    "V02",
                ),
                self.product(
                    "SMILE_MAG_QL_24H_20261201_B_V02.png",
                    "2026-12-01T00:00:00.0",
                    "2026-12-02T00:00:00.0",
                    "V02",
                ),
            ],
            "SMILE_MAG_QL_24H_20261201_B_V02.png",
        )

    def test_missing_version_ranks_below_a_known_one(self):
        self.assert_picked(
            [
                self.product(
                    "SMILE_MAG_QL_24H_20261201_ZZ.png",
                    "2026-12-01T00:00:00.0",
                    "2026-12-02T00:00:00.0",
                    "",
                ),
                self.product(
                    "SMILE_MAG_QL_24H_20261201_V01.png",
                    "2026-12-01T00:00:00.0",
                    "2026-12-02T00:00:00.0",
                    "V01",
                ),
            ],
            "SMILE_MAG_QL_24H_20261201_V01.png",
        )

    def test_empty_window_is_skipped_as_before(self):
        broken = self.product(
            "SMILE_MAG_QL_24H_20261201_V09.png",
            "2026-12-02T00:00:00.0",
            "2026-12-01T00:00:00.0",
            "V09",
        )
        good = self.product(
            "SMILE_MAG_QL_24H_20261201_V02.png",
            "2026-12-01T00:00:00.0",
            "2026-12-02T00:00:00.0",
            "V02",
        )
        self.assert_picked([broken, good], "SMILE_MAG_QL_24H_20261201_V02.png")
        self.assertIsNone(
            SmileUviData(Path(".")).pick_mag_daily_product([broken])
        )


class TestCatalogCheckColumnClick(unittest.TestCase):
    """A click on the check column must not disturb the tree selection."""

    class StubTree:
        def __init__(self, column, row, values, tags):
            self.column = column
            self.row = row
            self.values = list(values)
            self.tags = tuple(tags)
            self.removed = []
            self.written = []

        def identify_column(self, x):
            return self.column

        def identify_row(self, y):
            return self.row

        def item(self, row, values=None):
            if values is None:
                return {"values": list(self.values), "tags": self.tags}
            self.values = list(values)
            self.written.append((row, list(values)))

        def selection_remove(self, row):
            self.removed.append(row)

    class StubEvent:
        def __init__(self, x, y):
            self.x = x
            self.y = y

    def panel(self, column="#1", row="row1", values=None,
              tags=("/data/video_20261201.mp4",)):
        stub = ControlPanel.__new__(ControlPanel)
        stub.tree = self.StubTree(
            column, row,
            values or ("\u2610", "20261201", "48", "5"),
            tags,
        )
        stub._marked = set()
        return stub

    def test_check_column_click_never_removes_the_selection(self):
        stub = self.panel()
        ControlPanel._on_tree_click(stub, self.StubEvent(12, 24))
        self.assertEqual(stub.tree.removed, [])

    def test_check_column_click_breaks_the_button_binding(self):
        stub = self.panel()
        result = ControlPanel._on_tree_click(stub, self.StubEvent(12, 24))
        self.assertEqual(result, "break")

    def test_check_column_click_toggles_the_mark_and_the_box(self):
        stub = self.panel()
        ControlPanel._on_tree_click(stub, self.StubEvent(12, 24))
        self.assertEqual(stub._marked, {"/data/video_20261201.mp4"})
        self.assertEqual(stub.tree.values[0], "\u2611")
        ControlPanel._on_tree_click(stub, self.StubEvent(12, 24))
        self.assertEqual(stub._marked, set())
        self.assertEqual(stub.tree.values[0], "\u2610")

    def test_other_column_click_keeps_the_default_behaviour(self):
        stub = self.panel(column="#2")
        result = ControlPanel._on_tree_click(stub, self.StubEvent(120, 24))
        self.assertIsNone(result)
        self.assertEqual(stub.tree.removed, [])
        self.assertEqual(stub.tree.written, [])
        self.assertEqual(stub._marked, set())

    def test_click_on_empty_space_does_nothing(self):
        stub = self.panel(row="")
        result = ControlPanel._on_tree_click(stub, self.StubEvent(12, 400))
        self.assertIsNone(result)
        self.assertEqual(stub.tree.removed, [])


class TestHelpDialog(unittest.TestCase):
    """Issue #31: the Help dialog carries the note; the panel does not."""

    def _tree(self):
        with open("smile_uvi.py", "r", encoding="utf-8") as handle:
            return ast.parse(handle.read(), filename="smile_uvi.py")

    def _class(self, tree, name):
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == name:
                return node
        self.fail("class not found: " + name)

    def test_app_defines_show_help(self):
        cls = self._class(self._tree(), "SmileUviApp")
        methods = {n.name for n in cls.body
                   if isinstance(n, ast.FunctionDef)}
        self.assertIn("_show_about", methods)
        self.assertIn("_show_help", methods)

    def test_top_bar_creates_a_help_button(self):
        tree = self._tree()
        found = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = getattr(func, "attr", getattr(func, "id", ""))
            if name != "Button":
                continue
            for kw in node.keywords:
                if (kw.arg == "text" and isinstance(kw.value, ast.Constant)
                        and kw.value.value == "Help"):
                    found = True
        self.assertTrue(found, "no ttk.Button(text='Help') found")

    def test_orbit_widget_builds_no_note_but_keeps_intro(self):
        cls = self._class(self._tree(), "OrbitGlobeWidget")
        assigned = set()
        for node in ast.walk(cls):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Attribute):
                        assigned.add(tgt.attr)
        self.assertIn("geolocation_intro", assigned)
        self.assertNotIn("geolocation_note", assigned)
        for node in ast.walk(cls):
            if (isinstance(node, ast.Attribute)
                    and node.attr == "geolocation_note"):
                self.fail("geolocation_note at line %d"
                          % node.lineno)

    def test_help_dialog_keeps_the_full_note_text(self):
        cls = self._class(self._tree(), "SmileUviApp")
        texts = []
        for node in cls.body:
            if (isinstance(node, ast.FunctionDef)
                    and node.name == "_show_help"):
                for sub in ast.walk(node):
                    if (isinstance(sub, ast.Constant)
                            and isinstance(sub.value, str)):
                        texts.append(sub.value)
        joined = "\n".join(texts)
        self.assertTrue(joined, "_show_help has no text")
        for anchor in (
            "Missing for calibrated geolocation:",
            "Fit limits:",
            "Telemetry: latitude/longitude refer",
            "Image ellipse eccentricity",
        ):
            self.assertIn(anchor, joined)

class TestNoTelemetryApi(unittest.TestCase):
    """The dead compatibility no-op is gone and nothing calls it."""

    def test_control_panel_has_no_set_telemetry(self):
        self.assertFalse(hasattr(ControlPanel, "set_telemetry"))

    def test_source_defines_and_calls_nothing_named_set_telemetry(self):
        with open("smile_uvi.py", "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename="smile_uvi.py")
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "set_telemetry":
                found.append(("def", node.lineno))
            elif isinstance(node, ast.Attribute) and node.attr == "set_telemetry":
                found.append(("attribute", node.lineno))
            elif isinstance(node, ast.Name) and node.id == "set_telemetry":
                found.append(("name", node.lineno))
        self.assertEqual(found, [])


class TestNssdcStatus(unittest.TestCase):
    @patch('smile_uvi.requests.post')
    def test_nssdc_status_ok(self, mock_post):
        """Test that a successful response with success=True reports ok."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"success": True, "page": {"total": 100}}
        mock_post.return_value = mock_response

        state, detail = check_nssdc_status()
        self.assertEqual(state, "ok")

        # Verify request parameters
        args, kwargs = mock_post.call_args
        self.assertEqual(args[0], NSSDC_LIST_URL)
        self.assertEqual(kwargs['data'].get("instrument"), "UVI")

    @patch('smile_uvi.requests.post')
    def test_nssdc_status_success_false(self, mock_post):
        """Test that success=False reports down with an error code."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"success": False, "errorCode": "999"}
        mock_post.return_value = mock_response

        state, detail = check_nssdc_status()
        self.assertEqual(state, "down")
        self.assertIn("999", detail)

    @patch('smile_uvi.requests.post')
    def test_nssdc_status_timeout(self, mock_post):
        """Test that a request timeout reports down."""
        mock_post.side_effect = requests.exceptions.Timeout("Timeout")
        state, detail = check_nssdc_status()
        self.assertEqual(state, "down")
        self.assertIn("Timeout", detail)

    @patch('smile_uvi.requests.post')
    def test_nssdc_status_invalid_json(self, mock_post):
        """Test that invalid JSON response reports down."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.side_effect = ValueError("Invalid JSON")
        mock_post.return_value = mock_response

        state, detail = check_nssdc_status()
        self.assertEqual(state, "down")
        self.assertIn("invalid JSON", detail)

    @patch('smile_uvi.requests.post')
    def test_nssdc_status_moved(self, mock_post):
        """Test that 404, 405, and 410 codes report moved."""
        for code in (404, 405, 410):
            mock_response = MagicMock()
            mock_response.status_code = code
            mock_post.return_value = mock_response
            state, detail = check_nssdc_status()
            self.assertEqual(state, "moved")
            self.assertIn(f"HTTP {code}", detail)

    @patch('smile_uvi.requests.post')
    def test_nssdc_status_server_error(self, mock_post):
        for code in (500, 501, 502, 503, 504, 599):
            with self.subTest(code=code):
                mock_post.return_value = MagicMock(status_code=code)
                state, detail = check_nssdc_status()
                self.assertEqual(state, "down")
                self.assertIn(f"HTTP {code}", detail)
                self.assertIn("server error", detail)

    @patch('smile_uvi.requests.post')
    def test_nssdc_status_missing_success(self, mock_post):
        """Test that a missing success key reports down (requirement)."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"page": {"total": 100}}
        mock_post.return_value = mock_response

        state, detail = check_nssdc_status()
        self.assertEqual(state, "down")

    @patch('smile_uvi.requests.post')
    def test_nssdc_status_rejects_non_boolean_success(self, mock_post):
        response = MagicMock(status_code=200)
        mock_post.return_value = response
        for value in (1, "true"):
            with self.subTest(value=value):
                response.json.return_value = {"success": value}
                state, _ = check_nssdc_status()
                self.assertEqual(state, "down")

    @patch('smile_uvi.requests.post')
    def test_nssdc_status_rejects_invalid_response_shape(self, mock_post):
        response = MagicMock(status_code=200)
        mock_post.return_value = response
        for payload in (None, [], "invalid", {"success": True, "page": []}):
            with self.subTest(payload=payload):
                response.json.return_value = payload
                state, detail = check_nssdc_status()
                self.assertEqual(state, "down")
                self.assertIn("invalid JSON response", detail)

class TestRenderedMagBand(unittest.TestCase):
    """The MAG quick-look plot must reach the rendered frame, not just the query."""

    def test_mag_plot_is_drawn_inside_the_frame_band(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "uvi.png"
            Image.new("RGB", (64, 64), "navy").save(source)
            mag_plot = root / "mag.png"
            plot = Image.new("RGB", (200, 100), "white")
            ImageDraw.Draw(plot).line((0, 50, 200, 50), fill=(0, 128, 255), width=3)
            plot.save(mag_plot)

            layout = plan_layout([(64, 64)], (200, 100))
            data = SmileUviData(root)
            begin = datetime(2026, 12, 1, tzinfo=timezone.utc)
            daily = {
                "filename": "SMILE_MAG_QL_24H_20261201_V02.png",
                "begin_time": begin.isoformat(),
                "end_time": (begin + timedelta(days=1)).isoformat(),
            }

            def band_pixels(destination):
                with Image.open(destination) as frame:
                    self.assertEqual(
                        frame.size, (layout["width"], layout["height"])
                    )
                    band = frame.crop((0, layout["uvi_height"] + FRAME_GAP,
                                      layout["width"], layout["height"]))
                    return band.tobytes()

            def blue_pixels(data):
                return [
                    index for index in range(0, len(data), 3)
                    if data[index + 2] > 150 and data[index] < 120
                ]

            drawn = root / "frame_drawn.png"
            data.render_frame(
                source, drawn, begin, begin + timedelta(hours=1),
                {"filename": "uvi.png"}, layout,
                mag_products=[daily], mag_product=daily,
                mag_image=mag_plot, cursor_fraction=0.5,
            )
            self.assertTrue(drawn.is_file())
            self.assertEqual(list(root.glob("*.part")), [])
            self.assertGreater(len(blue_pixels(band_pixels(drawn))), 0)

            empty = root / "frame_empty.png"
            data.render_frame(
                source, empty, begin, begin + timedelta(hours=1),
                {"filename": "uvi.png"}, layout,
                mag_products=[daily], mag_product=daily,
                mag_image=None, cursor_fraction=0.5,
            )
            self.assertEqual(len(blue_pixels(band_pixels(empty))), 0)


class TestInterruptedWrites(unittest.TestCase):
    """A KeyboardInterrupt between the write and the rename must leave no
    ``.part`` file behind."""

    @staticmethod
    def _fake_writer():
        class FakeVideoWriter:
            def __init__(self, path, _codec, _fps, _size):
                self.path = Path(path)

            def isOpened(self):
                return True

            def write(self, _frame):
                pass

            def release(self):
                self.path.write_bytes(b"video")

        return FakeVideoWriter

    @staticmethod
    def _fail_on_rename(match, observed):
        """Raise on the rename of a path whose name ends with ``match``."""
        real_replace = Path.replace

        def _rename(path, target):
            if path.name.endswith(match):
                observed.append(path.is_file())
                raise KeyboardInterrupt
            return real_replace(path, target)

        return _rename

    def test_render_frame_leaves_no_part_file_when_interrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "uvi.png"
            Image.new("RGB", (32, 32), "navy").save(source)
            layout = plan_layout([(32, 32)], (200, 100))
            begin = datetime(2026, 12, 1, tzinfo=timezone.utc)
            destination = root / "frame.png"
            observed = []

            with patch.object(Path, "replace", autospec=True,
                              side_effect=self._fail_on_rename(
                                  ".part", observed)):
                with self.assertRaises(KeyboardInterrupt):
                    SmileUviData(root).render_frame(
                        source, destination, begin,
                        begin + timedelta(hours=1),
                        {"filename": "uvi.png"}, layout,
                    )

            self.assertEqual(
                observed, [True], "the .part file existed at the rename"
            )
            self.assertFalse(destination.exists())
            self.assertEqual(list(root.glob("*.part")), [])

    def test_create_video_leaves_no_part_file_when_interrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames_dir = root / "frames_1samples"
            frames_dir.mkdir()
            Image.new("RGB", (4, 4), "navy").save(
                frames_dir / "frame_000000.png"
            )
            video = root / "smile_uvi_20261205_1samples_1fps.mp4"
            observed = []

            with patch("smile_uvi.cv2.VideoWriter", self._fake_writer()), \
                    patch.object(Path, "replace", autospec=True,
                                 side_effect=self._fail_on_rename(
                                     ".part.mp4", observed)):
                with self.assertRaises(KeyboardInterrupt):
                    SmileUviData(root).create_video(frames_dir, video, 1, 1)

            self.assertEqual(
                observed, [True], "the .part.mp4 file existed at the rename"
            )
            self.assertFalse(video.exists())
            self.assertFalse(video.with_suffix(".json").exists())
            self.assertEqual(list(root.glob("*.part.mp4")), [])
            self.assertEqual(list(root.glob("*.part")), [])

    def test_create_video_leaves_no_sidecar_part_when_interrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames_dir = root / "frames_1samples"
            frames_dir.mkdir()
            Image.new("RGB", (4, 4), "navy").save(
                frames_dir / "frame_000000.png"
            )
            (frames_dir / "frame_meta.json").write_text(
                '{"split": 1, "date": "2026-12-05",'
                ' "frame_times": ["2026-12-05T00:00:10+00:00"],'
                ' "frame_time_estimated": [false]}',
                encoding="utf-8",
            )
            video = root / "smile_uvi_20261205_1samples_1fps.mp4"
            observed = []

            with patch("smile_uvi.cv2.VideoWriter", self._fake_writer()), \
                    patch.object(Path, "replace", autospec=True,
                                 side_effect=self._fail_on_rename(
                                     ".json.part", observed)):
                with self.assertRaises(KeyboardInterrupt):
                    SmileUviData(root).create_video(frames_dir, video, 1, 1)

            self.assertEqual(
                observed, [True], "the sidecar .part existed at the rename"
            )
            self.assertEqual(video.read_bytes(), b"video")
            self.assertFalse(video.with_suffix(".json").exists())
            self.assertEqual(list(root.glob("*.part")), [])
