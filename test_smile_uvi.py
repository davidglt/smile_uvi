# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline checks for the sampler's plot calibration, timeline and downloads."""

import io
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from email.message import Message
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
from urllib3 import HTTPResponse
from urllib3.connectionpool import HTTPSConnectionPool

from smile_uvi import (
    SmileUviData, axis_calibration, gridline_columns, make_session, plan_layout,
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
