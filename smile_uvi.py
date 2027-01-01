#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Created: 2026-11-10
# Updated: 2027-01-01
# Author: David González López-Tercero <davidglt@dragonit.es>
# SPDX-FileCopyrightText: 2026 David González López-Tercero <davidglt@dragonit.es>
# SPDX-License-Identifier: GPL-3.0-or-later
"""SMILE UVI GUI: download daily samples and play the MP4 video."""

import csv
import io
import json
import os
import shutil
import sys
from collections import OrderedDict
import threading
import time
import webbrowser
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import requests
import tkinter as tk
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk
from requests.adapters import HTTPAdapter
from tkinter import ttk, messagebox, font as tkfont
from urllib3.util.retry import Retry

from smile_orbit import parse_oem_orbit, render_orbit_scene
from smile_orbit import parse_nssdc_orbit_cdf, select_nssdc_orbit_product
from smile_orbit import fit_camera_for_video, normalize_uvi_frame
from smile_orbit import parse_attitude_cdf, select_attitude_product
from smile_orbit import OVERLAY_GROUPS, select_orbit_product
from smile_orbit import earth_fixed_from_gse, position_at_seconds
from smile_orbit import video_frame_time
from smile_sampling import DAY_SECONDS, parse_timestamp, select_samples
from smile_caption import BULB_COLOURS, BULB_OUTLINES, BULB_WORDS
from smile_caption import CaptionCache, CaptionRecord, STATE_UNKNOWN
from smile_caption import agreement_record
from smile_caption import ocr_engine, slot_caption_summaries, subsatellite_from_itrs
from smile_caption import WINDOW_MISMATCH, compare_mag_window, mag_window_note, read_mag
from smile_caption import STATE_DISAGREE, check_hour_axis, group_y_labels
from smile_caption import mag_y_labels_note, panel_bands


BASE_URL = "https://emds.esac.esa.int/service"
TABLE = "smile.v_ql_data_file_latest"
# MAG quick-look plots live in the same quick-look view as UVI. The
# v_data_file_latest view only carries auxiliary (GSS) rows, so querying it
# for MAG always returned nothing.
MAG_TABLE = "smile.v_ql_data_file_latest"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_RECORDS = 100000
FRAME_GAP = 5
MAG_AXIS_SPINE_FRACTION = 0.5
MAG_AXIS_HOURS_PER_TICK = 3.0
__version__ = "2.1.2"

# TAP service health probe
TAP_PROBE_PATHS = ("/tap/capabilities", "/tap/tables")
TAP_PROBE_QUERY = (
    "/tap/sync?REQUEST=doQuery&LANG=ADQL&FORMAT=csv"
    "&QUERY=SELECT+TOP+1+instrument_name+FROM+smile.v_data_file_latest"
)
TAP_PROBE_TIMEOUT = 15
TAP_LINK_URL = BASE_URL + "/tap"

# NSSDC (Chinese space agency, CAS) SMILE quick-look mirror
NSSDC_BASE_URL = "https://smile.nssdc.ac.cn"
NSSDC_LIST_URL = NSSDC_BASE_URL + "/product/smile/quicklook/image/list.htm"
NSSDC_IMAGE_URL = NSSDC_BASE_URL + "/quicklook/"
NSSDC_AUXILIARY_LIST_URL = (
    NSSDC_BASE_URL + "/product/smile/auxiliary/list.htm"
)
NSSDC_AUXILIARY_DOWNLOAD_URL = (
    NSSDC_BASE_URL + "/product/smile/auxiliary/download.htm"
)
NSSDC_PAGE_LIMIT = 500

# Data sources selectable in the top bar
SOURCE_ESA = "esa"
SOURCE_CNSA = "cnsa"
DEFAULT_SOURCE = SOURCE_ESA
SOURCE_LABELS = {
    SOURCE_ESA: "ESA TAP server",
    SOURCE_CNSA: "CNSA / NSSDC archive",
}

# Auto-check modes for the status light
MODE_MANUAL = "manual"
MODE_60S = "every60"
MODE_LABELS = {
    MODE_MANUAL: "Manual",
    MODE_60S: "Every 60 s",
}
MODE_INTERVALS_MS = {
    MODE_MANUAL: None,
    MODE_60S: 60000,
}
DEFAULT_MODE = MODE_MANUAL


def adql_string(value):
    """Escape a value for use in an ADQL string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def make_session():
    """Create a requests.Session with retry and a custom User-Agent."""
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "smile-uvi-daily-sampler/1.0"
    return session


def check_tap_status(timeout=TAP_PROBE_TIMEOUT):
    """Probe the ESA TAP service and report its health.

    Returns a tuple ``(state, detail)`` where *state* is one of:

    - ``"ok"``    -> the service answers queries,
    - ``"down"``  -> unreachable, or in maintenance (5xx),
    - ``"moved"`` -> reachable but the TAP routes are gone (4xx).

    *detail* is a human readable one-liner with the HTTP code or error.
    """
    headers = {"User-Agent": "smile-uvi-daily-sampler/1.0"}
    urls = [BASE_URL + path for path in TAP_PROBE_PATHS]
    urls.append(BASE_URL + TAP_PROBE_QUERY)
    last_detail = "no response"

    for url in urls:
        try:
            response = requests.get(
                url, timeout=timeout, headers=headers,
            )
        except requests.RequestException as exc:
            last_detail = f"{type(exc).__name__}: {exc}"
            continue

        code = response.status_code
        if code < 400:
            return "ok", f"HTTP {code}"
        if code in (500, 502, 503, 504):
            last_detail = f"HTTP {code}"
            continue
        if code in (404, 405, 410):
            last_detail = f"HTTP {code}"
            return "moved", last_detail
        last_detail = f"HTTP {code}"

    if last_detail.startswith("HTTP 503"):
        return "down", "HTTP 503 - server down or in maintenance"
    if last_detail.startswith("HTTP 5"):
        return "down", last_detail + " - server error"
    return "down", last_detail


def check_nssdc_status(timeout=TAP_PROBE_TIMEOUT):
    """Probe the NSSDC (CAS) SMILE quick-look service.

    Returns ``(state, detail)`` using the same vocabulary as
    :func:`check_tap_status`.
    """
    headers = {"User-Agent": "smile-uvi-daily-sampler/1.0"}
    try:
        response = requests.post(
            NSSDC_LIST_URL,
            data={
                "group": "5", "limit": "1", "start": "0",
                "order": "data_time", "type": "DESC", "instrument": "UVI",
            },
            timeout=timeout,
            headers=headers,
        )
    except requests.RequestException as exc:
        return "down", f"{type(exc).__name__}: {exc}"

    code = response.status_code
    if code >= 400:
        if code in (404, 405, 410):
            return "moved", f"HTTP {code} - endpoints changed"
        if 500 <= code < 600:
            return "down", f"HTTP {code} - server error"
        return "down", f"HTTP {code}"

    try:
        payload = response.json()
    except ValueError:
        return "down", "HTTP 200 - invalid JSON response"

    if not isinstance(payload, dict):
        return "down", f"HTTP {code} - invalid JSON response: expected an object"
    if payload.get("success") is not True:
        return "down", f"service error code {payload.get('errorCode')}"

    page = payload.get("page")
    if page is not None and not isinstance(page, dict):
        return "down", f"HTTP {code} - invalid JSON response: expected a page object"
    total = (page or {}).get("total")
    return "ok", f"HTTP 200 - {total} products indexed"


def valid_png(path):
    """Return True if *path* exists and is a valid PNG file."""
    if not path.is_file():
        return False

    try:
        with Image.open(path) as image:
            if image.format != "PNG":
                return False
            image.verify()
        return True
    except (OSError, SyntaxError, ValueError):
        return False


def get_font(size):
    """Return a TrueType font at *size*, falling back to the default."""
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_fitted_text(draw, position, text, font, max_width,
                     fill="white"):
    """Draw *text* at *position*, truncating with '...' if it exceeds *max_width*."""
    if draw.textbbox((0, 0), text, font=font)[2] > max_width:
        while text and (
            draw.textbbox((0, 0), text + "...", font=font)[2]
            > max_width
        ):
            text = text[:-1]
        text += "..."

    draw.text(position, text, fill=fill, font=font)


def gridline_columns(array):
    """Return the vertical gridline columns of a MAG quick-look plot.

    The gridlines are the light-grey vertical lines inside the panels; they
    mark the hour labels of the x axis, so they are the real calibration
    between pixels and time. Returns an empty list when none are found.
    """
    height, width = array.shape[:2]
    maximum = array.max(axis=2)
    minimum = array.min(axis=2)
    grey = (maximum >= 180) & (maximum <= 235) & ((maximum - minimum) < 25)

    # Rows inside the first panel: between its top and bottom spines.
    dark = array.max(axis=2) < 130
    long_rows = np.flatnonzero(dark.sum(axis=1) > width * 0.7)
    groups = []
    if long_rows.size:
        current = [int(long_rows[0])]
        for row in long_rows[1:]:
            row = int(row)
            if row - current[-1] <= 3:
                current.append(row)
            else:
                groups.append(current)
                current = [row]
        groups.append(current)
    if len(groups) >= 2:
        top = groups[0][-1] + 5
        bottom = groups[1][0] - 5
    else:
        top, bottom = 0, height - 1
    if bottom - top < 10:
        return []

    counts = grey[top:bottom, :].sum(axis=0)
    columns = np.flatnonzero(counts >= (bottom - top) * 0.55)
    if columns.size < 3:
        return []

    groups = []
    current = [int(columns[0])]
    for column in columns[1:]:
        column = int(column)
        if column - current[-1] <= 3:
            current.append(column)
        else:
            groups.append(current)
            current = [column]
    groups.append(current)
    return [int(round(np.mean(group))) for group in groups]


def axis_calibration(image):
    """Calibrate the MAG plot x axis in pixels, from its own gridlines.

    Returns a dict with ``left``/``right`` (the columns for the product's
    begin and end times), ``ticks``, ``step_hours`` and ``method``. The
    gridline method is preferred because it matches the printed hour labels;
    panel spines and image edges are only fallbacks.
    """
    array = np.asarray(image.convert("RGB"))
    height, width = array.shape[:2]

    lines = gridline_columns(array)
    if len(lines) >= 3:
        spacings = np.diff(lines)
        step = float(np.median(spacings))
        if step > 0 and max(spacings) - min(spacings) <= step * 0.25:
            hours_per_interval = MAG_AXIS_HOURS_PER_TICK
            return {
                "left": lines[0],
                "right": lines[-1],
                "ticks": len(lines),
                "step_hours": hours_per_interval,
                "method": "gridlines",
            }

    dark = array.max(axis=2) < 130
    counts = dark.sum(axis=0)
    columns = np.flatnonzero(counts >= height * MAG_AXIS_SPINE_FRACTION)
    if columns.size >= 2:
        left, right = int(columns[0]), int(columns[-1])
        if right - left >= width // 4:
            return {
                "left": left, "right": right, "ticks": 0,
                "step_hours": None, "method": "spines",
            }

    return {
        "left": 0, "right": width - 1, "ticks": 0,
        "step_hours": None, "method": "edges",
    }


DEFAULT_AXIS_CACHE_MAXSIZE = 50
_AXIS_CACHE = OrderedDict()
_AXIS_CACHE_LOCK = threading.RLock()
AXIS_CACHE_MAXSIZE = DEFAULT_AXIS_CACHE_MAXSIZE


def configure_axis_cache(maxsize=DEFAULT_AXIS_CACHE_MAXSIZE):
    """Set the maximum MAG axis-calibration cache size and clear old entries."""
    if maxsize is not None and maxsize < 0:
        raise ValueError("maxsize must be zero or greater")
    global AXIS_CACHE_MAXSIZE
    with _AXIS_CACHE_LOCK:
        AXIS_CACHE_MAXSIZE = maxsize
        _AXIS_CACHE.clear()


def axis_cache_maxsize_from_env():
    """Return the cache limit requested by SMILE_UVI_AXIS_CACHE_SIZE."""
    raw = os.environ.get("SMILE_UVI_AXIS_CACHE_SIZE")
    if raw is None or not raw.strip():
        return DEFAULT_AXIS_CACHE_MAXSIZE
    try:
        maxsize = int(raw.strip())
    except ValueError:
        raise ValueError(
            f"SMILE_UVI_AXIS_CACHE_SIZE must be an integer, got {raw!r}"
        ) from None
    if maxsize < 0:
        raise ValueError("SMILE_UVI_AXIS_CACHE_SIZE must be zero or greater")
    return maxsize


def apply_axis_cache_env():
    """Apply SMILE_UVI_AXIS_CACHE_SIZE, falling back to the default."""
    try:
        configure_axis_cache(axis_cache_maxsize_from_env())
    except ValueError as cache_error:
        print(
            f"WARNING: {cache_error}; using "
            f"{DEFAULT_AXIS_CACHE_MAXSIZE} entries.",
            file=sys.stderr,
        )
        configure_axis_cache(DEFAULT_AXIS_CACHE_MAXSIZE)
    return AXIS_CACHE_MAXSIZE


apply_axis_cache_env()


def mag_axis_calibration_cached(path):
    """Cache :func:`axis_calibration` per file so each plot is scanned once."""
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError:
        key = (str(path), 0)

    with _AXIS_CACHE_LOCK:
        calibration = _AXIS_CACHE.pop(key, None)
        if calibration is not None:
            _AXIS_CACHE[key] = calibration
            return calibration

    with Image.open(path) as image:
        calibration = axis_calibration(image)

    with _AXIS_CACHE_LOCK:
        if AXIS_CACHE_MAXSIZE is None:
            _AXIS_CACHE[key] = calibration
        elif AXIS_CACHE_MAXSIZE > 0:
            _AXIS_CACHE[key] = calibration
            while len(_AXIS_CACHE) > AXIS_CACHE_MAXSIZE:
                _AXIS_CACHE.popitem(last=False)
        else:
            _AXIS_CACHE.clear()
    return calibration


# Printed MAG text (issue #34).  One OCR read costs about two seconds, so the
# reading of each plot is kept per file (path and mtime, like the axis
# calibration above) in its own bounded LRU.  The default of 20 readings is
# ample: the app downloads one 24 h plot per day.
DEFAULT_MAG_READ_CACHE_MAXSIZE = 20
_MAG_READ_CACHE = OrderedDict()
_MAG_READ_CACHE_LOCK = threading.RLock()
MAG_READ_CACHE_MAXSIZE = DEFAULT_MAG_READ_CACHE_MAXSIZE


def configure_mag_read_cache(maxsize=DEFAULT_MAG_READ_CACHE_MAXSIZE):
    """Set the maximum MAG reading cache size and clear old entries."""
    if maxsize is not None and maxsize < 0:
        raise ValueError("maxsize must be zero or greater")
    global MAG_READ_CACHE_MAXSIZE
    with _MAG_READ_CACHE_LOCK:
        MAG_READ_CACHE_MAXSIZE = maxsize
        _MAG_READ_CACHE.clear()


def mag_read_cache_maxsize_from_env():
    """Return the cache limit requested by SMILE_UVI_MAG_READ_CACHE_SIZE."""
    raw = os.environ.get("SMILE_UVI_MAG_READ_CACHE_SIZE")
    if raw is None or not raw.strip():
        return DEFAULT_MAG_READ_CACHE_MAXSIZE
    try:
        maxsize = int(raw.strip())
    except ValueError:
        raise ValueError(
            f"SMILE_UVI_MAG_READ_CACHE_SIZE must be an integer, got {raw!r}"
        ) from None
    if maxsize < 0:
        raise ValueError(
            "SMILE_UVI_MAG_READ_CACHE_SIZE must be zero or greater"
        )
    return maxsize


def apply_mag_read_cache_env():
    """Apply SMILE_UVI_MAG_READ_CACHE_SIZE, falling back to the default."""
    try:
        configure_mag_read_cache(mag_read_cache_maxsize_from_env())
    except ValueError as cache_error:
        print(
            f"WARNING: {cache_error}; using "
            f"{DEFAULT_MAG_READ_CACHE_MAXSIZE} entries.",
            file=sys.stderr,
        )
        configure_mag_read_cache(DEFAULT_MAG_READ_CACHE_MAXSIZE)
    return MAG_READ_CACHE_MAXSIZE


apply_mag_read_cache_env()


def mag_reading_cached(path, reader=None):
    """Read the printed text of a MAG plot once per file.

    The key is the path and its mtime, as for the axis calibration.  A failed
    read is not cached, so the next call tries again.
    """
    path = Path(path)
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError:
        key = (str(path), 0)

    with _MAG_READ_CACHE_LOCK:
        reading = _MAG_READ_CACHE.pop(key, None)
        if reading is not None:
            _MAG_READ_CACHE[key] = reading
            return reading

    reading = (reader or read_mag)(path)

    with _MAG_READ_CACHE_LOCK:
        if MAG_READ_CACHE_MAXSIZE is None:
            _MAG_READ_CACHE[key] = reading
        elif MAG_READ_CACHE_MAXSIZE > 0:
            _MAG_READ_CACHE[key] = reading
            while len(_MAG_READ_CACHE) > MAG_READ_CACHE_MAXSIZE:
                _MAG_READ_CACHE.popitem(last=False)
        else:
            _MAG_READ_CACHE.clear()
    return reading


def plan_layout(uvi_sizes, mag_size, max_images_height=2400,
                max_width=1600):
    """Compute a frame size where UVI and MAG share one width.

    Both images are drawn at exactly ``width`` pixels, with their own aspect
    ratio (no stretching), separated by *FRAME_GAP* black pixels, so their
    combined height stays under *max_images_height*.
    """
    uvi_aspect = max(
        (height / width for width, height in uvi_sizes), default=1.0
    )
    mag_aspect = (
        mag_size[1] / mag_size[0] if mag_size and mag_size[0] else 0.5
    )
    width = min(
        max_width,
        int((max_images_height - FRAME_GAP) / (uvi_aspect + mag_aspect)),
    )
    width = max(480, width)
    uvi_height = int(round(width * uvi_aspect))
    mag_height = int(round(width * mag_aspect))
    return {
        "width": width,
        "uvi_height": uvi_height,
        "mag_height": mag_height,
        "height": uvi_height + FRAME_GAP + mag_height,
    }


FRAME_META_FILENAME = "frame_meta.json"


def _on_mousewheel(event, widget):
    """Handle mouse wheel / trackpad scroll with macOS normalization."""
    if sys.platform == "darwin":
        delta = -1 * event.delta
    else:
        delta = -1 * int(event.delta / 120)
    widget.yview_scroll(delta, "units")


def _bind_scroll(widget):
    """Bind scroll events to *widget* only while the cursor is over it."""
    def _on_enter(_event):
        widget.bind_all(
            "<MouseWheel>",
            lambda e: _on_mousewheel(e, widget),
        )
        widget.bind_all(
            "<Shift-MouseWheel>",
            lambda e: widget.xview_scroll(
                -1 * e.delta if sys.platform == "darwin"
                else -1 * int(e.delta / 120),
                "units",
            ),
        )

    def _on_leave(_event):
        widget.unbind_all("<MouseWheel>")
        widget.unbind_all("<Shift-MouseWheel>")

    widget.bind("<Enter>", _on_enter)
    widget.bind("<Leave>", _on_leave)


def caption_slot_agreements(orbit_track, selected, caption_records, samples,
                            day_start):
    """Precompute the caption-versus-orbit agreement of each video slot.

    The caption prints the UTC of the position it prints, so when a
    caption parses the orbit sample is taken at that printed instant:
    the video-layout slot estimate can be tens of minutes away from the
    real frame time, and a fast-moving spacecraft turns that into a
    systematic false disagreement.  The estimate remains only as the
    fallback for frames whose caption carries no usable UTC.  A slot
    without a usable orbit sample stays ``None``, which the bulb shows
    as grey.
    """
    agreements = [None] * samples
    for slot in range(samples):
        product = selected.get(slot)
        record = (
            caption_records.get(product["filename"])
            if product else None
        )
        if record is None:
            continue
        parsed = CaptionRecord.from_dict(record)
        timestamp = parsed.utc if parsed.parse_ok else None
        if timestamp is None:
            timestamp = video_frame_time(orbit_track, slot, samples)
        if timestamp is None:
            continue
        position = position_at_seconds(
            orbit_track, (timestamp - day_start).total_seconds()
        )
        if position is None:
            continue
        rotation = np.asarray(
            earth_fixed_from_gse(timestamp), dtype=float
        ).reshape(3, 3)
        orbit_point = subsatellite_from_itrs(
            rotation @ np.asarray(position, dtype=float)
        )
        agreements[slot] = agreement_record(record, orbit_point)
    return agreements


class SmileUviData:
    """Data layer: query, download, cache, render, and video creation."""

    def __init__(self, output_root: Path):
        """Initialise the data layer with the root output directory."""
        self.output_root = output_root

    def day_dir(self, day: date) -> Path:
        """Return the directory for a given day (YYYYMMDD format)."""
        return self.output_root / day.strftime("%Y%m%d")

    def originals_dir(self, day: date) -> Path:
        """Return the originals sub-directory for a day."""
        return self.day_dir(day) / "originals"

    def frames_dir(self, day: date, samples: int) -> Path:
        """Return the frames sub-directory for a day and sample count."""
        return self.day_dir(day) / f"frames_{samples}samples"

    def manifest_path(self, day: date, samples: int) -> Path:
        """Return the manifest CSV path for a day and sample count."""
        return self.day_dir(day) / f"manifest_{samples}samples.csv"

    def write_manifest(self, day: date, samples: int, selected,
                       frame_times, frame_time_estimated, source_agency):
        """Write the selected-frame manifest atomically as UTF-8 CSV."""
        path = self.manifest_path(day, samples)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".part")
        columns = (
            "slot",
            "slot_start_utc",
            "slot_end_utc",
            "observation_time_utc",
            "observation_time_estimated",
            "frame_filename",
            "uvi_filename",
            "uvi_begin_time",
            "uvi_end_time",
            "uvi_item_version",
            "source_agency",
        )
        start = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
        slot_seconds = DAY_SECONDS / samples

        try:
            with temporary.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                for slot in range(samples):
                    slot_start = start + timedelta(seconds=slot * slot_seconds)
                    slot_end = start + timedelta(seconds=(slot + 1) * slot_seconds)
                    product = selected.get(slot)
                    row = {
                        "slot": slot,
                        "slot_start_utc": slot_start.isoformat(),
                        "slot_end_utc": slot_end.isoformat(),
                        "observation_time_utc": (
                            frame_times[slot] if slot < len(frame_times) else ""
                        ),
                        "observation_time_estimated": (
                            frame_time_estimated[slot]
                            if slot < len(frame_time_estimated) else product is None
                        ),
                        "frame_filename": f"frame_{slot:06d}.png",
                        "uvi_filename": product.get("filename", "") if product else "",
                        "uvi_begin_time": product.get("begin_time", "") if product else "",
                        "uvi_end_time": product.get("end_time", "") if product else "",
                        "uvi_item_version": product.get("item_version", "") if product else "",
                        "source_agency": source_agency,
                    }
                    writer.writerow(row)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def video_path(self, day: date, samples: int, fps: int) -> Path:
        """Return the MP4 video path for a day, samples, and fps."""
        return self.day_dir(day) / (
            f"smile_uvi_{day.strftime('%Y%m%d')}_"
            f"{samples}samples_{fps}fps.mp4"
        )

    def query_products(self, session, start, end) -> list:
        """Query the TAP service for UVI products in a time range."""
        start_text = start.strftime("%Y-%m-%dT%H:%M:%S")
        end_text = end.strftime("%Y-%m-%dT%H:%M:%S")

        query = f"""
            SELECT filepath, filename, begin_time, item_version
            FROM {TABLE}
            WHERE instrument_name = 'UVI'
              AND filename LIKE '%.png'
              AND begin_time >= {adql_string(start_text)}
              AND begin_time < {adql_string(end_text)}
            ORDER BY begin_time ASC, filename ASC
        """

        response = session.get(
            f"{BASE_URL}/tap/sync",
            params={
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "csv",
                "MAXREC": MAX_RECORDS,
                "QUERY": query,
            },
            timeout=(30, 180),
        )
        response.raise_for_status()

        reader = csv.DictReader(
            io.StringIO(response.text.lstrip("\ufeff"))
        )
        required = {
            "filepath", "filename", "begin_time", "item_version"
        }

        if not required.issubset(reader.fieldnames or []):
            raise RuntimeError(
                "Unexpected TAP response:\n" + response.text[:1500]
            )

        products = list(reader)
        if len(products) >= MAX_RECORDS:
            raise RuntimeError(
                "Possible TAP result truncation. Refine the query."
            )

        return products

    def select_samples(
        self, products, start, sample_count, prefix
    ) -> dict:
        """Select one product per time slot from the product list."""
        return select_samples(products, start, sample_count, prefix)

    def query_mag_products(self, session, start, end) -> list:
        """Query the TAP service for MAG products overlapping a range."""
        start_text = start.strftime("%Y-%m-%dT%H:%M:%S")
        end_text = end.strftime("%Y-%m-%dT%H:%M:%S")

        query = f"""
            SELECT
                filepath, filename, begin_time, end_time,
                processing_level_name, item_version, filesize
            FROM {MAG_TABLE}
            WHERE instrument_name = 'MAG'
              AND begin_time < {adql_string(end_text)}
              AND end_time > {adql_string(start_text)}
            ORDER BY begin_time ASC, filename ASC
        """

        response = session.get(
            f"{BASE_URL}/tap/sync",
            params={
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "csv",
                "MAXREC": MAX_RECORDS,
                "QUERY": query,
            },
            timeout=(30, 180),
        )
        response.raise_for_status()

        reader = csv.DictReader(
            io.StringIO(response.text.lstrip("\ufeff"))
        )
        required = {
            "filename", "filepath", "begin_time", "end_time",
            "processing_level_name",
        }

        if not required.issubset(reader.fieldnames or []):
            raise RuntimeError(
                "Unexpected MAG TAP response:\n" + response.text[:1500]
            )

        products = list(reader)
        if len(products) >= MAX_RECORDS:
            raise RuntimeError(
                "Possible MAG TAP result truncation. Refine the query."
            )

        return products

    @staticmethod
    def nssdc_product(record) -> dict:
        """Normalise an NSSDC quick-look record to the TAP field names."""
        file_path = (record.get("file_path") or "").lstrip("/")
        begin_text = record.get("data_time") or ""
        quick_type = (record.get("quick_type") or "").strip()

        end_text = begin_text
        try:
            begin = parse_timestamp(begin_text)
        except ValueError:
            begin = None
        if begin is not None:
            span = 24 if quick_type == "24H" else 2
            end_text = (
                begin + timedelta(hours=span)
            ).strftime("%Y-%m-%d %H:%M:%S")

        return {
            "filename": record.get("file_name") or "",
            "filepath": file_path,
            "begin_time": begin_text,
            "end_time": end_text,
            "item_version": record.get("file_version") or "",
            "processing_level_name": quick_type,
            "download_url": NSSDC_IMAGE_URL + file_path,
            "source": SOURCE_CNSA,
        }

    def query_nssdc_products(self, session, start, end,
                             instrument="UVI") -> list:
        """Query the NSSDC quick-look service for *instrument* products."""
        products = []
        offset = 0

        while True:
            response = session.post(
                NSSDC_LIST_URL,
                data={
                    "group": "5",
                    "limit": str(NSSDC_PAGE_LIMIT),
                    "start": str(offset),
                    "order": "data_time",
                    "type": "ASC",
                    "instrument": instrument,
                    "start_time": start.strftime("%Y-%m-%d %H:%M:%S"),
                    "end_time": end.strftime("%Y-%m-%d %H:%M:%S"),
                },
                timeout=(30, 180),
            )
            response.raise_for_status()

            try:
                payload = response.json()
            except ValueError as exc:
                raise RuntimeError(
                    "Unexpected NSSDC response:\n"
                    + response.text[:1500]
                ) from exc

            if not payload.get("success", True):
                raise RuntimeError(
                    f"NSSDC service error code "
                    f"{payload.get('errorCode')}"
                )

            page = payload.get("page") or {}
            records = page.get("records") or []
            products.extend(self.nssdc_product(r) for r in records)

            total = int(page.get("total") or 0)
            offset += len(records)
            if not records or offset >= total:
                break
            if len(products) >= MAX_RECORDS:
                raise RuntimeError(
                    "Possible NSSDC result truncation. Refine the query."
                )

        products.sort(key=lambda p: (p["begin_time"], p["filename"]))
        return products

    def query_nssdc_orbit_products(self, session, start, end) -> list:
        """Query NSSDC for measured GSE orbit CDF files in a UTC range."""
        return self._query_nssdc_auxiliary_products(
            session, start, end, "MOF", "MEAS-ORBIT"
        )

    def _query_nssdc_auxiliary_products(
        self, session, start, end, auxiliary_type, descriptor
    ) -> list:
        products = []
        offset = 0

        while True:
            response = session.post(
                NSSDC_AUXILIARY_LIST_URL,
                data={
                    "aux_type": auxiliary_type,
                    "limit": str(NSSDC_PAGE_LIMIT),
                    "start": str(offset),
                    "order": "data_time",
                    "type": "DESC",
                    "start_time": start.strftime("%Y-%m-%d %H:%M:%S"),
                    "end_time": end.strftime("%Y-%m-%d %H:%M:%S"),
                },
                timeout=(30, 180),
            )
            response.raise_for_status()

            try:
                payload = response.json()
            except ValueError as exc:
                raise RuntimeError(
                    f"Unexpected NSSDC {descriptor} response:\n"
                    + response.text[:1500]
                ) from exc

            if not payload.get("success", True):
                raise RuntimeError(
                    f"NSSDC {descriptor} service error code "
                    f"{payload.get('errorCode')}"
                )

            page = payload.get("page") or {}
            records = page.get("records") or []
            products.extend(
                {
                    "product_class": record.get("product_class", ""),
                    "data_time": record.get("data_time", ""),
                    "file_path": record.get("file_path", ""),
                    "filename": record.get("file_name", ""),
                    "file_version": record.get("file_version", ""),
                    "tsy_id": record.get("tsy_id"),
                }
                for record in records
                if (record.get("product_class") or "").upper()
                == descriptor
            )

            total = int(page.get("total") or 0)
            offset += len(records)
            if not records or offset >= total:
                break
            if offset >= MAX_RECORDS:
                raise RuntimeError(
                    f"Possible NSSDC {descriptor} result truncation. "
                    "Refine the query."
                )

        return products

    def select_mag_products(
        self, mag_products, start, sample_count
    ) -> dict:
        """Map every time slot to the MAG products covering it.

        A MAG product usually spans many slots, so a slot may receive
        several products and a product may appear in many slots.
        """
        selected = {}
        slot_seconds = DAY_SECONDS / sample_count

        for product in mag_products:
            try:
                begin = parse_timestamp(product["begin_time"])
                end = parse_timestamp(product["end_time"])
            except ValueError:
                continue

            first_slot = int((begin - start).total_seconds() // slot_seconds)
            # A product ending exactly on a slot boundary does not
            # cover the next slot.
            last_slot = int(
                -(-(end - start).total_seconds() // slot_seconds)
            ) - 1
            first_slot = max(0, min(first_slot, sample_count - 1))
            last_slot = max(0, min(last_slot, sample_count - 1))

            for slot in range(first_slot, last_slot + 1):
                selected.setdefault(slot, []).append(product)

        for products in selected.values():
            products.sort(key=lambda p: p["begin_time"])

        return selected

    @staticmethod
    def product_version(product):
        """Numeric item version of a product; an unknown version is lowest.

        ``item_version`` arrives as text such as ``V02``, so the first run
        of digits is compared numerically: ``V10`` ranks above ``V09``,
        which a plain text comparison would get wrong.
        """
        digits = ""
        for char in str(product.get("item_version", "")).strip():
            if char.isdigit():
                digits += char
            elif digits:
                break
        return int(digits) if digits else -1

    def check_mag_window(
        self, product, image_path=None, reader=mag_reading_cached,
    ):
        """Compare the window assumed for a MAG product with what it prints.

        The assumed window is the product begin_time and end_time (for an
        NSSDC product a span rule, see nssdc_product).  It is compared with
        the window in a two-hour file name and, when *image_path* is given,
        with the window printed on the plot.  The result only reports: it
        never changes the product times or the download, and an unreadable
        image or a missing OCR package gives the state ``unknown``.
        """
        try:
            begin = parse_timestamp(product["begin_time"])
            end = parse_timestamp(product["end_time"])
        except (KeyError, ValueError):
            return None
        reading = None
        read_error = None
        if image_path is not None:
            try:
                reading = reader(image_path)
            except Exception as error:
                read_error = str(error) or type(error).__name__
        return compare_mag_window(
            begin, end, reading, product.get("filename") or "",
            read_error=read_error,
        )

    def check_mag_annotations(self, image_path, reader=mag_reading_cached):
        """Cross-check the hour labels and group the y labels of a MAG plot.

        Returns ``(axis_check, y_labels)``: the hour labels compared with the
        gridline columns, and the y-axis labels grouped by panel band.  Both
        only report.  The gridline calibration, the image and the plotted
        numbers are never changed, and either result is ``None`` when the plot
        or its text cannot be read.
        """
        try:
            reading = reader(image_path)
            with Image.open(image_path) as image:
                array = np.asarray(image.convert("RGB"))
        except Exception:
            return None, None
        axis_check = check_hour_axis(
            reading.hour_labels, gridline_columns(array),
            MAG_AXIS_HOURS_PER_TICK,
        )
        y_labels = group_y_labels(reading, panel_bands(array))
        return axis_check, y_labels

    def mag_window_mismatches(self, mag_products):
        """Return (filename, detail) for products whose name disagrees."""
        found = []
        for product in mag_products:
            window = self.check_mag_window(product)
            if window is not None and window.state == WINDOW_MISMATCH:
                found.append((product.get("filename", ""), window.detail))
        return found

    def pick_mag_daily_product(self, mag_products):
        """Return the MAG product with the widest window (full-day plot).

        This is the only MAG image downloaded for the video: one 24 h
        quick-look per day, with a cursor advancing over it.

        Equal spans are broken deterministically: highest version, then
        the latest window start, then the filename. Without that the
        choice depends on the order the server happened to return.
        """
        best = None
        best_rank = None

        for product in mag_products:
            try:
                begin = parse_timestamp(product["begin_time"])
                end = parse_timestamp(product["end_time"])
            except (ValueError, KeyError):
                continue
            span = (end - begin).total_seconds()
            if span <= 0:
                continue
            rank = (
                span,
                self.product_version(product),
                begin.timestamp(),
                product.get("filename", ""),
            )
            if best_rank is None or rank > best_rank:
                best, best_rank = product, rank

        return best

    @staticmethod
    def mag_cursor_fraction(product, slot_start, slot_end):
        """Where the slot sits along *product*'s window, as 0..1."""
        if product is None:
            return None
        try:
            begin = parse_timestamp(product["begin_time"])
            end = parse_timestamp(product["end_time"])
        except (ValueError, KeyError):
            return None

        span = (end - begin).total_seconds()
        if span <= 0:
            return None
        middle = slot_start + (slot_end - slot_start) / 2
        fraction = (middle - begin).total_seconds() / span
        return min(1.0, max(0.0, fraction))

    def download_product(
        self, session, product, originals_dir
    ) -> Path:
        """Download a single product, using cache if valid."""
        filename = product["filename"]
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ":" in filename
            or filename in {".", ".."}
        ):
            raise RuntimeError(f"Unexpected filename: {filename!r}")

        destination = originals_dir / filename
        if valid_png(destination):
            return destination

        query = f"""
            SELECT filepath, filename
            FROM {TABLE}
            WHERE filepath = {adql_string(product["filepath"])}
              AND filename = {adql_string(filename)}
        """

        direct_url = product.get("download_url")
        if direct_url:
            url, params = direct_url, None
        else:
            url = f"{BASE_URL}/data"
            params = {"retrieval_type": "PRODUCT", "QUERY": query}

        temporary = destination.with_name(destination.name + ".part")

        try:
            with session.get(
                url,
                params=params,
                stream=True,
                timeout=(30, 300),
            ) as response:
                response.raise_for_status()
                chunks = response.iter_content(
                    chunk_size=1024 * 1024
                )

                first_bytes = b""
                while len(first_bytes) < len(PNG_SIGNATURE):
                    chunk = next(chunks, b"")
                    if not chunk:
                        break
                    first_bytes += chunk

                if not first_bytes.startswith(PNG_SIGNATURE):
                    raise RuntimeError(
                        f"Expected a PNG for {filename}.\n"
                        f"Content-Type: "
                        f"{response.headers.get('Content-Type')}\n"
                        f"First bytes: {first_bytes[:120]!r}"
                    )

                with temporary.open("wb") as output:
                    output.write(first_bytes)
                    for chunk in chunks:
                        if chunk:
                            output.write(chunk)

            if not valid_png(temporary):
                raise RuntimeError(f"Invalid PNG: {filename}")

            temporary.replace(destination)
            return destination

        finally:
            temporary.unlink(missing_ok=True)

    def render_frame(
        self,
        source,
        destination,
        slot_start,
        slot_end,
        product,
        layout,
        mag_products=None,
        mag_product=None,
        mag_image=None,
        cursor_fraction=None,
    ) -> None:
        """Render a frame: UVI image and MAG plot stacked, no overlay."""
        width = layout["width"]
        uvi_height = layout["uvi_height"]
        mag_top = uvi_height + FRAME_GAP
        size = (width, layout["height"])
        frame = Image.new("RGB", size, "black")

        if source is not None:
            with Image.open(source) as original:
                rgba = original.convert("RGBA")
                background = Image.new(
                    "RGBA", rgba.size, "black"
                )
                background.alpha_composite(rgba)

                fitted = ImageOps.contain(
                    background.convert("RGB"),
                    (width, uvi_height),
                    Image.Resampling.LANCZOS,
                )

            frame.paste(
                fitted,
                (
                    (width - fitted.width) // 2,
                    (uvi_height - fitted.height) // 2,
                ),
            )

        draw = ImageDraw.Draw(frame)

        if source is None:
            draw.text(
                (width // 2, uvi_height // 2),
                "NO DATA",
                fill="white",
                font=get_font(44),
                anchor="mm",
            )

        self._draw_mag_info(
            frame, draw, width, mag_top, layout["mag_height"],
            mag_products or [], mag_product, mag_image,
            cursor_fraction,
        )

        temporary = destination.with_name(
            destination.name + ".part"
        )
        try:
            frame.save(
                temporary, format="PNG", compress_level=1
            )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    def _draw_mag_info(self, frame, draw, width, mag_top, mag_height,
                       mag_products, mag_product=None, mag_image=None,
                       cursor_fraction=None) -> None:
        """Draw the MAG plot at video width with the calibrated cursor."""
        thumb_y = mag_top
        thumb_h = mag_height

        if not mag_products:
            draw.text(
                (width // 2, thumb_y + thumb_h // 2),
                "No MAG data",
                fill=(255, 200, 120),
                font=get_font(22),
                anchor="mm",
            )
            return

        chosen = mag_product or mag_products[0]
        begin = end = None
        try:
            begin = parse_timestamp(chosen["begin_time"])
            end = parse_timestamp(chosen["end_time"])
        except (ValueError, KeyError):
            pass
        span_seconds = (
            (end - begin).total_seconds()
            if begin is not None and end is not None else 0.0
        )

        if mag_image is None or not valid_png(mag_image):
            draw.text(
                (width // 2, thumb_y + thumb_h // 2),
                "MAG image unavailable",
                fill=(255, 200, 120),
                font=get_font(18),
                anchor="mm",
            )
            return

        calibration = mag_axis_calibration_cached(mag_image)

        with Image.open(mag_image) as image:
            rgb = image.convert("RGB")

        thumbnail = ImageOps.contain(
            rgb, (width, thumb_h), Image.Resampling.LANCZOS,
        )
        box_x = (width - thumbnail.width) // 2
        box_y = thumb_y + (thumb_h - thumbnail.height) // 2
        frame.paste(thumbnail, (box_x, box_y))
        scale = thumbnail.width / max(1, rgb.width)

        pixel_span = max(1, calibration["right"] - calibration["left"])

        # Mark the calibrated hour gridlines so the axis can be checked.
        if calibration["ticks"] >= 3:
            for index in range(calibration["ticks"]):
                column = (
                    calibration["left"]
                    + index * pixel_span / (calibration["ticks"] - 1)
                )
                tick_x = int(box_x + column * scale)
                draw.line(
                    [(tick_x, box_y + 2), (tick_x, box_y + 10)],
                    fill=(255, 235, 0), width=2,
                )

        if cursor_fraction is None or span_seconds <= 0:
            return

        cursor_column = calibration["left"] + cursor_fraction * pixel_span
        cursor_x = int(box_x + cursor_column * scale)
        draw.line(
            [(cursor_x, box_y + 2), (cursor_x, box_y + thumbnail.height - 2)],
            fill=(255, 235, 0), width=3,
        )
        draw.polygon(
            [
                (cursor_x - 7, box_y + 2),
                (cursor_x + 7, box_y + 2),
                (cursor_x, box_y + 13),
            ],
            fill=(255, 235, 0),
        )

    def create_video(
        self, frames_dir, destination, sample_count, fps
    ) -> None:
        """Create an MP4 video from rendered frames using OpenCV."""
        temporary = destination.with_name(
            destination.stem + ".part.mp4"
        )
        writer = None

        try:
            first_frame_path = frames_dir / "frame_000000.png"
            if not first_frame_path.is_file():
                raise RuntimeError(
                    f"First frame not found: {first_frame_path}"
                )

            first_frame = cv2.imread(str(first_frame_path))
            if first_frame is None:
                raise RuntimeError(
                    f"Could not read first frame: {first_frame_path}"
                )

            height, width = first_frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(temporary), fourcc, float(fps),
                (width, height),
            )

            if not writer.isOpened():
                raise RuntimeError(
                    "OpenCV VideoWriter failed to open output."
                )

            for i in range(sample_count):
                frame_path = frames_dir / f"frame_{i:06d}.png"
                frame = cv2.imread(str(frame_path))
                if frame is None:
                    raise RuntimeError(
                        f"Could not read frame: {frame_path}"
                    )
                writer.write(frame)

            # Release the writer before renaming (Windows file lock).
            writer.release()
            writer = None

            if (
                not temporary.is_file()
                or temporary.stat().st_size == 0
            ):
                raise RuntimeError(
                    "OpenCV did not create a valid output file."
                )

            temporary.replace(destination)

            # Keep the frame layout and orbit track beside the video.
            meta = frames_dir / FRAME_META_FILENAME
            if meta.is_file():
                with meta.open(encoding="utf-8") as handle:
                    video_meta = json.load(handle)
                orbit_meta = frames_dir / "orbit.json"
                if orbit_meta.is_file():
                    with orbit_meta.open(encoding="utf-8") as handle:
                        video_meta["orbit"] = json.load(handle)
                attitude_meta = frames_dir / "attitude.json"
                if attitude_meta.is_file():
                    with attitude_meta.open(encoding="utf-8") as handle:
                        video_meta["attitude"] = json.load(handle)
                sidecar = destination.with_suffix(".json")
                sidecar_part = sidecar.with_name(
                    sidecar.name + ".part"
                )
                try:
                    with sidecar_part.open("w", encoding="utf-8") as handle:
                        json.dump(video_meta, handle)
                    sidecar_part.replace(sidecar)
                finally:
                    sidecar_part.unlink(missing_ok=True)
        finally:
            if writer is not None:
                writer.release()
            temporary.unlink(missing_ok=True)

    def query_orbit_products(self, session, start, end) -> list:
        """Query ESA for GSE OEM orbit files spanning a UTC day."""
        return self._query_esa_auxiliary_products(
            session, start, end, ("PRED-ORBIT-GSE", "PRED-ORBIT-LT-GSE")
        )

    def query_attitude_products(self, session, start, end, source) -> list:
        if source == SOURCE_CNSA:
            return self._query_nssdc_auxiliary_products(
                session, start, end, "MAF", "MEAS-ATT"
            )
        return self._query_esa_auxiliary_products(
            session, start, end, ("MEAS-ATT",)
        )

    def _query_esa_auxiliary_products(self, session, start, end, descriptors):
        start_text = start.strftime("%Y-%m-%dT%H:%M:%S")
        end_text = end.strftime("%Y-%m-%dT%H:%M:%S")
        descriptor_list = ", ".join(adql_string(value) for value in descriptors)
        query = f"""
            SELECT filepath, filename, begin_time, end_time,
                   descriptor, item_version
            FROM smile.v_data_file_latest
            WHERE data_item_type = 'AUXILIARY'
              AND descriptor IN ({descriptor_list})
              AND begin_time < {adql_string(end_text)}
              AND end_time >= {adql_string(start_text)}
            ORDER BY begin_time DESC, filename ASC
        """
        response = session.get(
            f"{BASE_URL}/tap/sync",
            params={
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "csv",
                "MAXREC": 1000,
                "QUERY": query,
            },
            timeout=(30, 180),
        )
        response.raise_for_status()
        reader = csv.DictReader(
            io.StringIO(response.text.lstrip("\ufeff"))
        )
        required = {
            "filepath", "filename", "begin_time", "end_time",
            "descriptor",
        }
        if not required.issubset(reader.fieldnames or []):
            raise RuntimeError(
                "Unexpected auxiliary TAP response:\n" + response.text[:1500]
            )
        return list(reader)

    def download_orbit_product(self, session, product, day: date) -> Path:
        """Download and cache a single OEM orbit file for *day*."""
        filename = product["filename"]
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ":" in filename
            or filename in {".", ".."}
        ):
            raise RuntimeError(f"Unexpected orbit filename: {filename!r}")

        orbit_dir = self.day_dir(day) / "orbit"
        orbit_dir.mkdir(parents=True, exist_ok=True)
        destination = orbit_dir / filename
        if destination.is_file():
            with destination.open("rb") as handle:
                cached_header = handle.read(64).lstrip(
                    b"\xef\xbb\xbf \t\r\n"
                )
            if cached_header.startswith(b"CCSDS_OEM_VERS"):
                return destination
            raise RuntimeError(
                f"Cached orbit file is not a valid OEM file: {filename}"
            )

        query = f"""
            SELECT filepath, filename
            FROM smile.v_data_file
            WHERE filepath = {adql_string(product["filepath"])}
              AND filename = {adql_string(filename)}
        """
        temporary = destination.with_name(destination.name + ".part")
        try:
            with session.get(
                f"{BASE_URL}/data",
                params={"retrieval_type": "PRODUCT", "QUERY": query},
                stream=True,
                timeout=(30, 300),
            ) as response:
                response.raise_for_status()
                with temporary.open("wb") as output:
                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):
                        if chunk:
                            output.write(chunk)
            with temporary.open("rb") as handle:
                header = handle.read(64).lstrip(b"\xef\xbb\xbf \t\r\n")
            if not header.startswith(b"CCSDS_OEM_VERS"):
                raise RuntimeError(
                    f"ESA returned an invalid OEM file: {filename}"
                )
            temporary.replace(destination)
            return destination
        finally:
            temporary.unlink(missing_ok=True)

    def download_nssdc_orbit_product(
        self, session, product, day: date
    ) -> Path:
        """Download and cache a single NSSDC measured-orbit CDF file."""
        return self._download_cdf_auxiliary_product(
            session, product, day, SOURCE_CNSA, "orbit", parse_nssdc_orbit_cdf
        )

    def download_attitude_product(self, session, product, day, source) -> Path:
        return self._download_cdf_auxiliary_product(
            session, product, day, source, "attitude", parse_attitude_cdf
        )

    def _download_cdf_auxiliary_product(
        self, session, product, day, source, kind, parser
    ) -> Path:
        filename = product["filename"]
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ":" in filename
            or filename in {".", ".."}
        ):
            raise RuntimeError(f"Unexpected {kind} filename: {filename!r}")
        if source == SOURCE_CNSA and not product.get("tsy_id"):
            raise RuntimeError(
                f"NSSDC {kind} product has no download ID: {filename}"
            )

        auxiliary_dir = self.day_dir(day) / kind
        auxiliary_dir.mkdir(parents=True, exist_ok=True)
        destination = auxiliary_dir / filename
        if destination.is_file():
            parser(destination, day)
            return destination

        if source == SOURCE_CNSA:
            url = NSSDC_AUXILIARY_DOWNLOAD_URL
            params = {"tsy_id": product["tsy_id"]}
        else:
            url = f"{BASE_URL}/data"
            query = f"""
                SELECT filepath, filename FROM smile.v_data_file
                WHERE filepath = {adql_string(product["filepath"])}
                  AND filename = {adql_string(filename)}
            """
            params = {"retrieval_type": "PRODUCT", "QUERY": query}
        temporary = destination.with_name(destination.name + ".part")
        try:
            with session.get(
                url,
                params=params,
                stream=True,
                timeout=(30, 300),
            ) as response:
                response.raise_for_status()
                with temporary.open("wb") as output:
                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):
                        if chunk:
                            output.write(chunk)
            parser(temporary, day)
            temporary.replace(destination)
            return destination
        finally:
            temporary.unlink(missing_ok=True)

    def get_cached_files(self, day: date, samples: int) -> list:
        """Return list of valid PNGs already in originals/ for this day."""
        odir = self.originals_dir(day)
        if not odir.is_dir():
            return []
        return [p for p in sorted(odir.glob("*.png")) if valid_png(p)]

    def get_telemetry(self, products: list) -> list:
        """Extract telemetry rows from the product list."""
        return [
            {
                "time": p["begin_time"],
                "file": p["filename"],
                "version": p.get("item_version", ""),
            }
            for p in products
        ]


class SourceStatusWidget(ttk.Frame):
    """Traffic light + source radio for one SMILE data archive."""

    COLORS = {
        "ok": ("#1b5e20", "#4caf50"),
        "down": ("#7f1d1d", "#e53935"),
        "moved": ("#7f1d1d", "#e53935"),
        "checking": ("#5d4c00", "#fbc02d"),
        "unknown": ("#37474f", "#90a4ae"),
    }

    STATE_WORDS = {
        "ok": "OK",
        "down": "DOWN",
        "moved": "ROUTES CHANGED",
        "checking": "checking...",
        "unknown": "unknown",
    }

    def __init__(self, parent, title, link_url, probe, source_key,
                 var_source):
        """Build radio, bulb, labels, link, check button, and mode menu."""
        super().__init__(parent)
        self._title = title
        self._link_url = link_url
        self._probe = probe
        self._state = "unknown"
        self._detail = ""
        self._probing = False
        self._mode = DEFAULT_MODE
        self._after_id = None

        self.var_source_radio = ttk.Radiobutton(
            self, text=title, variable=var_source, value=source_key,
        )
        self.var_source_radio.pack(side=tk.LEFT, padx=(4, 6))

        self.canvas = tk.Canvas(
            self, width=24, height=24, highlightthickness=0,
        )
        self.canvas.pack(side=tk.LEFT, padx=(0, 6))
        self._bulb = self.canvas.create_oval(
            3, 3, 21, 21, fill="#90a4ae", outline="#37474f", width=2,
        )

        text_frame = ttk.Frame(self)
        text_frame.pack(side=tk.LEFT)
        self.var_state = tk.StringVar(value=self._state_text())
        self.var_detail = tk.StringVar(value="")
        ttk.Label(
            text_frame, textvariable=self.var_state,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor=tk.W)

        # Clickable link to the archive being monitored.
        self.link = tk.Label(
            text_frame,
            text=link_url,
            foreground="#1565c0",
            font=("Segoe UI", 8, "underline"),
            cursor="hand2",
        )
        self.link.pack(anchor=tk.W)
        self.link.bind(
            "<Button-1>",
            lambda _e: webbrowser.open(self._link_url),
        )
        ttk.Label(
            text_frame, textvariable=self.var_detail,
            font=("Segoe UI", 8),
        ).pack(anchor=tk.W)

        button_frame = ttk.Frame(self)
        button_frame.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(
            button_frame, text="Check", width=7,
            command=self.check,
        ).pack(side=tk.LEFT)
        self.var_mode = tk.StringVar(value=MODE_LABELS[self._mode])
        self.mode_menu = tk.Menu(
            self, tearoff=0, postcommand=self._post_menu,
        )
        for mode in (MODE_MANUAL, MODE_60S):
            self.mode_menu.add_radiobutton(
                label=MODE_LABELS[mode], value=mode,
                variable=self.var_mode,
                command=lambda m=mode: self.set_mode(m),
            )
        self.mode_button = ttk.Menubutton(
            button_frame, textvariable=self.var_mode,
            width=11, menu=self.mode_menu,
        )
        self.mode_button.pack(side=tk.LEFT, padx=(4, 0))

        self.bind("<Destroy>", self._on_destroy)

    def set_mode(self, mode):
        """Switch between manual checks and the timed auto-check."""
        self._mode = mode
        try:
            self.var_mode.set(MODE_LABELS.get(mode, mode))
        except tk.TclError:
            pass
        if MODE_INTERVALS_MS.get(mode) is None:
            self._cancel_timer()
        else:
            self.check()

    def _post_menu(self):
        """Keep the radio selection in sync with the current mode."""
        self.var_mode.set(MODE_LABELS.get(self._mode, self._mode))

    def _on_destroy(self, _event):
        """Stop the automatic refresh timer when the widget is gone."""
        self._cancel_timer()

    def _state_text(self):
        """Return the bold status line for the current state."""
        word = self.STATE_WORDS.get(self._state, self._state)
        return f"{self._title}: {word}"

    def set_state(self, state, detail=""):
        """Paint the bulb and refresh the labels (main thread only)."""
        self._state = state
        self._detail = detail
        outline, fill = self.COLORS.get(state, self.COLORS["unknown"])
        try:
            self.canvas.itemconfigure(
                self._bulb, fill=fill, outline=outline,
            )
            self.var_state.set(self._state_text())
            self.var_detail.set(detail)
        except tk.TclError:
            pass

    def check(self):
        """Probe this archive in a background thread."""
        if self._probing:
            return
        self._probing = True
        self.set_state("checking", "")
        threading.Thread(
            target=self._worker, daemon=True,
        ).start()

    def _worker(self):
        """Probe the service and apply the result on the UI thread."""
        try:
            state, detail = self._probe()
        except Exception as exc:  # noqa: BLE001 - keep UI alive
            state, detail = "down", f"{type(exc).__name__}: {exc}"
        self._probing = False
        try:
            self.after(0, self._apply, state, detail)
        except tk.TclError:
            return
        self.schedule_refresh()

    def _apply(self, state, detail):
        """Apply a probe result on the UI thread."""
        self.set_state(state, detail)

    def _cancel_timer(self):
        """Cancel any pending automatic probe."""
        if getattr(self, "_after_id", None):
            try:
                self.after_cancel(self._after_id)
            except (tk.TclError, ValueError):
                pass
        self._after_id = None

    def schedule_refresh(self, delay=None):
        """Queue the next automatic probe according to the mode."""
        self._cancel_timer()
        if delay is None:
            delay = MODE_INTERVALS_MS.get(self._mode)
        if delay is None:
            return
        try:
            self._after_id = self.after(delay, self.check)
        except tk.TclError:
            self._after_id = None


class VideoPlayerWidget(ttk.Frame):
    """Plays an MP4 file using OpenCV on a tkinter Canvas."""

    def __init__(self, parent, width=640, height=480):
        """Build the two canvases, seek bar, and transport controls.

        Everything lives inside one bordered box that adapts to the window:
        the UVI image and the MAG plot keep their proportions inside it and
        are always fully visible, never cropped.
        """
        super().__init__(parent)
        self._cap = None
        self._playing = False
        self._after_id = None
        self._width = width
        self._height = height
        self._photos = []
        self._last_frame = None
        self._split = 0
        self._video_path = None
        self._total_frames = 0
        self._frame_index = 0
        self._orbit_track = None
        self.on_orbit_loaded = None
        self.on_frame = None
        self.on_captions_loaded = None
        self._caption_summaries = []
        self._caption_states = []
        self._updating_seek = False

        self.stage = tk.Frame(
            self, bg="black", relief=tk.SUNKEN, borderwidth=1,
        )
        self.stage.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        self.video_canvas = tk.Canvas(
            self.stage, width=width, height=height,
            bg="black", highlightthickness=0,
        )
        self.video_canvas.pack(anchor=tk.N)

        # Controls between the two images
        self.controls = ttk.Frame(self.stage)
        self.controls.pack(fill=tk.X, pady=(4, 4))

        seek_frame = ttk.Frame(self.controls)
        seek_frame.pack(fill=tk.X)
        self.seek_bar = ttk.Scale(
            seek_frame, from_=0, to=100,
            orient=tk.HORIZONTAL,
            command=self._on_seek,
        )
        self.seek_bar.pack(fill=tk.X, padx=4)
        self.seek_bar.set(0)

        btn_frame = ttk.Frame(self.controls)
        btn_frame.pack(fill=tk.X, pady=(2, 0))
        self.btn_stop = ttk.Button(
            btn_frame, text="Stop",
            command=self.stop_playback,
        )
        self.btn_stop.pack(side=tk.LEFT, padx=2)
        self.btn_play = ttk.Button(
            btn_frame, text="Play",
            command=self.toggle_play,
        )
        self.btn_play.pack(side=tk.LEFT, padx=2)
        self.btn_rewind = ttk.Button(
            btn_frame, text="|<",
            command=lambda: self.skip_frames(-5),
        )
        self.btn_rewind.pack(side=tk.LEFT, padx=2)
        self.btn_forward = ttk.Button(
            btn_frame, text=">|",
            command=lambda: self.skip_frames(5),
        )
        self.btn_forward.pack(side=tk.LEFT, padx=2)

        self.mag_canvas = tk.Canvas(
            self.stage, width=width, height=height,
            bg="black", highlightthickness=0,
        )
        self.mag_canvas.pack(anchor=tk.N)

        self.stage.bind("<Configure>", self._on_stage_configure)

    def _on_stage_configure(self, event):
        """Remember the box size and rescale the current frame into it."""
        self._width = max(1, event.width)
        self._height = max(1, event.height)
        self._redraw()

    def _redraw(self):
        """Repaint the last frame at the current width."""
        if getattr(self, "_last_frame", None) is None:
            return
        self._show_frame(self._last_frame, self._frame_index)

    def _load_frame_split(self, path: Path):
        """Read the video layout and its optional orbit track."""
        self._split = 0
        self._orbit_track = None
        self._caption_summaries = []
        self._caption_states = []
        sidecar = path.with_suffix(".json")
        if not sidecar.is_file():
            return
        try:
            with open(sidecar, encoding="utf-8") as handle:
                meta = json.load(handle)
            self._split = int(meta["split"])
            self._orbit_track = meta.get("orbit")
            if meta.get("date"):
                self._orbit_track = dict(self._orbit_track or {"points": []})
                self._orbit_track["date"] = meta["date"]
                self._orbit_track["frame_times"] = meta.get("frame_times")
                self._orbit_track["frame_time_estimated"] = meta.get("frame_time_estimated")
            if self._orbit_track is not None:
                self._orbit_track["attitude"] = meta.get("attitude")
                self._orbit_track["attitude_status"] = meta.get(
                    "attitude_status", "Attitude: regenerate video to load"
                )
                self._orbit_track["source_agency"] = meta.get(
                    "source_agency", self._orbit_track.get("source_agency", "ESA")
                )
                self._orbit_track["camera_model"] = meta.get("camera_model")
                self._orbit_track["camera_status"] = meta.get(
                    "camera_status", "Camera estimate: Download and Create Video again to fit."
                )
            self._caption_summaries = meta.get("captions") or []
            self._caption_states = meta.get("caption_agreement") or []
            notify = getattr(self, "on_captions_loaded", None)
            if notify is not None:
                notify(self._caption_summaries, self._caption_states)
        except (OSError, ValueError, KeyError, TypeError):
            self._split = 0
            self._orbit_track = None

    def _show_frame(self, frame_rgb, frame_index=None):
        """Fit *frame_rgb* into the stage, split into UVI and MAG canvases.

        Both parts share one scale, so their proportions are kept and the
        whole pair always fits inside the box; the box is what adapts to the
        window.
        """
        if frame_index is not None:
            self._frame_index = max(0, int(frame_index))
        self._last_frame = frame_rgb
        image = Image.fromarray(frame_rgb)

        split = self._split
        if split <= 0 or split >= image.height:
            split = image.height // 2

        self.update_idletasks()
        controls = self.controls.winfo_height() or 60
        available_width = max(50, self._width - 4)
        available_height = max(80, self._height - controls - 12)

        scale = min(
            available_width / image.width,
            available_height / image.height,
        )
        width = max(1, int(round(image.width * scale)))

        parts = (
            (self.video_canvas, image.crop((0, 0, image.width, split))),
            (self.mag_canvas, image.crop((0, split, image.width, image.height))),
        )
        photos = []
        for canvas, part in parts:
            height = max(1, int(round(part.height * scale)))
            fitted = part.resize((width, height), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(fitted)
            photos.append(photo)
            canvas.delete("all")
            canvas.config(width=width, height=height)
            canvas.create_image(width // 2, 0, image=photo, anchor=tk.N)
        self._photos = photos
        if self.on_frame is not None:
            uvi_end = split
            if self._split > 0:
                uvi_end = max(1, min(image.height, self._split - FRAME_GAP))
            uvi = np.asarray(image.crop((0, 0, image.width, uvi_end)))
            self.on_frame(uvi, self._frame_index, self._total_frames)

    def load_video(self, path: Path):
        """Load an MP4 file. Must be called from the main thread."""
        self.stop()
        if not path.is_file():
            return
        self._cap = cv2.VideoCapture(str(path))
        self._video_path = path
        if not self._cap.isOpened():
            self._cap = None
            self._video_path = None
            return
        frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._total_frames = frames
        self._load_frame_split(path)
        if self.on_orbit_loaded is not None:
            self.on_orbit_loaded(self._orbit_track)
        self.seek_bar.config(from_=0, to=max(frames - 1, 1))
        self._set_seek(0)
        self._read_first_frame()

    def toggle_play(self):
        """Toggle play/pause of the loaded video."""
        if self._video_path is None:
            return
        if self._playing:
            self.stop_playback()
        else:
            if self._cap is None:
                self._cap = cv2.VideoCapture(
                    str(self._video_path)
                )
                if not self._cap.isOpened():
                    self._cap = None
                    return
            current = int(
                self._cap.get(cv2.CAP_PROP_POS_FRAMES)
            )
            total = int(
                self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )
            if current >= total - 1:
                self._cap.set(
                    cv2.CAP_PROP_POS_FRAMES, 0
                )
            self._playing = True
            self.btn_play.config(text="Pause")
            self._tick()

    def stop(self):
        """Stop playback and release the video capture."""
        self._playing = False
        if self._after_id:
            self.after_cancel(self._after_id)
            self._after_id = None
        if self._cap:
            self._cap.release()
            self._cap = None
        self._video_path = None
        self._total_frames = 0
        self._frame_index = 0
        self._orbit_track = None
        if self.on_orbit_loaded is not None:
            self.on_orbit_loaded(None)
        self.btn_play.config(text="Play")
        for canvas in (self.video_canvas, self.mag_canvas):
            canvas.delete("all")
        self._photos = []
        self._last_frame = None
        self._split = 0

    def _read_first_frame(self):
        """Show frame 0 right after loading the video."""
        if self._cap is None:
            return
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = self._cap.read()
        if not ret:
            return
        self._show_frame(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 0
        )

    def stop_playback(self):
        """Stop the playback loop but keep the current frame visible."""
        self._playing = False
        if self._after_id:
            self.after_cancel(self._after_id)
            self._after_id = None
        self.btn_play.config(text="Play")

    def skip_frames(self, n: int):
        """Skip forward or backward by n frames."""
        if self._cap is None or self._video_path is None:
            return
        self._playing = False
        if self._after_id:
            self.after_cancel(self._after_id)
            self._after_id = None
        current = int(
            self._cap.get(cv2.CAP_PROP_POS_FRAMES)
        )
        total = int(
            self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )
        target = max(0, min(total - 1, current + n))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ret, frame = self._cap.read()
        if not ret:
            return
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._show_frame(frame, target)
        self._set_seek(target)

    def _on_seek(self, value):
        """Seek to the frame indicated by the slider."""
        if (
            self._updating_seek
            or self._cap is None
            or self._total_frames == 0
        ):
            return
        target = int(float(value))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ret, frame = self._cap.read()
        if not ret:
            return
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._show_frame(frame, target)

    def _tick(self):
        """Advance one frame and schedule the next tick."""
        if not self._playing or self._cap is None:
            return
        ret, frame = self._cap.read()
        if not ret:
            self.stop_playback()
            return
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pos = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))
        self._show_frame(frame, max(0, pos - 1))
        self._set_seek(pos)
        delay = int(
            1000 / max(self._cap.get(cv2.CAP_PROP_FPS), 1)
        )
        self.update_idletasks()
        self._after_id = self.after(delay, self._tick)

    def _set_seek(self, value):
        self._updating_seek = True
        try:
            self.seek_bar.set(value)
        finally:
            self._updating_seek = False


class OrbitGlobeWidget(ttk.Frame):
    """Display the Earth texture and the satellite's synchronized orbit."""

    def __init__(self, parent):
        super().__init__(parent, padding=4)
        self._track = None
        self._uvi_frame = None
        self._frame_index = 0
        self._frame_count = 0
        self._caption_summaries = []
        self._caption_states = []
        self._photo = None
        self._follow_satellite = tk.BooleanVar(value=False)
        self._experimental_projection = tk.BooleanVar(value=False)
        view_controls = ttk.Frame(self)
        view_controls.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(view_controls, text="Aurora view").pack(side=tk.LEFT)
        ttk.Checkbutton(
            view_controls,
            text="Follow satellite",
            variable=self._follow_satellite,
            command=self._redraw,
        ).pack(side=tk.RIGHT)
        ttk.Checkbutton(
            self, text="Experimental projection (unvalidated)",
            variable=self._experimental_projection, command=self._redraw,
        ).pack(fill=tk.X, pady=(0, 4))
        caption_frame = ttk.Frame(self)
        caption_frame.pack(fill=tk.X, pady=(0, 4))
        self.caption_canvas = tk.Canvas(
            caption_frame, width=24, height=24, highlightthickness=0,
        )
        self.caption_canvas.pack(side=tk.LEFT)
        self._caption_bulb = self.caption_canvas.create_oval(
            3, 3, 21, 21,
            outline=BULB_OUTLINES[STATE_UNKNOWN],
            fill=BULB_COLOURS[STATE_UNKNOWN],
        )
        self.caption_word = ttk.Label(
            caption_frame,
            text="CAPTION",
            font=tkfont.Font(weight=tkfont.BOLD),
        )
        self.caption_word.pack(side=tk.LEFT, padx=(6, 0))
        self.caption_detail = ttk.Label(
            caption_frame, text="", wraplength=220, justify=tk.LEFT,
        )
        self.caption_detail.pack(side=tk.LEFT, padx=(6, 0))

        self.geolocation_intro = ttk.Label(
            self,
            text="Aurora is approximate, not geolocated. "
            "No fitted camera loaded.",
            wraplength=320,
            justify=tk.LEFT,
        )
        self.geolocation_intro.pack(
            side=tk.BOTTOM, fill=tk.X, pady=(4, 0)
        )
        parameter_controls = ttk.Frame(self)
        parameter_controls.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))
        self._visible_parameters = {}
        default_parameters = {"utc", "altitude", "latitude", "longitude", "eccentricity"}
        for index, (label, keys) in enumerate(OVERLAY_GROUPS):
            variable = tk.BooleanVar(value=all(key in default_parameters for key in keys))
            for key in keys:
                self._visible_parameters[key] = variable
            ttk.Checkbutton(
                parameter_controls,
                text=label,
                variable=variable,
                command=self._redraw,
            ).grid(row=index // 2, column=index % 2, sticky=tk.W)
        for column in range(2):
            parameter_controls.columnconfigure(column, weight=1)
        self.canvas = tk.Canvas(
            self,
            bg="#040816",
            highlightthickness=0,
            width=340,
            height=360,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._on_configure)

    def set_orbit(self, track):
        self._track = track
        self._uvi_frame = None
        self._frame_index = 0
        frame_times = (track or {}).get("frame_times") or []
        if frame_times:
            # The video is not playing yet, so the written timestamps are
            # the only known frame count; without this the panel would
            # redraw with a stale or zero count.
            self._frame_count = len(frame_times)
        self._redraw()

    def set_frame(self, uvi_frame, frame_index, frame_count):
        self._uvi_frame = uvi_frame
        self._frame_index = frame_index
        self._frame_count = frame_count
        self._redraw()

    def set_captions(self, summaries, states):
        """Store per-frame caption summaries and agreement states."""
        self._caption_summaries = list(summaries or [])
        self._caption_states = list(states or [])
        self._redraw()

    def _caption_for_current(self):
        index = self._frame_index
        summary = (
            self._caption_summaries[index]
            if 0 <= index < len(self._caption_summaries) else None
        )
        state = (
            self._caption_states[index]
            if 0 <= index < len(self._caption_states) else None
        )
        return summary, state

    def _update_caption_bar(self, summary, state):
        if summary and summary.get("max_counts") is not None:
            exposure = summary.get("exposure_seconds")
            if exposure is not None:
                text = "Exp={:g}s  Max Counts={}".format(
                    exposure, summary["max_counts"]
                )
            else:
                text = "Max Counts={}".format(summary["max_counts"])
        elif summary:
            text = "caption read, no numeric fields"
        else:
            text = "no caption for this frame"
        if self.caption_detail.cget("text") != text:
            self.caption_detail.configure(text=text)
        state_name = (state or {}).get("state", STATE_UNKNOWN)
        if state_name not in BULB_COLOURS:
            state_name = STATE_UNKNOWN
        self.caption_canvas.itemconfigure(
            self._caption_bulb,
            outline=BULB_OUTLINES[state_name],
            fill=BULB_COLOURS[state_name],
        )
        word = BULB_WORDS[state_name]
        if self.caption_word.cget("text") != word:
            self.caption_word.configure(text=word)

    def _on_configure(self, event):
        wraplength = max(120, event.width - 12)
        self.geolocation_intro.configure(wraplength=wraplength)
        self._redraw()

    def _redraw(self):
        status = (self._track or {}).get("camera_status", "No fitted camera loaded.")
        mode = (
            "EXPERIMENTAL, unvalidated projection ON."
            if self._experimental_projection.get()
            else "Illustrative view. Experimental projection OFF."
        )
        note = f"{mode} {status}"
        if self.geolocation_intro.cget("text") != note:
            self.geolocation_intro.configure(text=note)
        summary, state = self._caption_for_current()
        self._update_caption_bar(summary, state)
        width = max(160, self.canvas.winfo_width())
        height = max(160, self.canvas.winfo_height())
        image = render_orbit_scene(
            self._uvi_frame,
            self._track,
            self._frame_index,
            self._frame_count,
            (width, height),
            follow_satellite=self._follow_satellite.get(),
            experimental_projection=self._experimental_projection.get(),
            caption=summary,
            visible_parameters={
                key for key, variable in self._visible_parameters.items()
                if variable.get()
            },
        )
        self._photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(
            width // 2, height // 2,
            image=self._photo,
            anchor=tk.CENTER,
        )


class ControlPanel(ttk.Frame):
    """Right-side form: date, params, telemetry, action buttons."""

    def __init__(self, parent, app: "SmileUviApp"):
        """Build the right-side form with date, params, and video catalog."""
        super().__init__(parent, padding=10)
        self.app = app
        self._marked = set()
        self._build()

    def _build(self):
        """Build all form widgets."""
        # --- Top section: generation options ---
        top = ttk.Frame(self)
        top.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(top, text="Date (YYYY-MM-DD):").pack(
            anchor=tk.W
        )
        self.var_date = tk.StringVar(
            value=date.today().isoformat()
        )
        ttk.Entry(
            top, textvariable=self.var_date, width=14
        ).pack(anchor=tk.W, pady=(2, 8))

        ttk.Label(top, text="Number of frames:").pack(
            anchor=tk.W
        )
        self.var_samples = tk.IntVar(value=24)
        ttk.Spinbox(
            top, from_=1, to=86400,
            textvariable=self.var_samples, width=10,
        ).pack(anchor=tk.W, pady=(2, 8))

        ttk.Label(top, text="Video FPS:").pack(anchor=tk.W)
        self.var_fps = tk.IntVar(value=1)
        ttk.Spinbox(
            top, from_=1, to=60,
            textvariable=self.var_fps, width=10,
        ).pack(anchor=tk.W, pady=(2, 8))

        ttk.Label(top, text="Filename prefix:").pack(
            anchor=tk.W
        )
        self.var_prefix = tk.StringVar(
            value="SMILE_UVI_QL_AURORA_"
        )
        ttk.Entry(
            top, textvariable=self.var_prefix, width=28,
        ).pack(anchor=tk.W, pady=(2, 8))

        btn_frame = ttk.Frame(top)
        btn_frame.pack(fill=tk.X, pady=(8, 4))
        self.btn_download = ttk.Button(
            btn_frame, text="Download",
            command=self._on_download,
        )
        self.btn_download.pack(side=tk.LEFT, padx=4)
        self.btn_video = ttk.Button(
            btn_frame, text="Create Video",
            command=self._on_create_video,
        )
        self.btn_video.pack(side=tk.LEFT, padx=4)
        self.btn_refresh = ttk.Button(
            btn_frame, text="Refresh",
            command=self.refresh_catalog,
        )
        self.btn_refresh.pack(side=tk.LEFT, padx=4)
        self.btn_delete = ttk.Button(
            btn_frame, text="Delete",
            command=self._on_delete,
        )
        self.btn_delete.pack(side=tk.LEFT, padx=4)

        self.var_status = tk.StringVar(value="Ready")
        ttk.Label(
            top, textvariable=self.var_status,
            wraplength=280, justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(8, 4))

        # --- Bottom section: video catalog ---
        bottom = ttk.Frame(self)
        bottom.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

        ttk.Label(bottom, text="Video Catalog:").pack(
            anchor=tk.W
        )

        cols = ("check", "day", "frames", "fps")
        self.tree = ttk.Treeview(
            bottom, columns=cols, show="headings",
            height=10,
        )
        self.tree.heading("check", text="")
        self.tree.heading("day", text="Day")
        self.tree.heading("frames", text="Frames")
        self.tree.heading("fps", text="FPS")
        self.tree.column("check", width=30, anchor=tk.CENTER,
                         stretch=False)
        self.tree.column("day", width=100, anchor=tk.CENTER)
        self.tree.column("frames", width=60, anchor=tk.CENTER)
        self.tree.column("fps", width=40, anchor=tk.CENTER)

        tree_scroll = ttk.Scrollbar(
            bottom, orient=tk.VERTICAL,
            command=self.tree.yview,
        )
        self.tree.configure(yscrollcommand=tree_scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        _bind_scroll(self.tree)

        self.tree.bind(
            "<<TreeviewSelect>>", self._on_catalog_select
        )

        self.tree.bind("<Button-1>", self._on_tree_click)

    def _on_download(self):
        """Trigger the download workflow."""
        self.app.start_download()

    def _on_create_video(self):
        """Trigger the video creation workflow."""
        self.app.start_video()

    def set_status(self, text: str):
        """Update the status label text."""
        self.var_status.set(text)

    def refresh_catalog(self):
        """Scan the data directory for generated MP4 videos."""
        self.tree.delete(*self.tree.get_children())
        data_root = self.app.data.output_root
        if not data_root.is_dir():
            return
        for mp4 in sorted(data_root.rglob("*.mp4")):
            parts = mp4.stem.split("_")
            if len(parts) < 5:
                continue
            day_str = str(parts[2])
            frames_str = str(parts[3].replace("samples", ""))
            fps_str = str(parts[4].replace("fps", ""))
            path_str = str(mp4)
            check = "\u2611" if path_str in self._marked else "\u2610"
            self.tree.insert(
                "", tk.END,
                values=(check, day_str, frames_str, fps_str),
                tags=(path_str,),
            )

    def _on_catalog_select(self, event):
        """Load the selected video into the player."""
        sel = self.tree.selection()
        if not sel:
            return
        item = self.tree.item(sel[0])
        video_path = Path(item["tags"][0])
        self.app.player.load_video(video_path)
        self.app.player.toggle_play()

    def _on_tree_click(self, event):
        """Toggle the checkbox when the check column is clicked.

        Returning ``"break"`` stops the Treeview class binding for the same
        click, so the selection is never touched: the row the user had
        selected stays selected, nothing flickers, and the virtual
        ``<<TreeviewSelect>>`` event that would load another video never
        fires. A click on any other column keeps the normal behaviour.
        """
        col = self.tree.identify_column(event.x)
        if col != "#1":
            return
        row = self.tree.identify_row(event.y)
        if not row:
            return
        item = self.tree.item(row)
        values = list(item["values"])
        path_str = str(item["tags"][0]) if item["tags"] else None
        if values[0] == "\u2611":
            values[0] = "\u2610"
            if path_str:
                self._marked.discard(path_str)
        else:
            values[0] = "\u2611"
            if path_str:
                self._marked.add(path_str)
        self.tree.item(row, values=values)
        return "break"

    def _frames_dir_for(self, video_path: Path) -> Path:
        """Return the frames_Nsamples folder next to *video_path*."""
        parts = video_path.stem.split("_")
        samples = next(
            (p for p in parts if p.endswith("samples")), None
        )
        if samples is None:
            return None
        return video_path.parent / f"frames_{samples}"

    def _on_delete(self):
        """Delete the checked videos, their sidecar, and their frames."""
        paths = {p for p in self._marked if Path(p).is_file()}
        if not paths:
            messagebox.showinfo(
                "Delete",
                "Check a video first.",
            )
            return

        # Only what is checked: the MP4, its .json, and its frames folder
        targets = []
        for p in sorted(paths):
            video = Path(p)
            frames = self._frames_dir_for(video)
            targets.append((video, video.with_suffix(".json"), frames))

        names = ", ".join(v.name for v, _, _ in targets)
        if not messagebox.askyesno(
            "Confirm Delete",
            f"Delete {len(targets)} checked video(s)?\n"
            f"Files: {names}\n"
            "Each one removes its .json and its frames folder.\n"
            "This cannot be undone.",
        ):
            return

        # Release the video file handle if one of them is loaded
        if str(self.app.player._video_path) in paths:
            self.app.player.stop()

        errors = []
        for video, sidecar, frames in targets:
            for target in (video, sidecar):
                try:
                    if target.is_file():
                        target.unlink()
                except OSError as e:
                    errors.append(f"{target.name}: {e}")
            if frames is not None:
                try:
                    if frames.is_dir():
                        shutil.rmtree(frames)
                except OSError as e:
                    errors.append(f"{frames.name}: {e}")

        if errors:
            messagebox.showerror(
                "Delete",
                "Some items could not be deleted:\n"
                + "\n".join(errors),
            )

        self._marked.clear()
        self.refresh_catalog()


class SmileUviApp:
    """Main application window wiring all components together."""

    def __init__(self):
        """Create the main window, data layer, player, and control panel."""
        self.root = tk.Tk()
        self.root.title("SMILE UVI - Daily Sampler")
        # Square window: 1000x1000 when it fits, otherwise the
        # largest square the screen allows (min of its resolution).
        screen_side = min(
            self.root.winfo_screenwidth(),
            self.root.winfo_screenheight(),
        )
        side = min(1000, screen_side) if screen_side else 1000
        self.root.geometry(f"{side}x{side}")
        self.root.minsize(550, min(900, side))
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after_idle(
            self.root.attributes, "-topmost", False
        )
        self.root.focus_force()

        # Top bar: data sources with status lights + About button
        top_bar = ttk.Frame(self.root)
        top_bar.pack(fill=tk.X, side=tk.TOP)
        ttk.Button(
            top_bar, text="About",
            command=self._show_about,
        ).pack(side=tk.RIGHT, padx=8, pady=4)
        ttk.Button(
            top_bar, text="Help",
            command=self._show_help,
        ).pack(side=tk.RIGHT, padx=8, pady=4)

        self.var_source = tk.StringVar(value=DEFAULT_SOURCE)
        self.esa_status = SourceStatusWidget(
            top_bar, SOURCE_LABELS[SOURCE_ESA], TAP_LINK_URL,
            check_tap_status, SOURCE_ESA, self.var_source,
        )
        self.esa_status.pack(side=tk.LEFT, pady=2)
        ttk.Separator(
            top_bar, orient=tk.VERTICAL,
        ).pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=4)
        self.nssdc_status = SourceStatusWidget(
            top_bar, SOURCE_LABELS[SOURCE_CNSA], NSSDC_BASE_URL,
            check_nssdc_status, SOURCE_CNSA, self.var_source,
        )
        self.nssdc_status.pack(side=tk.LEFT, pady=2)

        self._status_widgets = (
            self.esa_status, self.nssdc_status,
        )
        self.root.after(300, self._check_all_sources)

        self.data = SmileUviData(output_root=Path("data"))

        main = ttk.PanedWindow(
            self.root, orient=tk.HORIZONTAL,
        )
        main.pack(fill=tk.BOTH, expand=True)

        self.player = VideoPlayerWidget(
            main, width=640, height=480
        )
        main.add(self.player, weight=3)

        right_column = ttk.PanedWindow(
            main, orient=tk.VERTICAL,
        )
        self.orbit = OrbitGlobeWidget(right_column)
        right_column.add(self.orbit, weight=3)

        self.panel = ControlPanel(right_column, self)
        right_column.add(self.panel, weight=2)
        main.add(right_column, weight=2)
        self.player.on_orbit_loaded = self.orbit.set_orbit
        self.player.on_frame = self.orbit.set_frame
        self.player.on_captions_loaded = self.orbit.set_captions

        self._busy = False
        self.panel.refresh_catalog()

    def run(self):
        """Start the tkinter main loop."""
        self.root.mainloop()

    def _show_about(self):
        """Show current capabilities, scientific limits, credits and license."""
        dlg = tk.Toplevel(self.root)
        dlg.title("About SMILE UVI")
        dlg.geometry("520x600")
        dlg.resizable(False, False)
        dlg.transient(self.root)
        dlg.grab_set()

        ttk.Label(
            dlg, text="SMILE UVI - Video & Orbit Viewer",
            font=("Segoe UI", 13, "bold"),
        ).pack(pady=(16, 4))
        ttk.Label(
            dlg,
            text=(
                "Explore SMILE UVI quick-look imagery from ESA and "
                "CNSA/NSSDC archives. Download daily frames and create "
                "synchronized UVI/MAG MP4 videos.\n\n"
                "View satellite motion with predictive or measured GSE "
                "orbits, measured attitude and selectable telemetry. "
                "The Earth follows observation UTC; the UVI oval is "
                "shown as an illustrative polar band."
            ),
            wraplength=480,
            justify=tk.LEFT,
        ).pack(padx=20, pady=(0, 12))

        ttk.Label(
            dlg,
            text=(
                "Scientific status: the globe is not to scale and the "
                "aurora is not geolocated. Experimental camera projection "
                "is unvalidated and off by default. The scientific-method "
                "note documents assumptions and missing calibration."
            ),
            wraplength=480,
            justify=tk.LEFT,
        ).pack(padx=20, pady=(0, 16))

        ttk.Label(
            dlg,
            text=(
                f"Version: v{__version__}\n"
                "Author: David González López-Tercero\n"
                "Email: davidglt@dragonit.es\n"
                "License: GPL-3.0-or-later"
            ),
            justify=tk.CENTER,
        ).pack(pady=(0, 16))

        def _open_license():
            license_path = Path(__file__).parent / "LICENSE"
            if license_path.is_file():
                webbrowser.open(
                    f"file://{license_path.resolve().as_posix()}"
                )
            else:
                messagebox.showwarning(
                    "About",
                    "LICENSE file not found.",
                    parent=dlg,
                )

        ttk.Button(
            dlg, text="View LICENSE",
            command=_open_license,
        ).pack(pady=(0, 8))

        ttk.Button(
            dlg, text="Close",
            command=dlg.destroy,
        ).pack(pady=(0, 12))

    def _show_help(self):
        """Show basic usage and the full scientific note."""
        dlg = tk.Toplevel(self.root)
        dlg.title("Help - SMILE UVI")
        dlg.geometry("560x640")
        dlg.resizable(True, True)
        dlg.transient(self.root)
        dlg.grab_set()

        ttk.Label(
            dlg, text="How to use SMILE UVI",
            font=("Segoe UI", 13, "bold"),
        ).pack(pady=(16, 4))
        usage = (
            "1. Pick a data source with the two status lights on the "
            "top bar; click a light to probe or open the source.\n"
            "2. In the right panel set the date (YYYY-MM-DD), the "
            "number of frames, the video FPS and the filename "
            "prefix.\n"
            "3. Press Download to fetch the daily frames, then "
            "Create Video to build the MP4 and its orbit sidecar.\n"
            "4. Click a video in the catalog to play it; the Earth "
            "and the orbit stay synchronised with the frames. Use "
            "Follow satellite and the overlay checkboxes to change "
            "the orbit view.\n"
            "5. Refresh reloads the catalog; Delete removes the "
            "checked videos with their metadata and frames.\n\n"
            "Limitations, assumptions and calculations (full note):"
        )
        usage_note = tk.Text(
            dlg, height=10, width=1, wrap=tk.WORD,
            borderwidth=0, highlightthickness=0,
            background=ttk.Style().lookup("TFrame", "background"),
        )
        usage_note.insert(tk.END, usage)
        usage_note.configure(state=tk.DISABLED)
        usage_note.pack(fill=tk.X, padx=20, pady=(0, 8))

        help_note_frame = ttk.Frame(dlg)
        help_note_frame.pack(fill=tk.BOTH, expand=True, padx=20)
        note_font = tkfont.nametofont("TkDefaultFont").copy()
        note_font.configure(weight="bold")
        note = tk.Text(
            help_note_frame, height=14, width=1, wrap=tk.WORD,
            font="TkDefaultFont", borderwidth=0, highlightthickness=0,
            background=ttk.Style().lookup("TFrame", "background"),
        )
        note.tag_configure("missing", font=note_font)
        note.insert(tk.END, "Missing for calibrated geolocation:\n")
        note.insert(tk.END, (
            "UVI pixel-to-ray/distortion calibration, PNG geometry, calibrated "
            "camera-to-spacecraft alignment, verified attitude conventions, "
            "and an auroral emission-height model.\n\n"
        ), "missing")
        note.insert(tk.END, (
            "Assumptions: the camera is rigidly fixed to the satellite and shares "
            "its position; the Earth is spherical (6371 km radius); a circular "
            "oval is centred on the geographic north "
            "pole at about 70 deg N and 110 km altitude; optics use a pinhole "
            "model with square pixels and no distortion. These are hypotheses, "
            "not measured camera calibration or a perfect physical auroral oval.\n\n"
            "Scientific status: experimental projection is OFF by default and "
            "requires explicit activation above. This is a visualization tool, "
            "not a scientifically validated geolocation or radiometry pipeline.\n\n"
            "Use of data: orbit positions and UTC orient the Earth. Measured GSE "
            "quaternions and image ellipses from at least 6 frames jointly estimate "
            "one fixed camera alignment, focal length and optical centre. Both "
            "quaternion rotation directions are tested because the convention "
            "is not independently verified. Accepted fits project only detected "
            "auroral emission along camera rays onto the assumed emission shell, "
            "instead of placing each image oval arbitrarily around the pole.\n\n"
            "Fit limits: median ellipse-scaled radial residual proxy <=5 px "
            "and 90th percentile <=12 px "
            "in 512-pixel normalized images, positive camera depth and a "
            "locally non-degenerate fit. These engineering thresholds are not "
            "statistically calibrated. Residuals indicate agreement with these "
            "assumptions, NOT geographic accuracy. Missing coverage, an "
            "ambiguous fit or incompatible ovals retain the illustrative polar "
            "band and are reported above.\n\n"
            "Image ellipse eccentricity = sqrt(1 - (b/a)^2), a >= b: 0 is circular and values "
            "near 1 are elongated. This is the observed IMAGE ellipse, not "
            "the physical aurora's eccentricity or a unique camera inclination.\n\n"
            "Earth-limb filtering: a separately fitted image-space disk circle "
            "and an inside/outside brightness step identify the apparent limb. "
            "A narrow 12-pixel boundary band identifies connected bright "
            "limb/reflection arcs. They are removed only where a conservative "
            "ellipse-distance proxy exceeds 20 pixels (512-pixel normalized "
            "images). Close or overlapping limb/aurora segments are preserved, "
            "as are uncertain disk fits. This heuristic is not a calibrated "
            "separation of auroral emission from reflected light.\n\n"
            "Telemetry: latitude/longitude refer to the sub-satellite point, "
            "NOT the aurora. Latitude is geocentric on the spherical Earth; "
            "longitude is Earth-fixed and east-positive. Altitude is range "
            "minus 6371 km, not WGS84 height. Orbit positions are linearly "
            "interpolated; ATT X/Y/Z are interpolated component angles, not "
            "camera roll/pitch/yaw. Quaternions use shortest-path SLERP. UTC "
            "uses the catalogue product start time, not a verified exposure "
            "midpoint; '~' denotes an estimated sampling-slot centre. Image "
            "normalization preserves aspect ratio. No uncertainty bounds or "
            "radiometric calibration are provided.\n\n"
            "This combines available measurements to seek a more physically "
            "consistent representation, but does not establish true geolocation. "
            "The missing calibrated data listed in bold remain necessary "
            "to validate a real model."
        ))
        note.configure(state=tk.DISABLED)
        help_scroll = ttk.Scrollbar(
            help_note_frame, orient=tk.VERTICAL, command=note.yview
        )
        note.configure(yscrollcommand=help_scroll.set)
        help_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        note.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Button(
            dlg, text="Close",
            command=dlg.destroy,
        ).pack(pady=12)

    def _check_all_sources(self):
        """Probe both archives so the two status lights stay current."""
        for widget in self._status_widgets:
            widget.check()

    def start_download(self):
        """Begin the download workflow in a background thread.

        Reads all tkinter variables on the main thread and passes plain
        values to the worker so no tk.Variable is accessed off-thread.
        """
        if self._busy:
            return
        self._busy = True
        self.panel.set_status("Downloading...")

        day_str = self.panel.var_date.get()
        samples = self.panel.var_samples.get()
        prefix = self.panel.var_prefix.get()
        source = self.var_source.get()

        threading.Thread(
            target=self._worker_download,
            args=(day_str, samples, prefix, source),
            daemon=True,
        ).start()

    def start_video(self):
        """Begin the video creation workflow in a background thread.

        Reads all tkinter variables on the main thread and passes plain
        values to the worker so no tk.Variable is accessed off-thread.
        """
        if self._busy:
            return
        self._busy = True
        self.panel.set_status("Creating video...")

        day_str = self.panel.var_date.get()
        samples = self.panel.var_samples.get()
        fps = self.panel.var_fps.get()

        threading.Thread(
            target=self._worker_video,
            args=(day_str, samples, fps),
            daemon=True,
        ).start()

    def _worker_download(self, day_str, samples, prefix, source):
        """Background worker: query, download, and render frames.

        Parameters *day_str*, *samples*, *prefix*, and *source* are plain
        values captured on the main thread by :meth:`start_download`.
        """
        try:
            day = date.fromisoformat(day_str)

            start = datetime.combine(
                day, datetime.min.time(),
                tzinfo=timezone.utc,
            )
            end = start + timedelta(days=1)

            odir = self.data.originals_dir(day)
            odir.mkdir(parents=True, exist_ok=True)

            with make_session() as session:
                if source == SOURCE_CNSA:
                    products = self.data.query_nssdc_products(
                        session, start, end, "UVI",
                    )
                else:
                    products = self.data.query_products(
                        session, start, end,
                    )
                selected = self.data.select_samples(
                    products, start, samples, prefix,
                )

                orbit_track = None
                if source == SOURCE_CNSA:
                    orbit_note = (
                        "Orbit unavailable: no NSSDC MEAS-ORBIT CDF "
                        "covers the selected UTC day."
                    )
                else:
                    orbit_note = (
                        "Orbit unavailable: no ESA GSE OEM file covers "
                        "the selected UTC day."
                    )
                try:
                    if source == SOURCE_CNSA:
                        orbit_products = (
                            self.data.query_nssdc_orbit_products(
                                session, start, end,
                            )
                        )
                        orbit_product = select_nssdc_orbit_product(
                            orbit_products, day,
                        )
                        if orbit_product is not None:
                            orbit_file = (
                                self.data.download_nssdc_orbit_product(
                                    session, orbit_product, day,
                                )
                            )
                            orbit_track = parse_nssdc_orbit_cdf(
                                orbit_file, day,
                            )
                            orbit_note = (
                                f"NSSDC orbit: "
                                f"{orbit_product['filename']}"
                            )
                    else:
                        orbit_products = self.data.query_orbit_products(
                            session, start, end,
                        )
                        orbit_product = select_orbit_product(
                            orbit_products, start, end,
                        )
                        if orbit_product is not None:
                            orbit_file = (
                                self.data.download_orbit_product(
                                    session, orbit_product, day,
                                )
                            )
                            orbit_track = parse_oem_orbit(
                                orbit_file.read_text(encoding="utf-8"),
                                day,
                                orbit_product["filename"],
                            )
                            orbit_note = (
                                f"ESA orbit: {orbit_product['filename']}"
                            )
                except (
                    requests.RequestException,
                    OSError,
                    RuntimeError,
                    ValueError,
                    KeyError,
                ) as orbit_error:
                    orbit_note = f"Orbit unavailable: {orbit_error}"

                attitude_track = None
                attitude_note = "Attitude unavailable: no MEAS-ATT product for this day."
                try:
                    attitude_products = self.data.query_attitude_products(
                        session, start, end, source
                    )
                    attitude_product = select_attitude_product(attitude_products, day)
                    if attitude_product is not None:
                        attitude_file = self.data.download_attitude_product(
                            session, attitude_product, day, source
                        )
                        agency = "CNSA/NSSDC" if source == SOURCE_CNSA else "ESA"
                        attitude_track = parse_attitude_cdf(attitude_file, day, agency)
                        attitude_note = f"Attitude: {attitude_product['filename']}"
                except (
                    requests.RequestException, OSError, RuntimeError, ValueError, KeyError,
                ) as attitude_error:
                    attitude_note = f"Attitude unavailable: {attitude_error}"

                cached = self.data.get_cached_files(
                    day, samples
                )
                self.root.after(
                    0,
                    lambda: self.panel.set_status(
                        f"Catalogue: {len(products)} rows, "
                        f"slots: {len(selected)}/{samples}, "
                        f"cached: {len(cached)}",
                    ),
                )

                total_slots = len(selected)
                downloaded = 0
                for slot, product in sorted(
                    selected.items()
                ):
                    dest = odir / product["filename"]
                    if valid_png(dest):
                        downloaded += 1
                        continue
                    self.data.download_product(
                        session, product, odir,
                    )
                    downloaded += 1
                    time.sleep(0.01)
                    self.root.after(
                        0,
                        lambda d=downloaded, t=total_slots,
                        f=product["filename"]:
                        self.panel.set_status(
                            f"Downloading {d}/{t}: {f}"
                        ),
                    )

                caption_records = {}
                try:
                    caption_cache = CaptionCache(self.data.day_dir(day))
                    caption_engine = ocr_engine()
                    for frame_product in selected.values():
                        frame_path = odir / frame_product["filename"]
                        if valid_png(frame_path):
                            caption_records[frame_product["filename"]] = (
                                caption_cache.read(frame_path, engine=caption_engine)
                            )
                    caption_note = (
                        f"Captions: {len(caption_records)} frames read"
                    )
                except Exception as caption_error:
                    caption_note = f"Captions unavailable: {caption_error}"
                self.root.after(
                    0,
                    lambda c=caption_note: self.panel.set_status(c),
                )

                caption_agreements = [None] * samples
                if orbit_track is not None:
                    try:
                        caption_agreements = caption_slot_agreements(
                            orbit_track, selected, caption_records,
                            samples, start,
                        )
                    except (OSError, RuntimeError, ValueError) as check_error:
                        caption_note += f"; check failed: {check_error}"

                fdir = self.data.frames_dir(day, samples)
                fdir.mkdir(parents=True, exist_ok=True)

                try:
                    if source == SOURCE_CNSA:
                        mag_products = self.data.query_nssdc_products(
                            session, start, end, "MAG",
                        )
                    else:
                        mag_products = self.data.query_mag_products(
                            session, start, end,
                        )
                    mag_by_slot = self.data.select_mag_products(
                        mag_products, start, samples,
                    )
                    mag_note = f"{len(mag_products)} MAG products"
                except Exception as mag_error:
                    mag_products = []
                    mag_by_slot = {}
                    mag_note = f"MAG query failed: {mag_error}"

                window_mismatches = self.data.mag_window_mismatches(
                    mag_products
                )
                if window_mismatches:
                    mag_note += (
                        f", window mismatch in {len(window_mismatches)} "
                        f"products: {window_mismatches[0][1]}"
                    )

                mag_daily = self.data.pick_mag_daily_product(
                    mag_products
                )
                mag_daily_image = None
                if mag_daily is not None:
                    try:
                        mag_daily_image = self.data.download_product(
                            session, mag_daily, odir,
                        )
                        mag_note += (
                            f", full-day plot: "
                            f"{mag_daily['filename']}"
                        )
                        mag_window = self.data.check_mag_window(
                            mag_daily, mag_daily_image,
                        )
                        if mag_window is not None:
                            mag_daily["mag_window"] = mag_window.to_dict()
                            window_note = mag_window_note(mag_window)
                            if window_note:
                                mag_note += f", {window_note}"
                        axis_check, y_labels = (
                            self.data.check_mag_annotations(mag_daily_image)
                        )
                        if axis_check is not None:
                            mag_daily["mag_axis_check"] = axis_check.to_dict()
                            if axis_check.state == STATE_DISAGREE:
                                mag_note += (
                                    ", hour labels disagree with the "
                                    f"gridlines: {axis_check.detail}"
                                )
                        if y_labels is not None:
                            mag_daily["mag_y_labels"] = y_labels.to_dict()
                            mag_note += f", {mag_y_labels_note(y_labels)}"
                    except Exception as image_error:
                        mag_note += f", plot failed: {image_error}"

                self.root.after(
                    0,
                    lambda m=mag_note: self.panel.set_status(
                        f"MAG: {m}"
                    ),
                )

                uvi_sizes = []
                for product in selected.values():
                    path = odir / product["filename"]
                    if valid_png(path):
                        with Image.open(path) as image:
                            uvi_sizes.append(image.size)

                mag_size = None
                if mag_daily_image is not None and valid_png(
                    mag_daily_image
                ):
                    with Image.open(mag_daily_image) as image:
                        mag_size = image.size

                layout = plan_layout(uvi_sizes, mag_size)
                self.root.after(
                    0,
                    lambda l=layout: self.panel.set_status(
                        f"Layout: {l['width']}x{l['height']} "
                        f"(UVI {l['uvi_height']} px, "
                        f"MAG {l['mag_height']} px, both same width)"
                    ),
                )

                frame_times = []
                frame_time_estimated = []
                for slot in range(samples):
                    slot_start = start + timedelta(
                        seconds=(
                            slot * DAY_SECONDS / samples
                        ),
                    )
                    slot_end = start + timedelta(
                        seconds=(
                            (slot + 1) * DAY_SECONDS / samples
                        ),
                    )
                    product = selected.get(slot)
                    frame_time = (
                        parse_timestamp(product["begin_time"])
                        if product else slot_start + (slot_end - slot_start) / 2
                    )
                    frame_times.append(frame_time.isoformat())
                    frame_time_estimated.append(product is None)
                    source_img = None
                    if product:
                        src_path = (
                            odir / product["filename"]
                        )
                        if valid_png(src_path):
                            source_img = src_path

                    slot_mag = mag_by_slot.get(slot, [])
                    fraction = self.data.mag_cursor_fraction(
                        mag_daily, slot_start, slot_end,
                    )

                    self.data.render_frame(
                        source_img,
                        fdir / f"frame_{slot:06d}.png",
                        slot_start, slot_end,
                        product, layout,
                        mag_products=slot_mag,
                        mag_product=mag_daily,
                        mag_image=mag_daily_image,
                        cursor_fraction=fraction,
                    )

                    time.sleep(0.01)
                    self.root.after(
                        0,
                        lambda s=slot + 1, n=samples:
                        self.panel.set_status(
                            f"Rendering frame {s}/{n}..."
                        ),
                    )

                camera_model = None
                camera_note = "Camera estimate unavailable: orbit or MEAS-ATT is missing."
                if attitude_track is not None and not attitude_track.get("quaternions"):
                    camera_note = (
                        "Camera estimate unavailable: "
                        + attitude_track.get("quaternion_status", "no measured GSE quaternions.")
                    )
                elif orbit_track is not None and attitude_track is not None:
                    context = dict(orbit_track)
                    context.update(frame_times=frame_times, attitude=attitude_track)
                    fit_slots = sorted(selected)
                    fit_slots = [
                        fit_slots[index] for index in np.linspace(
                            0, len(fit_slots) - 1, min(len(fit_slots), 24), dtype=int
                        )
                    ]
                    fit_frames = []
                    for index in fit_slots:
                        with Image.open(fdir / f"frame_{index:06d}.png") as image:
                            frame = image.crop((0, 0, layout["width"], layout["uvi_height"]))
                            fit_frames.append((
                                index, normalize_uvi_frame(np.asarray(frame))
                            ))
                    self.root.after(
                        0, lambda: self.panel.set_status("Estimating fixed camera from several frames...")
                    )
                    try:
                        camera_model = fit_camera_for_video(context, fit_frames)
                        camera_note = (
                            f"Camera estimate: {camera_model['frames_used']} frames, "
                            f"median {camera_model['median_error_px']:.1f} px (not geographic accuracy)."
                        )
                    except ValueError as camera_error:
                        camera_note = f"Camera estimate unavailable: {camera_error}"
                with open(fdir / FRAME_META_FILENAME, "w", encoding="utf-8") as handle:
                    json.dump({
                        "width": layout["width"],
                        "uvi_height": layout["uvi_height"],
                        "split": layout["uvi_height"] + FRAME_GAP,
                        "mag_height": layout["mag_height"],
                        "height": layout["height"],
                        "date": day.isoformat(),
                        "frame_times": frame_times,
                        "frame_time_estimated": frame_time_estimated,
                        "source_agency": "CNSA/NSSDC" if source == SOURCE_CNSA else "ESA",
                        "captions": slot_caption_summaries(
                            selected, caption_records, samples,
                        ),
                        "caption_status": caption_note,
                        "caption_agreement": caption_agreements,
                        "attitude_status": attitude_note,
                        "camera_model": camera_model,
                        "camera_status": camera_note,
                    }, handle)
                orbit_meta = fdir / "orbit.json"
                if orbit_track is None:
                    orbit_meta.unlink(missing_ok=True)
                else:
                    with orbit_meta.open("w", encoding="utf-8") as handle:
                        json.dump(orbit_track, handle)
                attitude_meta = fdir / "attitude.json"
                if attitude_track is None:
                    attitude_meta.unlink(missing_ok=True)
                else:
                    with attitude_meta.open("w", encoding="utf-8") as handle:
                        json.dump(attitude_track, handle)

                self.data.write_manifest(
                    day,
                    samples,
                    selected,
                    frame_times,
                    frame_time_estimated,
                    "CNSA/NSSDC" if source == SOURCE_CNSA else "ESA",
                )

            self.root.after(
                0,
                lambda: self.panel.set_status(
                    f"Download complete. "
                    f"{total_slots} slots, "
                    f"{samples} frames rendered. {orbit_note} {attitude_note} {camera_note}"
                ),
            )
        except Exception as e:
            error_msg = f"ERROR: {e}"
            self.root.after(
                0,
                lambda: self.panel.set_status(error_msg),
            )
            # A failed query usually means the service is down: re-probe.
            self.root.after(0, self._check_all_sources)
        finally:
            self._busy = False

    def _worker_video(self, day_str, samples, fps):
        """Background worker: create MP4 and load into player.

        Parameters *day_str*, *samples*, and *fps* are plain values
        captured on the main thread by :meth:`start_video`.
        """
        try:
            day = date.fromisoformat(day_str)

            fdir = self.data.frames_dir(day, samples)
            vpath = self.data.video_path(
                day, samples, fps
            )

            self.data.create_video(
                fdir, vpath, samples, fps
            )
            time.sleep(0.01)

            self.root.after(
                0,
                lambda: self.player.load_video(vpath),
            )
            self.root.after(
                0,
                lambda: self.panel.set_status(
                    f"Video ready: {vpath.name}"
                ),
            )
            self.root.after(0, self.panel.refresh_catalog)
        except Exception as e:
            error_msg = f"ERROR: {e}"
            self.root.after(
                0,
                lambda: self.panel.set_status(error_msg),
            )
        finally:
            self._busy = False


if __name__ == "__main__":
    app = SmileUviApp()
    app.run()
