#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Created: 2026-12-26
# Updated: 2027-01-01
# Author: David González López-Tercero <davidglt@dragonit.es>
# SPDX-FileCopyrightText: 2026 David González López-Tercero <davidglt@dragonit.es>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Read the burned-in SMILE quick-look caption and check it against the orbit
products.

Each UVI quick-look PNG carries three burned-in orange lines: the observation
UTC, the mode token with exposure, image size and ``Max Counts``, and the
spacecraft position in J2000.  This module finds those lines by colour, reads
them with OCR, parses the values tolerantly and compares the position with the
orbit products.  The comparison uses a rotation only: a J2000 vector is a
geocentric direction, never a barycentric position, and adding a translation
would offset it by roughly one astronomical unit.

The thresholds here decide when the app reports that the caption and the orbit
products agree, and the display helpers scale an image for viewing.  Neither is
radiometry.
"""

import json
import math
import re
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import astropy.units as u
from astropy.coordinates import CartesianRepresentation, GCRS, ITRS
from astropy.time import Time
from astropy.utils import iers
from PIL import Image

CAPTION_COLOUR = (255, 140, 0)
CAPTION_COLOUR_TOLERANCE = 40
CAPTION_MIN_ROW_PIXELS = 3
CAPTION_MIN_BAND_ROWS = 5
CAPTION_MAX_BAND_GAP = 2
CAPTION_BAND_MARGIN = 6
CAPTION_ESCALATION_SCALE = 8
CAPTION_LINE_CONFIDENCE = 0.40

AGREE_LAT_LON_DEG = 0.10
AGREE_RANGE_FRACTION = 0.005

STATE_AGREE = "agree"
STATE_NO_CAPTION = "no_caption"
STATE_DISAGREE = "disagree"
STATE_UNKNOWN = "unknown"
AGREEMENT_STATES = (STATE_AGREE, STATE_NO_CAPTION, STATE_DISAGREE, STATE_UNKNOWN)

BULB_COLOURS = {
    STATE_AGREE: "#4caf50",
    STATE_NO_CAPTION: "#fbc02d",
    STATE_DISAGREE: "#e53935",
    STATE_UNKNOWN: "#90a4ae",
}
BULB_WORDS = {
    STATE_AGREE: "AGREE",
    STATE_NO_CAPTION: "NO CAPTION",
    STATE_DISAGREE: "DISAGREE",
    STATE_UNKNOWN: "UNKNOWN",
}
BULB_OUTLINES = {
    STATE_AGREE: "#1b5e20",
    STATE_NO_CAPTION: "#5d4c00",
    STATE_DISAGREE: "#7f1d1d",
    STATE_UNKNOWN: "#37474f",
}

OCR_DIGIT_SUBSTITUTIONS = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "o": "0",
    "q": "0",
    "l": "1",
    "I": "1",
    "i": "1",
    "f": "/",
    "B": "8",
    "Z": "2",
    "g": "9",
}

# Real quick-looks show the OCR misreading the printed header spaces as
# punctuation: a dot between the date and the time, and a dash before UT
# (both seen on 2026-12-02 frames).  Tolerate one punctuation mark where
# the printed caption carries a space.
HEADER_PATTERN = re.compile(
    r"SMILE\s+UVI\s*(\d{4}-\d{2}-\d{2})(?:\s+|[.,;_\-])(\d{2}:\d{2}:\d{2})"
    r"[\s.,;_\-]{0,2}U[T7]",
)
PARAMETERS_PATTERN = re.compile(
    r"(?P<mode>[A-Za-z]{3,8})\s*Exp\s*[=:]?\s*(?P<exposure>[0-9OQDolIiBZg.]+)\s*[sS]"
    r".{0,12}?(?P<width>[0-9OQDolIiBZg.]{2,4})\s*[xX]\s*(?P<height>[0-9OQDolIiBZg.]{2,4})"
    r".{0,20}?Counts\s*[=:]?\s*(?P<max_counts>[0-9OQDolIiBZg.]+)",
    re.IGNORECASE,
)
POSITION_PATTERN = re.compile(
    r"SC\s*[A-Za-z']{0,4}\s*Pos\s*[A-Za-z']{0,4}\s*\(\s*J2000"
    r"[^)]{0,24}\)\s*[=:]?\s*"
    r"(?P<x>[-+]?[0-9OQDolIiBZg.]+)\s*(?:/|f)\s*(?P<y>[-+]?[0-9OQDolIiBZg.]+)"
    r"\s*(?:/|f)\s*(?P<z>[-+]?[0-9OQDolIiBZg.]+)",
    re.IGNORECASE,
)

_NUMBER_PATTERN = re.compile(r"^[-+]?[0-9OQDolIiBZg.]+$")
_NUMERIC_RUN_PATTERN = re.compile(r"[0-9OQDolIiBZg][0-9OQDolIiBZg.]*")
_ENGINE = None
_ENGINE_LOCK = threading.Lock()


@dataclass(frozen=True)
class CaptionBand:
    """One contiguous group of caption rows found by the colour mask."""

    top: int
    bottom: int
    pixel_count: int

    @property
    def height(self) -> int:
        return self.bottom - self.top + 1

    def to_dict(self) -> Dict[str, int]:
        return {
            "top": self.top,
            "bottom": self.bottom,
            "pixels": self.pixel_count,
        }


@dataclass(frozen=True)
class CaptionLine:
    """A single OCR text line with its pixel box."""

    text: str
    confidence: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def centre_y(self) -> float:
        return (self.y_min + self.y_max) / 2.0

    def overlaps(self, band: CaptionBand, margin: int = CAPTION_BAND_MARGIN) -> bool:
        return self.y_max >= band.top - margin and self.y_min <= band.bottom + margin

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "confidence": round(self.confidence, 3),
            "x_min": int(round(self.x_min)),
            "x_max": int(round(self.x_max)),
            "y_min": int(round(self.y_min)),
            "y_max": int(round(self.y_max)),
        }


def caption_mask(
    image: Any,
    colour: Sequence[int] = CAPTION_COLOUR,
    tolerance: int = CAPTION_COLOUR_TOLERANCE,
) -> np.ndarray:
    """Return the boolean mask of pixels within ``tolerance`` of the caption colour.

    The printed colour is exactly ``(255, 140, 0)`` at the core of each glyph,
    but antialiasing spreads it: on the 20 frames of 2026-12-01 a tolerance of
    40 keeps 1341 to 1480 pixels per frame and a tolerance of 20 keeps none of
    the antialiased ring, so the default is deliberately generous.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be zero or greater")
    if len(colour) != 3:
        raise ValueError("colour must have three channels")
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("expected an image with three channels")
    target = np.array(list(colour), dtype=np.int16)
    distance = np.abs(array.astype(np.int16) - target).max(axis=2)
    return distance <= int(tolerance)


def caption_bands(
    mask: np.ndarray,
    min_row_pixels: int = CAPTION_MIN_ROW_PIXELS,
    min_band_rows: int = CAPTION_MIN_BAND_ROWS,
    max_band_gap: int = CAPTION_MAX_BAND_GAP,
) -> List[CaptionBand]:
    """Group the caption rows of ``mask`` into bands.

    The 20 stored UVI frames give exactly three bands (452-461, 472-484 and
    491-504) for any tolerance between 24 and 64, so the band list is stable
    while the exact pixel count is not.
    """
    rows = mask.sum(axis=1)
    active = np.nonzero(rows >= min_row_pixels)[0]
    bands: List[CaptionBand] = []
    if active.size == 0:
        return bands
    start = previous = int(active[0])
    for row_value in active[1:]:
        row = int(row_value)
        if row - previous > max_band_gap:
            _append_band(bands, rows, start, previous, min_band_rows)
            start = row
        previous = row
    _append_band(bands, rows, start, int(previous), min_band_rows)
    return bands


def _append_band(
    bands: List[CaptionBand],
    rows: np.ndarray,
    start: int,
    stop: int,
    min_band_rows: int,
) -> None:
    if stop - start + 1 < min_band_rows:
        return
    bands.append(CaptionBand(start, stop, int(rows[start:stop + 1].sum())))


def ocr_engine() -> Any:
    """Return the process-wide OCR engine, creating it on first use.

    Engine creation costs about 0.24 to 0.37 s, so it is built once and reused
    by the download worker thread.  The import is inside the function so the
    mask, parser and agreement logic stay importable without OCR installed.
    """
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            from rapidocr_onnxruntime import RapidOCR

            _ENGINE = RapidOCR()
        return _ENGINE


def ocr_lines(
    image: Any,
    y_offset: int = 0,
    engine: Optional[Any] = None,
    scale: int = 1,
) -> List[CaptionLine]:
    """Run OCR over an RGB array and return its lines.

    The engine expects channel order BGR, so the array is reversed before it
    is handed over.  ``scale`` divides the coordinates back down when the array
    was enlarged for a re-read and ``y_offset`` then maps crop rows to the
    full frame, so every returned line sits in full-frame pixel space.
    """
    if scale < 1:
        raise ValueError("scale must be at least 1")
    array = np.asarray(image, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("expected an image with three channels")
    runner = engine if engine is not None else ocr_engine()
    results, _ = runner(array[:, :, ::-1])
    lines: List[CaptionLine] = []
    for entry in results or []:
        box, text, score = entry[0], entry[1], float(entry[2])
        points_x = [float(point[0]) / scale for point in box]
        points_y = [float(point[1]) / scale for point in box]
        lines.append(
            CaptionLine(
                text=str(text),
                confidence=score,
                x_min=min(points_x),
                x_max=max(points_x),
                y_min=min(points_y) + y_offset,
                y_max=max(points_y) + y_offset,
            )
        )
    return lines


def scale_image(array: np.ndarray, scale: int) -> np.ndarray:
    """Scale an RGB array with the filter used for every OCR re-read."""
    if scale == 1:
        return array
    image = Image.fromarray(array.astype(np.uint8))
    resized = image.resize((image.width * scale, image.height * scale), Image.LANCZOS)
    return np.asarray(resized)


def group_lines_by_band(
    lines: Sequence[CaptionLine],
    bands: Sequence[CaptionBand],
) -> List[List[CaptionLine]]:
    """Assign each line to the band it overlaps, ordered left to right."""
    groups: List[List[CaptionLine]] = [[] for _ in bands]
    for line in lines:
        if line.confidence < CAPTION_LINE_CONFIDENCE:
            continue
        for index, band in enumerate(bands):
            if line.overlaps(band):
                groups[index].append(line)
                break
    for group in groups:
        group.sort(key=lambda item: item.x_min)
    return groups


def band_text(group: Sequence[CaptionLine]) -> str:
    """Join the lines of one band; OCR splits long lines when scaled up."""
    return " ".join(line.text.strip() for line in group).strip()


def tolerant_text(text: str) -> str:
    """Apply the OCR confusion table to the numeric runs of ``text``.

    Applied blindly the table would corrupt words, since ``SC Pos`` would
    become ``5C P05``, so only runs that already hold a digit are rewritten.
    """

    def rewrite(match) -> str:
        token = match.group(0)
        if not any(char.isdigit() for char in token):
            return token
        return "".join(OCR_DIGIT_SUBSTITUTIONS.get(char, char) for char in token)

    return _NUMERIC_RUN_PATTERN.sub(rewrite, text)


def to_number(token: str) -> float:
    """Convert an OCR token to a number, tolerating digit confusions."""
    cleaned = token.strip().rstrip(",;")
    if not cleaned or not _NUMBER_PATTERN.match(cleaned):
        raise ValueError(f"not a number: {token!r}")
    mapped = "".join(OCR_DIGIT_SUBSTITUTIONS.get(char, char) for char in cleaned)
    return float(mapped)


@dataclass(frozen=True)
class CaptionRecord:
    """Everything one caption read produced, ready to cache as JSON."""

    path: str
    bands: List[CaptionBand]
    lines: List[CaptionLine]
    utc: Optional[datetime] = None
    mode_token: str = ""
    mode_confidence: float = 0.0
    exposure_seconds: Optional[float] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    max_counts: Optional[int] = None
    position_j2000: Optional[Tuple[float, float, float]] = None
    parse_ok: bool = False
    notes: List[str] = None  # type: ignore[assignment]
    read_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.notes is None:
            object.__setattr__(self, "notes", [])

    @property
    def has_caption(self) -> bool:
        return bool(self.bands)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "utc": self.utc.isoformat() if self.utc else None,
            "mode_token": self.mode_token,
            "mode_confidence": round(self.mode_confidence, 3),
            "exposure_seconds": self.exposure_seconds,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "max_counts": self.max_counts,
            "position_j2000": (
                list(self.position_j2000) if self.position_j2000 else None
            ),
            "parse_ok": self.parse_ok,
            "notes": list(self.notes),
            "read_seconds": round(self.read_seconds, 3),
            "bands": [band.to_dict() for band in self.bands],
            "lines": [line.to_dict() for line in self.lines],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CaptionRecord":
        utc_value = payload.get("utc")
        utc = None
        if utc_value:
            utc = datetime.fromisoformat(utc_value)
        position = payload.get("position_j2000")
        return cls(
            path=str(payload.get("path", "")),
            bands=[
                CaptionBand(int(b["top"]), int(b["bottom"]), int(b["pixels"]))
                for b in payload.get("bands", [])
            ],
            lines=[
                CaptionLine(
                    text=str(l["text"]),
                    confidence=float(l["confidence"]),
                    x_min=float(l["x_min"]),
                    x_max=float(l["x_max"]),
                    y_min=float(l["y_min"]),
                    y_max=float(l["y_max"]),
                )
                for l in payload.get("lines", [])
            ],
            utc=utc,
            mode_token=str(payload.get("mode_token", "")),
            mode_confidence=float(payload.get("mode_confidence", 0.0)),
            exposure_seconds=payload.get("exposure_seconds"),
            image_width=payload.get("image_width"),
            image_height=payload.get("image_height"),
            max_counts=payload.get("max_counts"),
            position_j2000=(
                tuple(float(value) for value in position) if position else None
            ),
            parse_ok=bool(payload.get("parse_ok", False)),
            notes=list(payload.get("notes", [])),
            read_seconds=float(payload.get("read_seconds", 0.0)),
        )


def _match_band(text: str):
    """Search the three caption patterns over one band text."""
    return (
        HEADER_PATTERN.search(text),
        PARAMETERS_PATTERN.search(text),
        POSITION_PATTERN.search(text),
    )


PARAMETER_NUMBER_GROUPS = ("exposure", "width", "height", "max_counts")
POSITION_NUMBER_GROUPS = ("x", "y", "z")
_CLEAN_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")
_TRAILING_CONFUSION = re.compile(r"[0-9OQDolIiBZg]")


def _unparsable_numbers(match, group_names: Sequence[str]) -> bool:
    """True when a numeric group cannot be turned into a number.

    Confusion characters inside a group are fine: :func:`to_number` maps them.
    Only a group that cannot be mapped counts against the match.
    """
    if match is None:
        return False
    for name in group_names:
        value = match.group(name)
        if value is None:
            continue
        try:
            to_number(value)
        except ValueError:
            return True
    return False


def _truncated(match, text: str) -> bool:
    """True when a numeric match stops in front of a confusion character.

    ``Max Counts=6Q18`` matched strictly gives the group ``6``, which on its
    own looks clean: the OCR confusion sits just past the end of the match, so
    the only way to see it is to look at what follows.
    """
    if match is None:
        return False
    rest = text[match.end():match.end() + 1]
    return bool(rest) and bool(_TRAILING_CONFUSION.fullmatch(rest))


def _match_score(matches, text: str) -> int:
    """Score a band's matches, penalising numbers that are wrong or truncated."""
    score = 0
    header, parameters, position = matches
    if header is not None:
        score += 2
    if parameters is not None:
        score += 2
        if _unparsable_numbers(parameters, PARAMETER_NUMBER_GROUPS) or _truncated(
            parameters, text
        ):
            score -= 1
    if position is not None:
        score += 2
        if _unparsable_numbers(position, POSITION_NUMBER_GROUPS) or _truncated(
            position, text
        ):
            score -= 1
    return score


def parse_caption_lines(
    groups: Sequence[Sequence[CaptionLine]],
    path: str = "",
    bands: Optional[Sequence[CaptionBand]] = None,
) -> CaptionRecord:
    """Parse the three caption fields out of the grouped OCR lines."""
    band_list = list(bands or [])
    all_lines = [line for group in groups for line in group]
    notes: List[str] = []
    utc: Optional[datetime] = None
    mode_token = ""
    mode_confidence = 0.0
    exposure: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    max_counts: Optional[int] = None
    position: Optional[Tuple[float, float, float]] = None

    for index, group in enumerate(groups):
        if not group:
            continue
        raw_text = band_text(group)
        confidence = min(line.confidence for line in group)
        strict = _match_band(raw_text)
        tolerant_text_ = tolerant_text(raw_text)
        tolerant = _match_band(tolerant_text_)
        if _match_score(tolerant, tolerant_text_) > _match_score(strict, raw_text):
            strict = tolerant
            notes.append(f"band {index}: digits normalised")
        header, match, position_match = strict
        if header is not None:
            utc = _parse_utc(header.group(1), header.group(2))
            if utc is None:
                notes.append(f"band {index}: unreadable date or time")
            continue
        if match is not None:
            mode_token = match.group("mode")
            mode_confidence = confidence
            try:
                exposure = to_number(match.group("exposure"))
                max_counts = int(to_number(match.group("max_counts")))
                width = int(to_number(match.group("width")))
                height = int(to_number(match.group("height")))
            except ValueError as error:
                notes.append(f"band {index}: {error}")
        if position_match is not None:
            try:
                position = tuple(
                    to_number(position_match.group(name)) for name in ("x", "y", "z")
                )  # type: ignore[assignment]
            except ValueError as error:
                notes.append(f"position: {error}")

    parse_ok = utc is not None and position is not None and max_counts is not None
    if utc is None:
        notes.append("no header line")
    if position is None:
        notes.append("no SC Pos line")
    if max_counts is None:
        notes.append("no Max Counts value")
    return CaptionRecord(
        path=path,
        bands=band_list,
        lines=all_lines,
        utc=utc,
        mode_token=mode_token,
        mode_confidence=mode_confidence,
        exposure_seconds=exposure,
        image_width=width,
        image_height=height,
        max_counts=max_counts,
        position_j2000=position,
        parse_ok=parse_ok,
        notes=notes,
    )


def _parse_utc(date_part: str, time_part: str) -> Optional[datetime]:
    try:
        stamp = datetime.strptime(f"{date_part}T{time_part}", "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None
    return stamp.replace(tzinfo=timezone.utc)


def read_caption(
    path: Path,
    engine: Optional[Any] = None,
    escalation: bool = True,
) -> CaptionRecord:
    """Read one quick-look PNG caption: mask, OCR, parse and one escalation."""
    started = time.perf_counter()
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"))
    bands = caption_bands(caption_mask(array))
    if not bands:
        return CaptionRecord(
            path=str(path),
            bands=[],
            lines=[],
            notes=["no caption band"],
            read_seconds=time.perf_counter() - started,
        )
    lines = ocr_lines(array, engine=engine)
    groups = group_lines_by_band(lines, bands)
    record = parse_caption_lines(groups, str(path), bands)
    if not record.parse_ok and escalation:
        top = bands[0].top
        bottom = bands[-1].bottom
        crop = scale_image(array[top:bottom + 1], CAPTION_ESCALATION_SCALE)
        second_lines = ocr_lines(
            crop, y_offset=top, engine=engine, scale=CAPTION_ESCALATION_SCALE
        )
        second_groups = group_lines_by_band(second_lines, bands)
        second = parse_caption_lines(second_groups, str(path), bands)
        if second.parse_ok:
            return replace(
                second,
                notes=list(second.notes)
                + [f"parsed after x{CAPTION_ESCALATION_SCALE} re-read"],
                read_seconds=time.perf_counter() - started,
            )
        return replace(
            record,
            notes=list(record.notes)
            + [f"x{CAPTION_ESCALATION_SCALE} re-read did not parse either"],
            read_seconds=time.perf_counter() - started,
        )
    return replace(record, read_seconds=time.perf_counter() - started)


CAPTION_CACHE_FILENAME = "caption.json"
# Version 2: the header parser learned to tolerate punctuation where
# the printed caption carries a space (fix e1f97eb), so records read by
# the version 1 parser must be re-read once after the upgrade instead
# of being reused with their unparsed headers.
CAPTION_CACHE_VERSION = 2

SUMMARY_FIELDS = (
    "utc",
    "mode_token",
    "exposure_seconds",
    "image_width",
    "image_height",
    "max_counts",
    "position_j2000",
    "parse_ok",
)


class CaptionCache:
    """The day folder's ``caption.json``, keyed by name plus file identity.

    Frames are validated and reused across downloads, so every entry stores
    the modification time and size of the PNG it was read from: a changed
    identity re-runs the read once.  Saving is atomic, the way the manifest
    and the video sidecar are written.
    """

    def __init__(self, day_dir: Path):
        self.day_dir = Path(day_dir)
        self.path = self.day_dir / CAPTION_CACHE_FILENAME
        self._frames: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            with self.path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        if payload.get("version") != CAPTION_CACHE_VERSION:
            return
        frames = payload.get("frames")
        if isinstance(frames, dict):
            self._frames = frames

    @staticmethod
    def _identity(path: Path) -> Dict[str, int]:
        status = path.stat()
        return {"mtime_ns": int(status.st_mtime_ns), "size": int(status.st_size)}

    def record_for(self, path: Path) -> Optional[Dict[str, Any]]:
        """Return the cached record for ``path`` when the identity matches."""
        entry = self._frames.get(Path(path).name)
        if not isinstance(entry, dict):
            return None
        try:
            identity = self._identity(path)
        except OSError:
            return None
        if entry.get("identity") != identity:
            return None
        record = entry.get("record")
        return record if isinstance(record, dict) else None

    def read(self, path: Path, engine: Optional[Any] = None) -> Dict[str, Any]:
        """Return the caption record, running OCR only when the cache is cold."""
        path = Path(path)
        cached = self.record_for(path)
        if cached is not None:
            return cached
        identity = self._identity(path)
        record = read_caption(path, engine=engine).to_dict()
        self._frames[path.name] = {"identity": identity, "record": record}
        self._save()
        return record

    def _save(self) -> None:
        self.day_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".part")
        payload = {"version": CAPTION_CACHE_VERSION, "frames": self._frames}
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)


def caption_summary(record: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return the small per-frame subset the player reads from frame meta."""
    if not record:
        return None
    return {name: record.get(name) for name in SUMMARY_FIELDS}


def slot_caption_summaries(
    selected: Dict[int, Dict[str, Any]],
    records_by_name: Dict[str, Dict[str, Any]],
    samples: int,
) -> List[Optional[Dict[str, Any]]]:
    """Align caption summaries with slot indices for ``frame_meta.json``.

    ``selected`` maps slot index to catalogue product the way the data layer
    returns it; a slot without a product (or without a cached caption) is
    ``None``, so a reader tells an empty slot from an unread frame.
    """
    summaries: List[Optional[Dict[str, Any]]] = []
    for slot in range(samples):
        product = selected.get(slot)
        if product is None:
            summaries.append(None)
            continue
        summaries.append(
            caption_summary(records_by_name.get(product["filename"]))
        )
    return summaries


@lru_cache(maxsize=512)
def j2000_to_itrs_matrix(timestamp: datetime) -> Tuple[float, ...]:
    """Return the 3x3 rotation from J2000 to Earth-fixed ITRS, row major.

    Only the rotation is used.  GCRS is geocentric, so transforming the three
    basis vectors gives a rotation with no translation; treating a J2000 vector
    as a barycentric position instead would add about 1.47e8 km and is the
    mistake this function exists to avoid.
    """
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    with iers.conf.set_temp("auto_download", False):
        instant = Time(timestamp, scale="utc")
        basis = np.eye(3, dtype=float)
        frame = GCRS(CartesianRepresentation(basis.T * u.km), obstime=instant)
        matrix = frame.transform_to(ITRS(obstime=instant)).cartesian.xyz.to_value(u.km)
    array = np.asarray(matrix, dtype=float)
    return tuple(float(value) for value in array.reshape(9))


def rotate_j2000_to_itrs(vector: Sequence[float], timestamp: datetime) -> np.ndarray:
    """Apply the rotation-only transform of :func:`j2000_to_itrs_matrix`."""
    matrix = np.array(j2000_to_itrs_matrix(timestamp), dtype=float).reshape(3, 3)
    return matrix @ np.asarray(vector, dtype=float)


@dataclass(frozen=True)
class SubSatellitePoint:
    """Geocentric sub-satellite point and Earth-centre distance."""

    latitude_deg: float
    longitude_deg: float
    range_km: float


def subsatellite_from_itrs(vector: Sequence[float]) -> SubSatellitePoint:
    array = np.asarray(vector, dtype=float)
    horizontal = math.hypot(float(array[0]), float(array[1]))
    distance = float(np.linalg.norm(array))
    return SubSatellitePoint(
        latitude_deg=math.degrees(math.atan2(float(array[2]), horizontal)),
        longitude_deg=math.degrees(math.atan2(float(array[1]), float(array[0]))),
        range_km=distance,
    )


def subsatellite_from_j2000(
    vector: Sequence[float],
    timestamp: datetime,
) -> SubSatellitePoint:
    """Sub-satellite point of a J2000 vector, rotated without translation."""
    return subsatellite_from_itrs(rotate_j2000_to_itrs(vector, timestamp))


def wrap_longitude(delta_deg: float) -> float:
    """Bring a longitude difference into [-180, 180]."""
    value = (delta_deg + 180.0) % 360.0 - 180.0
    return value


@dataclass(frozen=True)
class Agreement:
    """The four bulb states and the differences that produced one."""

    state: str
    latitude_delta_deg: Optional[float] = None
    longitude_delta_deg: Optional[float] = None
    range_fraction_delta: Optional[float] = None
    detail: str = ""

    @property
    def colour(self) -> str:
        return BULB_COLOURS[self.state]

    @property
    def word(self) -> str:
        return BULB_WORDS[self.state]


def compare_caption(
    record: Optional[CaptionRecord],
    orbit_point: Optional[SubSatellitePoint],
    lat_lon_threshold: float = AGREE_LAT_LON_DEG,
    range_fraction_threshold: float = AGREE_RANGE_FRACTION,
) -> Agreement:
    """Decide the bulb state from a caption record and the orbit point.

    Grey covers everything the check could not run on: OCR did not run, the
    caption did not parse, or no orbit sample covers the frame time.
    """
    if record is None:
        return Agreement(STATE_UNKNOWN, detail="no caption read")
    if not record.bands:
        return Agreement(STATE_NO_CAPTION, detail="no caption band found")
    if not record.parse_ok or record.position_j2000 is None or record.utc is None:
        return Agreement(
            STATE_NO_CAPTION,
            detail="caption found but not parsed: " + "; ".join(record.notes),
        )
    if orbit_point is None:
        return Agreement(STATE_UNKNOWN, detail="no orbit sample for the frame time")
    caption_point = subsatellite_from_j2000(record.position_j2000, record.utc)
    latitude_delta = caption_point.latitude_deg - orbit_point.latitude_deg
    longitude_delta = wrap_longitude(caption_point.longitude_deg - orbit_point.longitude_deg)
    if orbit_point.range_km:
        range_fraction = abs(caption_point.range_km - orbit_point.range_km) / orbit_point.range_km
    else:
        range_fraction = float("inf")
    inside = (
        abs(latitude_delta) <= lat_lon_threshold
        and abs(longitude_delta) <= lat_lon_threshold
        and range_fraction <= range_fraction_threshold
    )
    detail = (
        f"lat {latitude_delta:+.4f} deg, lon {longitude_delta:+.4f} deg, "
        f"range {range_fraction * 100.0:.3f}%"
    )
    return Agreement(
        STATE_AGREE if inside else STATE_DISAGREE,
        latitude_delta_deg=latitude_delta,
        longitude_delta_deg=longitude_delta,
        range_fraction_delta=range_fraction,
        detail=detail,
    )


def agreement_record(
    record: Dict[str, Any], orbit_point: Optional[SubSatellitePoint]
) -> Dict[str, Any]:
    """Agreement state and detail for one cached caption record dict."""
    agreement = compare_caption(CaptionRecord.from_dict(record), orbit_point)
    return {"state": agreement.state, "detail": agreement.detail}


# --- MAG quick-look printed text (issue #34) ---------------------------------

# Reader defaults.  MAG_LINE_CONFIDENCE is the lowest OCR confidence a line
# may have to be used (0.40, the floor CAPTION_LINE_CONFIDENCE also uses; the
# lines measured on the 24 h fixture are 0.67 to 0.94).
# MAG_YLABEL_MAX_WIDTH_FRACTION: a y-axis label ends within this fraction of
# the image width from the left edge (0.15; measured labels end at 486 px of
# 4000).  MAG_RECORD_DECIMALS: decimals kept when a reading is stored.
MAG_LINE_CONFIDENCE = 0.40
MAG_YLABEL_MAX_WIDTH_FRACTION = 0.15
MAG_RECORD_DECIMALS = 3

MAG_WINDOW_PATTERN = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})\s+(\d{2}):(\d{2}):(\d{2})"
    r"\s*[-\u2013\u2014]\s*"
    r"(\d{4})-(\d{2})-(\d{2})\s+(\d{2}):(\d{2}):(\d{2})"
)
MAG_HOUR_LABEL_PATTERN = re.compile(r"^\d{1,2}:\d{2}$")
MAG_Y_LABEL_PATTERN = re.compile(r"^[-+]?\d+(?:\.\d+)?$")
MAG_UNIT_LABEL = "(nt)"


@dataclass(frozen=True)
class MagReading:
    """The printed text of one MAG quick-look plot, with its confidences."""

    window_begin: Optional[datetime]
    window_end: Optional[datetime]
    window_confidence: Optional[float]
    hour_labels: Tuple[CaptionLine, ...]
    unit_labels: Tuple[CaptionLine, ...]
    y_labels: Tuple[CaptionLine, ...]

    @property
    def window_found(self) -> bool:
        return self.window_begin is not None and self.window_end is not None

    def to_dict(self) -> Dict[str, Any]:
        window = None
        if self.window_found:
            window = {
                "begin": self.window_begin.isoformat(),
                "end": self.window_end.isoformat(),
                "confidence": round(
                    self.window_confidence or 0.0, MAG_RECORD_DECIMALS
                ),
            }
        return {
            "window": window,
            "hour_labels": [line.to_dict() for line in self.hour_labels],
            "unit_labels": [line.to_dict() for line in self.unit_labels],
            "y_labels": [line.to_dict() for line in self.y_labels],
        }


def _parse_mag_window(text: str) -> Optional[Tuple[datetime, datetime]]:
    match = MAG_WINDOW_PATTERN.search(text)
    if match is None:
        return None
    values = [int(value) for value in match.groups()]
    half = len(values) // 2
    try:
        begin = datetime(*values[:half], tzinfo=timezone.utc)
        end = datetime(*values[half:], tzinfo=timezone.utc)
    except ValueError:
        return None
    if end <= begin:
        return None
    return begin, end


def parse_mag_lines(lines: Sequence[CaptionLine], image_width: int) -> MagReading:
    """Sort OCR lines of a MAG plot into window, hour, unit and y labels.

    Lines below ``MAG_LINE_CONFIDENCE`` are ignored.  A y-axis label is a
    numeric line whose right edge lies within ``MAG_YLABEL_MAX_WIDTH_FRACTION``
    of the image width.  Nothing here raises on unreadable text: a missing
    piece is simply absent from the reading.
    """
    window = None
    window_confidence = None
    hours: List[CaptionLine] = []
    units: List[CaptionLine] = []
    y_labels: List[CaptionLine] = []
    limit = float(image_width) * MAG_YLABEL_MAX_WIDTH_FRACTION
    for line in lines:
        if line.confidence < MAG_LINE_CONFIDENCE:
            continue
        text = tolerant_text(line.text.strip())
        if window is None:
            parsed = _parse_mag_window(text)
            if parsed is not None:
                window = parsed
                window_confidence = line.confidence
                continue
        compact = text.replace(" ", "")
        if compact.lower() == MAG_UNIT_LABEL:
            units.append(line)
        elif MAG_HOUR_LABEL_PATTERN.match(compact):
            hours.append(line)
        elif MAG_Y_LABEL_PATTERN.match(compact) and line.x_max <= limit:
            y_labels.append(line)
    hours.sort(key=lambda item: item.x_min)
    units.sort(key=lambda item: item.y_min)
    y_labels.sort(key=lambda item: item.y_min)
    return MagReading(
        window_begin=window[0] if window else None,
        window_end=window[1] if window else None,
        window_confidence=window_confidence,
        hour_labels=tuple(hours),
        unit_labels=tuple(units),
        y_labels=tuple(y_labels),
    )


def read_mag(path: Path, engine: Optional[Any] = None) -> MagReading:
    """Run OCR over a MAG quick-look PNG and return its printed text."""
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"))
    lines = ocr_lines(array, engine=engine)
    return parse_mag_lines(lines, array.shape[1])


# --- MAG printed window against the assumed coverage (issue #34) -------------

# Two window ends agree when they differ by at most this many seconds (60;
# the printed and the assumed window of the fixture differ by 0 s).
MAG_WINDOW_TOLERANCE_SECONDS = 60.0
WINDOW_MATCH = "match"
WINDOW_MISMATCH = "mismatch"
WINDOW_UNKNOWN = "unknown"
MAG_WINDOW_STATES = (WINDOW_MATCH, WINDOW_MISMATCH, WINDOW_UNKNOWN)

MAG_FILENAME_WINDOW_PATTERN = re.compile(
    r"_(\d{8})T(\d{4})-(\d{8})T(\d{4})(?=[_.])"
)
MAG_FILENAME_TIME_FORMAT = "%Y%m%d%H%M"


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _format_window(begin: datetime, end: datetime) -> str:
    stamp = "%Y-%m-%d %H:%M:%S"
    return "%s to %s UTC" % (begin.strftime(stamp), end.strftime(stamp))


def filename_window(name: str) -> Optional[Tuple[datetime, datetime]]:
    """Coverage window written in a two-hour MAG quick-look file name.

    ``SMILE_MAG_QL_02H_20261201T0200-20261201T0400_V02.png`` covers 02:00 to
    04:00 UTC.  The 24 h names carry only a date, so they return ``None``.
    """
    match = MAG_FILENAME_WINDOW_PATTERN.search(name or "")
    if match is None:
        return None
    begin_day, begin_clock, end_day, end_clock = match.groups()
    try:
        begin = datetime.strptime(begin_day + begin_clock, MAG_FILENAME_TIME_FORMAT)
        end = datetime.strptime(end_day + end_clock, MAG_FILENAME_TIME_FORMAT)
    except ValueError:
        return None
    begin = begin.replace(tzinfo=timezone.utc)
    end = end.replace(tzinfo=timezone.utc)
    if end <= begin:
        return None
    return begin, end


@dataclass(frozen=True)
class MagWindow:
    """The coverage window the app assumes, beside the windows it can read.

    ``state`` is ``match`` when every available source agrees with the assumed
    window, ``mismatch`` when one differs, and ``unknown`` when no source could
    be read.  The record only reports: it never changes a product time.
    """

    assumed_begin: datetime
    assumed_end: datetime
    printed_begin: Optional[datetime]
    printed_end: Optional[datetime]
    printed_confidence: Optional[float]
    filename_begin: Optional[datetime]
    filename_end: Optional[datetime]
    state: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        def span(begin, end, **extra):
            if begin is None or end is None:
                return None
            result = {"begin": begin.isoformat(), "end": end.isoformat()}
            result.update(extra)
            return result

        confidence = self.printed_confidence
        return {
            "assumed": span(self.assumed_begin, self.assumed_end),
            "printed": span(
                self.printed_begin,
                self.printed_end,
                confidence=(
                    None
                    if confidence is None
                    else round(confidence, MAG_RECORD_DECIMALS)
                ),
            ),
            "filename": span(self.filename_begin, self.filename_end),
            "state": self.state,
            "detail": self.detail,
        }


def compare_mag_window(
    assumed_begin: datetime,
    assumed_end: datetime,
    reading: Optional[MagReading] = None,
    filename: str = "",
    tolerance_seconds: float = MAG_WINDOW_TOLERANCE_SECONDS,
    read_error: Optional[str] = None,
) -> MagWindow:
    """Compare the assumed product window with the printed and file-name ones.

    Each source that could be read is compared with the assumed window at both
    ends, within ``tolerance_seconds``.  A naive datetime counts as UTC.
    """
    begin = _as_utc(assumed_begin)
    end = _as_utc(assumed_end)
    printed = None
    if reading is not None and reading.window_found:
        printed = (_as_utc(reading.window_begin), _as_utc(reading.window_end))
    named = filename_window(filename)

    confirmed: List[str] = []
    differences: List[str] = []
    for label, found in (("printed", printed), ("file name", named)):
        if found is None:
            continue
        offset = max(
            abs((found[0] - begin).total_seconds()),
            abs((found[1] - end).total_seconds()),
        )
        if offset > tolerance_seconds:
            differences.append(
                "%s window %s differs from the assumed %s"
                % (label, _format_window(*found), _format_window(begin, end))
            )
        else:
            confirmed.append(label)

    if differences:
        state = WINDOW_MISMATCH
        detail = "; ".join(differences)
    elif confirmed:
        state = WINDOW_MATCH
        detail = "assumed window confirmed by the %s" % " and ".join(confirmed)
    else:
        state = WINDOW_UNKNOWN
        detail = "no printed or file name window could be read"
        if read_error:
            detail += " (%s)" % read_error
    return MagWindow(
        assumed_begin=begin,
        assumed_end=end,
        printed_begin=printed[0] if printed else None,
        printed_end=printed[1] if printed else None,
        printed_confidence=reading.window_confidence if printed else None,
        filename_begin=named[0] if named else None,
        filename_end=named[1] if named else None,
        state=state,
        detail=detail,
    )


def mag_window_note(window: MagWindow) -> Optional[str]:
    """Status-line text for a window check, or ``None`` when nothing was read."""
    if window.state == WINDOW_MISMATCH:
        return "window mismatch: " + window.detail
    if window.state == WINDOW_MATCH:
        return "window verified"
    return None


# --- MAG hour labels against the gridline calibration (issue #34) ------------

# MAG_TICK_TOLERANCE_PX: largest allowed difference between a gap of hour
# labels and the matching gridline gap (10 px; 2.0 px measured on the
# fixture, where the gridline gap is 387.5 px).  MAG_HOURS_TOLERANCE: two
# hour steps are equal within this many hours.  The last two are calendar
# facts.
MAG_TICK_TOLERANCE_PX = 10.0
MAG_HOURS_TOLERANCE = 1e-6
HOURS_PER_DAY = 24.0
MINUTES_PER_HOUR = 60.0


def _label_hours(text: str) -> Optional[float]:
    compact = tolerant_text(text.strip()).replace(" ", "")
    if not MAG_HOUR_LABEL_PATTERN.match(compact):
        return None
    hours, minutes = (int(part) for part in compact.split(":"))
    if hours >= HOURS_PER_DAY or minutes >= MINUTES_PER_HOUR:
        return None
    return hours + minutes / MINUTES_PER_HOUR


def _mean_spacing(positions: Sequence[float]) -> Optional[float]:
    if len(positions) < 2:
        return None
    return (positions[-1] - positions[0]) / (len(positions) - 1)


def infer_hours_per_tick(labels: Sequence[CaptionLine]) -> Optional[float]:
    """Hours between neighbouring hour labels, or ``None`` when irregular.

    The labels are taken left to right; a step past midnight wraps, so
    ``21:00`` followed by ``00:00`` is three hours.
    """
    ordered = sorted(labels, key=lambda item: item.x_min)
    values = [_label_hours(item.text) for item in ordered]
    if len(values) < 2 or any(value is None for value in values):
        return None
    steps = [(b - a) % HOURS_PER_DAY for a, b in zip(values, values[1:])]
    if max(steps) - min(steps) > MAG_HOURS_TOLERANCE:
        return None
    return steps[0]


@dataclass(frozen=True)
class HourAxisCheck:
    """How the printed hour labels compare with the gridline calibration.

    ``state`` is ``agree``, ``disagree`` or ``unknown``.  The check only
    reports: the gridline calibration stays the one the app plots with.
    """

    label_count: int
    tick_count: int
    count_ok: bool
    label_spacing_px: Optional[float]
    tick_spacing_px: Optional[float]
    max_spacing_difference_px: Optional[float]
    spacing_ok: Optional[bool]
    inferred_hours_per_tick: Optional[float]
    hours_ok: Optional[bool]
    state: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        def rounded(value):
            return None if value is None else round(value, MAG_RECORD_DECIMALS)

        return {
            "label_count": self.label_count,
            "tick_count": self.tick_count,
            "count_ok": self.count_ok,
            "label_spacing_px": rounded(self.label_spacing_px),
            "tick_spacing_px": rounded(self.tick_spacing_px),
            "max_spacing_difference_px": rounded(self.max_spacing_difference_px),
            "spacing_ok": self.spacing_ok,
            "inferred_hours_per_tick": rounded(self.inferred_hours_per_tick),
            "hours_ok": self.hours_ok,
            "state": self.state,
            "detail": self.detail,
        }


def check_hour_axis(
    labels: Sequence[CaptionLine],
    gridlines: Sequence[float],
    expected_hours_per_tick: float,
    tolerance_px: float = MAG_TICK_TOLERANCE_PX,
) -> HourAxisCheck:
    """Cross-check the hour labels with the gridline columns of a MAG plot.

    Three rules: the label count equals the gridline count; each gap between
    label centres equals the matching gridline gap within ``tolerance_px``;
    and the labels step by ``expected_hours_per_tick`` hours.
    """
    ordered = sorted(labels, key=lambda item: item.x_min)
    centres = [(item.x_min + item.x_max) / 2.0 for item in ordered]
    ticks = sorted(float(column) for column in gridlines)
    count_ok = len(centres) == len(ticks)
    problems: List[str] = []
    if not count_ok:
        problems.append(
            "%d hour labels but %d gridlines" % (len(centres), len(ticks))
        )

    max_difference = None
    spacing_ok = None
    if count_ok and len(ticks) >= 2:
        gaps = [
            abs((c2 - c1) - (t2 - t1))
            for c1, c2, t1, t2 in zip(centres, centres[1:], ticks, ticks[1:])
        ]
        max_difference = max(gaps)
        spacing_ok = max_difference <= tolerance_px
        if not spacing_ok:
            problems.append(
                "label spacing differs from gridline spacing by up to %.1f px "
                "(tolerance %.1f px)" % (max_difference, tolerance_px)
            )

    inferred = None
    hours_ok = None
    if len(ordered) >= 2:
        inferred = infer_hours_per_tick(ordered)
        hours_ok = (
            inferred is not None
            and abs(inferred - expected_hours_per_tick) <= MAG_HOURS_TOLERANCE
        )
        if inferred is None:
            problems.append("hour labels do not step evenly")
        elif not hours_ok:
            problems.append(
                "labels step %.4g h per tick, expected %.4g h"
                % (inferred, expected_hours_per_tick)
            )

    if not ordered or not ticks:
        state = STATE_UNKNOWN
        detail = "no hour labels or no gridlines to compare"
    elif problems:
        state = STATE_DISAGREE
        detail = "; ".join(problems)
    else:
        state = STATE_AGREE
        detail = (
            "%d hour labels match %d gridlines within %.1f px at %.4g h per tick"
            % (len(ordered), len(ticks), tolerance_px, expected_hours_per_tick)
        )
    return HourAxisCheck(
        label_count=len(ordered),
        tick_count=len(ticks),
        count_ok=count_ok,
        label_spacing_px=_mean_spacing(centres),
        tick_spacing_px=_mean_spacing(ticks),
        max_spacing_difference_px=max_difference,
        spacing_ok=spacing_ok,
        inferred_hours_per_tick=inferred,
        hours_ok=hours_ok,
        state=state,
        detail=detail,
    )


# --- MAG y-axis labels grouped by panel band (issue #34) ---------------------

# Panel bands.  A pixel is dark below MAG_SPINE_DARK_LEVEL (130, as in
# gridline_columns); a spine row is dark across more than
# MAG_SPINE_ROW_FRACTION of the width (0.7, as there); rows closer than
# MAG_SPINE_ROW_GAP form one spine (3 px).  A panel shorter than
# MAG_PANEL_MIN_HEIGHT_PX is rejected (100 px; the fixture panels are
# 337 px).  MAG_PANEL_LABEL_MARGIN_PX widens a band for tick labels that
# straddle a spine (20 px; the fixture panels are 66 px apart).
MAG_SPINE_DARK_LEVEL = 130
MAG_SPINE_ROW_FRACTION = 0.7
MAG_SPINE_ROW_GAP = 3
MAG_PANEL_MIN_HEIGHT_PX = 100
MAG_PANEL_LABEL_MARGIN_PX = 20
RGB_CHANNELS = 3


def panel_bands(array: np.ndarray) -> List[Tuple[int, int]]:
    """Pixel rows ``(top, bottom)`` of each MAG panel, from its horizontal spines.

    A spine is a run of rows that is dark across more than
    ``MAG_SPINE_ROW_FRACTION`` of the width.  Each panel owns two spines, its
    top and its bottom, so an odd count, or a panel shorter than
    ``MAG_PANEL_MIN_HEIGHT_PX``, means the bands cannot be trusted and the
    result is empty.
    """
    width = array.shape[1]
    dark = array[:, :, :RGB_CHANNELS].max(axis=2) < MAG_SPINE_DARK_LEVEL
    rows = np.flatnonzero(dark.sum(axis=1) > width * MAG_SPINE_ROW_FRACTION)
    spines: List[List[int]] = []
    for row in rows:
        row = int(row)
        if spines and row - spines[-1][1] <= MAG_SPINE_ROW_GAP:
            spines[-1][1] = row
        else:
            spines.append([row, row])
    if len(spines) < 2 or len(spines) % 2:
        return []
    bands = [
        (spines[index][0], spines[index + 1][1])
        for index in range(0, len(spines), 2)
    ]
    if any(bottom - top < MAG_PANEL_MIN_HEIGHT_PX for top, bottom in bands):
        return []
    return bands


@dataclass(frozen=True)
class MagPanelLabels:
    """The printed y-axis text that falls inside one panel band."""

    top: int
    bottom: int
    y_labels: Tuple[CaptionLine, ...]
    unit_labels: Tuple[CaptionLine, ...]


@dataclass(frozen=True)
class MagYLabels:
    """Y-axis value labels and unit labels grouped by panel band.

    The record only annotates: values are never rescaled or converted.  When
    the bands or the unit labels do not resolve cleanly, ``notes`` says why and
    ``ambiguous`` is true; nothing is guessed.
    """

    panels: Tuple[MagPanelLabels, ...]
    unassigned_y_labels: Tuple[CaptionLine, ...]
    unassigned_unit_labels: Tuple[CaptionLine, ...]
    notes: Tuple[str, ...]

    @property
    def ambiguous(self) -> bool:
        return bool(self.notes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "panels": [
                {
                    "top": panel.top,
                    "bottom": panel.bottom,
                    "y_labels": [line.to_dict() for line in panel.y_labels],
                    "unit_labels": [line.to_dict() for line in panel.unit_labels],
                }
                for panel in self.panels
            ],
            "unassigned_y_labels": [
                line.to_dict() for line in self.unassigned_y_labels
            ],
            "unassigned_unit_labels": [
                line.to_dict() for line in self.unassigned_unit_labels
            ],
            "ambiguous": self.ambiguous,
            "notes": list(self.notes),
        }


def _panel_index(
    line: CaptionLine, bands: Sequence[Tuple[int, int]], margin_px: float
) -> Optional[int]:
    centre = (line.y_min + line.y_max) / 2.0
    best: Optional[Tuple[float, int]] = None
    for index, (top, bottom) in enumerate(bands):
        if top - margin_px <= centre <= bottom + margin_px:
            distance = abs(centre - (top + bottom) / 2.0)
            if best is None or distance < best[0]:
                best = (distance, index)
    return None if best is None else best[1]


def group_y_labels(
    reading: MagReading,
    bands: Sequence[Tuple[int, int]],
    margin_px: float = MAG_PANEL_LABEL_MARGIN_PX,
) -> MagYLabels:
    """Group the y-axis value and unit labels of a reading by panel band.

    A label belongs to the band whose span, widened by ``margin_px`` for the
    tick labels that straddle a spine, contains its vertical centre; the
    nearest band wins when spans overlap.  The number of unit labels is never
    used to infer the number of panels.
    """
    y_by_panel: List[List[CaptionLine]] = [[] for _ in bands]
    unit_by_panel: List[List[CaptionLine]] = [[] for _ in bands]
    loose_y: List[CaptionLine] = []
    loose_units: List[CaptionLine] = []
    for source, targets, loose in (
        (reading.y_labels, y_by_panel, loose_y),
        (reading.unit_labels, unit_by_panel, loose_units),
    ):
        for line in source:
            index = _panel_index(line, bands, margin_px)
            if index is None:
                loose.append(line)
            else:
                targets[index].append(line)

    notes: List[str] = []
    if not bands:
        notes.append("panel bands could not be resolved from the spines")
    if loose_y or loose_units:
        notes.append(
            "%d y labels and %d unit labels lie outside every panel"
            % (len(loose_y), len(loose_units))
        )
    if bands:
        units = sum(len(group) for group in unit_by_panel)
        if units != len(bands):
            missing = [
                str(index + 1) for index, group in enumerate(unit_by_panel) if not group
            ]
            notes.append(
                "%d unit labels for %d panels (no unit label in panel %s)"
                % (units, len(bands), ", ".join(missing) or "none")
            )
        for index, group in enumerate(unit_by_panel):
            if len(group) > 1:
                notes.append(
                    "panel %d has %d unit labels" % (index + 1, len(group))
                )
    panels = tuple(
        MagPanelLabels(
            top=top,
            bottom=bottom,
            y_labels=tuple(sorted(y_by_panel[index], key=lambda item: item.y_min)),
            unit_labels=tuple(
                sorted(unit_by_panel[index], key=lambda item: item.y_min)
            ),
        )
        for index, (top, bottom) in enumerate(bands)
    )
    return MagYLabels(
        panels=panels,
        unassigned_y_labels=tuple(loose_y),
        unassigned_unit_labels=tuple(loose_units),
        notes=tuple(notes),
    )


def mag_y_labels_note(record: MagYLabels) -> str:
    """Status-line text for the y-axis annotations of one MAG plot."""
    labels = sum(len(panel.y_labels) for panel in record.panels)
    units = sum(len(panel.unit_labels) for panel in record.panels)
    text = "y axis: %d labels in %d panels, %d unit labels" % (
        labels,
        len(record.panels),
        units,
    )
    if record.notes:
        text += "; " + "; ".join(record.notes)
    return text
