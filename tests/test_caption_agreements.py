"""Offline checks for the time source of the download caption agreement.

Regression for issue #33: the orbit sample of a frame must be taken at
the UTC printed in the caption itself.  The video-layout slot estimate
can be tens of minutes away from the real frame time, and on a fast
orbit that produced a systematic false disagreement on real data.
"""

import unittest
from datetime import date, datetime, timedelta, timezone

import numpy as np

import smile_caption as caption
import smile_uvi as uvi
from smile_orbit import (
    ORBIT_DAY_SECONDS, earth_fixed_from_gse, position_at_seconds,
)


DAY = date(2026, 12, 2)
DAY_START = datetime(2026, 12, 2, tzinfo=timezone.utc)


def make_track():
    """Linear GSE track moving 40000 km per hour along Y.

    Half an hour of layout-estimate error then moves the sub-satellite
    point by many degrees, far outside the 0.10 degree agreement box.
    """
    points = []
    seconds = 0.0
    while seconds <= 86400.0:
        y = 60000.0 + (40000.0 / 3600.0) * seconds
        points.append([seconds, 70000.0, y, 0.0])
        seconds += 1800.0
    return {"date": DAY.isoformat(), "points": points, "gaps": []}


def parsed_record(track, timestamp):
    """Caption record whose J2000 position equals the track position at
    the given instant, so the agreement at that instant must be green."""
    seconds = (timestamp - DAY_START).total_seconds()
    position_gse = position_at_seconds(track, seconds)
    rotation = np.asarray(
        earth_fixed_from_gse(timestamp), dtype=float
    ).reshape(3, 3)
    itrs = rotation @ np.asarray(position_gse, dtype=float)
    j2000_matrix = np.asarray(
        caption.j2000_to_itrs_matrix(timestamp), dtype=float
    ).reshape(3, 3)
    position_j2000 = np.linalg.solve(j2000_matrix, itrs)
    record = caption.CaptionRecord(
        path="f.png",
        bands=[caption.CaptionBand(452, 461, 300)],
        lines=[],
        utc=timestamp,
        position_j2000=tuple(float(v) for v in position_j2000),
        parse_ok=True,
    )
    return record.to_dict()


class TestCaptionAgreementTimeSource(unittest.TestCase):
    def test_caption_utc_is_used_not_the_layout_estimate(self):
        track = make_track()
        caption_utc = DAY_START.replace(hour=12, minute=0, second=16)
        record = parsed_record(track, caption_utc)
        selected = {12: {"filename": "f.png"}}
        agreements = uvi.caption_slot_agreements(
            track, selected, {"f.png": record}, 24, DAY_START
        )
        state = agreements[12]
        self.assertIsNotNone(state)
        self.assertEqual(state["state"], caption.STATE_AGREE)

    def test_layout_estimate_alone_would_disagree(self):
        track = make_track()
        caption_utc = DAY_START.replace(hour=12, minute=0, second=16)
        record = parsed_record(track, caption_utc)
        estimate = DAY_START + timedelta(
            seconds=(12 + 0.5) * ORBIT_DAY_SECONDS / 24
        )
        rotation = np.asarray(
            earth_fixed_from_gse(estimate), dtype=float
        ).reshape(3, 3)
        position = position_at_seconds(
            track, (estimate - DAY_START).total_seconds()
        )
        self.assertIsNotNone(position)
        orbit_point = caption.subsatellite_from_itrs(
            rotation @ np.asarray(position, dtype=float)
        )
        agreement = caption.agreement_record(record, orbit_point)
        self.assertEqual(agreement["state"], caption.STATE_DISAGREE)

    def test_unparsed_caption_falls_back_to_the_estimate(self):
        track = make_track()
        record = caption.CaptionRecord(
            path="f.png",
            bands=[caption.CaptionBand(452, 461, 300)],
            lines=[],
            parse_ok=False,
        ).to_dict()
        selected = {12: {"filename": "f.png"}}
        agreements = uvi.caption_slot_agreements(
            track, selected, {"f.png": record}, 24, DAY_START
        )
        state = agreements[12]
        self.assertIsNotNone(state)
        self.assertEqual(state["state"], caption.STATE_NO_CAPTION)

    def test_caption_time_outside_the_track_stays_grey(self):
        track = make_track()
        far = datetime(2027, 6, 1, tzinfo=timezone.utc)
        seconds = (far - DAY_START).total_seconds()
        self.assertIsNone(position_at_seconds(track, seconds))
        record = caption.CaptionRecord(
            path="f.png",
            bands=[caption.CaptionBand(452, 461, 300)],
            lines=[],
            utc=far,
            position_j2000=(70000.0, 60000.0, 0.0),
            parse_ok=True,
        ).to_dict()
        selected = {12: {"filename": "f.png"}}
        agreements = uvi.caption_slot_agreements(
            track, selected, {"f.png": record}, 24, DAY_START
        )
        self.assertIsNone(agreements[12])


if __name__ == "__main__":
    unittest.main()
