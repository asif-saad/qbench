"""Shot resampling: matched-shot fidelity, RQ3 curves and summary, on known inputs."""

import numpy as np
import pandas as pd
import pytest

from qbench.metrics import hellinger_fidelity
from qbench.shots import matched_fidelity, shot_curve, shots_summary

IDEAL = {"000": 0.5, "111": 0.5}
COUNTS = {"000": 3000, "111": 3000, "010": 1000, "101": 1192}  # 8192 shots


def test_matched_fidelity_equals_plain_when_run_is_small():
    small = {"000": 900, "111": 1100, "010": 48}
    assert matched_fidelity(small, IDEAL, 2048, 20, 1) == pytest.approx(
        hellinger_fidelity(small, IDEAL))


def test_matched_fidelity_is_seeded_and_close_to_plain():
    a = matched_fidelity(COUNTS, IDEAL, 2048, 20, 7)
    assert a == matched_fidelity(COUNTS, IDEAL, 2048, 20, 7)
    assert a == pytest.approx(hellinger_fidelity(COUNTS, IDEAL), abs=0.01)


def test_perfect_counts_give_fidelity_one_at_any_level():
    curve = shot_curve({"101": 4096}, {"101": 1.0}, [100, 1000], 200, 3)
    assert list(curve["shots_level"]) == [100, 1000, 4096]
    assert np.allclose(curve["fidelity_mean"], 1) and np.allclose(curve["half_width"], 0)


def test_half_width_shrinks_like_inverse_sqrt():
    curve = shot_curve(COUNTS, IDEAL, [100, 400, 1600, 6400], 4000, 11)
    hw = curve.set_index("shots_level")["half_width"]
    assert hw.is_monotonic_decreasing
    slope = np.polyfit(np.log(hw.index[:-1]), np.log(hw.values[:-1]), 1)[0]
    assert slope == pytest.approx(-0.5, abs=0.08)


def test_shots_summary():
    curves = pd.DataFrame({"device_id": "d", "circuit_id": "c", "session_id": ["S1"] * 3,
                           "shots_level": [100, 400, 1600], "half_width": [0.08, 0.04, 0.02]})
    row = shots_summary(curves, 0.02).iloc[0]
    assert row["min_shots_level"] == 1600 and row["slope"] == pytest.approx(-0.5)
    assert row["shots_needed_sqrt"] == pytest.approx(1600)
    assert np.isnan(shots_summary(curves, 0.01).iloc[0]["min_shots_level"])
