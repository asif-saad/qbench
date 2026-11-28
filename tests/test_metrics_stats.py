"""Metrics and statistics on synthetic data with known answers."""

import numpy as np
import pytest
from qiskit.quantum_info import hellinger_fidelity as qiskit_hf

from qbench.metrics import circuit_metrics, hellinger_fidelity, success_probability, tvd
from qbench.stats import (
    bootstrap_ci,
    coefficient_of_variation,
    friedman,
    holm,
    kruskal_wallis,
    spearman,
    wilcoxon_signed_rank,
)

GHZ = {"000": 0.5, "111": 0.5}


def test_identical_and_disjoint():
    assert hellinger_fidelity(GHZ, GHZ) == pytest.approx(1.0)
    assert tvd(GHZ, GHZ) == pytest.approx(0.0)
    assert hellinger_fidelity({"0": 1}, {"1": 1}) == 0.0
    assert tvd({"0": 1}, {"1": 1}) == pytest.approx(1.0)


def test_known_values():
    # counts 60/40 vs ideal 50/50: BC = sqrt(.3)+sqrt(.2), F = BC^2
    counts = {"000": 60, "111": 40}
    assert hellinger_fidelity(counts, GHZ) == pytest.approx((np.sqrt(.3) + np.sqrt(.2)) ** 2)
    assert tvd(counts, GHZ) == pytest.approx(0.1)
    assert success_probability({"101": 75, "001": 25}, "101") == 0.75
    assert success_probability({"001": 5}, "101") == 0.0


@pytest.mark.parametrize("counts", [{"000": 600, "111": 300, "010": 100},
                                    {"000": 1, "001": 2, "011": 3, "111": 4}])
def test_matches_qiskit(counts):
    assert hellinger_fidelity(counts, GHZ) == pytest.approx(qiskit_hf(counts, GHZ))


def test_circuit_metrics():
    m = circuit_metrics({"101": 90, "100": 10}, {"101": 1.0}, "101")
    assert m["success_prob"] == 0.9 and m["tvd"] == pytest.approx(0.1)
    assert circuit_metrics({"000": 1}, GHZ, None)["success_prob"] is None


def test_bootstrap_ci():
    rng = np.random.default_rng(0)
    x = rng.normal(0.7, 0.05, size=400)
    ci = bootstrap_ci(x, seed=42)
    assert ci.low < 0.7 < ci.high
    assert ci.high - ci.low == pytest.approx(2 * 1.96 * 0.05 / 20, rel=0.15)
    assert bootstrap_ci(x, seed=42) == ci  # seeded
    assert np.isnan(bootstrap_ci([0.5], seed=1).low)


def test_cv():
    assert coefficient_of_variation([1, 2, 3]) == pytest.approx(1 / 2)


def test_kruskal_detects_shift_and_effect_size():
    rng = np.random.default_rng(1)
    same = [rng.normal(0, 1, 30) for _ in range(3)]
    shifted = [rng.normal(m, 1, 30) for m in (0, 2, 4)]
    assert kruskal_wallis(same).p_value > 0.05
    r = kruskal_wallis(shifted)
    assert r.p_value < 1e-6 and 0.5 < r.effect_size <= 1


def test_friedman_kendalls_w_perfect_agreement():
    blocks = np.array([[1, 2, 3]] * 8, dtype=float)  # every block ranks identically
    r = friedman(blocks)
    assert r.effect_size == pytest.approx(1.0) and r.p_value < 0.01


def test_wilcoxon_rank_biserial():
    r = wilcoxon_signed_rank([2, 3, 4, 5, 6, 7], [1, 1, 1, 1, 1, 1])
    assert r.effect_size == 1.0 and r.n == 6
    assert wilcoxon_signed_rank([1, 2], [1, 2]).p_value == 1.0


def test_holm():
    # Holm: sorted p (0.01, 0.02, 0.03) * (3, 2, 1) = 0.03, 0.04, 0.03 -> monotone 0.03, 0.04, 0.04
    assert holm([0.03, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]).statistic == pytest.approx(1.0)


def test_session_tests_with_two_sessions_skip_friedman():
    import pandas as pd
    from qbench.analysis import session_tests
    rows = [{"device_id": "d", "circuit_id": f"c{i}", "session_id": s,
             "hw_fidelity": 0.5 + 0.04 * i + (0.01 if s == "S2" else 0)}
            for i in range(6) for s in ("S1", "S2")]
    out = session_tests(pd.DataFrame(rows))
    assert list(out["test"]) == ["kruskal_wallis"] and out["n_sessions"].iloc[0] == 2
