"""Ideal outputs of every benchmark circuit match the expected distributions."""

from pathlib import Path

import pytest

from qbench.circuits import (
    bernstein_vazirani,
    build_suite,
    ghz,
    grover,
    grover_iterations,
    ideal_distribution,
    load_config,
    qft_roundtrip,
)

CONFIG = load_config(Path(__file__).parents[1] / "config" / "experiment.yaml")


@pytest.mark.parametrize("n", [3, 5, 8])
def test_ghz(n):
    p = ideal_distribution(ghz(n).circuit)
    assert p.keys() == {"0" * n, "1" * n}
    assert p["0" * n] == pytest.approx(0.5)
    assert p["1" * n] == pytest.approx(0.5)


@pytest.mark.parametrize("secret", ["101", "10110", "1011011", "0001", "1000"])
def test_bv(secret):
    bc = bernstein_vazirani(secret)
    assert bc.n_qubits == len(secret) + 1
    assert ideal_distribution(bc.circuit) == pytest.approx({secret: 1.0})


@pytest.mark.parametrize("bits", ["101", "10110", "1011001", "001"])
def test_qft_roundtrip(bits):
    assert ideal_distribution(qft_roundtrip(bits).circuit) == pytest.approx({bits: 1.0})


# Textbook success probabilities sin^2((2k+1)θ), sin θ = 2^{-n/2}: cross-check only.
@pytest.mark.parametrize("marked,expected", [("101", 0.9453), ("1011", 0.9613), ("10110", 0.9992)])
def test_grover(marked, expected):
    n = len(marked)
    p = ideal_distribution(grover(marked).circuit)
    assert max(p, key=p.get) == marked
    assert p[marked] == pytest.approx(expected, abs=1e-3)
    assert grover_iterations(n) == {3: 2, 4: 3, 5: 4}[n]


def test_suite_matches_spec():
    suite = build_suite(CONFIG)
    sizes = {(b.family, b.n_qubits) for b in suite}
    assert sizes == {
        ("ghz", 3), ("ghz", 5), ("ghz", 8),
        ("bv", 4), ("bv", 6), ("bv", 8),
        ("grover", 3), ("grover", 4), ("grover", 5),
        ("qft_roundtrip", 3), ("qft_roundtrip", 5), ("qft_roundtrip", 7),
    }
    assert len({b.circuit_id for b in suite}) == 12
    for b in suite:
        assert sum(ideal_distribution(b.circuit).values()) == pytest.approx(1.0)


def test_from_params_rebuilds_suite():
    from qbench.circuits import from_params

    for b in build_suite(CONFIG):
        r = from_params(b.family, b.n_qubits, b.params)
        assert r.circuit_id == b.circuit_id and r.circuit == b.circuit
