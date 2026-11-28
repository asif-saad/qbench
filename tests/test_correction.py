"""C2 correction: readout application, error scaling, exact vs sampled simulator, fit."""

import numpy as np
import pandas as pd
import pytest

from qbench.backends import get_adapter, load_devices
from qbench.circuits import bernstein_vazirani, ghz, load_config
from qbench.correction import (apply_readout, corrected_rows, evaluate, scale_2q_errors,
                               time_split)
from qbench.process import build_table, valid_records
from qbench.run import run_job
from qbench.simulate import properties_dict


def test_apply_readout_bit_order_and_normalisation():
    v = np.zeros(8)
    v[0] = 1.0                                          # '000'
    out = apply_readout(v, [(1.0, 0), (0, 0), (0, 0)])  # bit 0 always reads 1
    assert out[1] == 1.0                                # '001'
    out = apply_readout(v, [(0, 0), (0, 0), (0.25, 0)])
    assert out[0] == 0.75 and out[4] == 0.25            # '100'
    rng = np.random.default_rng(0)
    p = rng.random(16)
    p /= p.sum()
    assert apply_readout(p, [(0.1, 0.2)] * 4).sum() == pytest.approx(1)


def _gate(qubits, err):
    return {"qubits": qubits, "gate": "cz" if len(qubits) == 2 else "sx",
            "parameters": [{"name": "gate_error", "value": err, "unit": "", "date": "x"}]}


def test_scale_2q_errors_only_touches_two_qubit_gates():
    props = {"gates": [_gate([0], 0.001), _gate([0, 1], 0.01), _gate([1, 2], 0.6)]}
    out = scale_2q_errors(props, 2.0)
    vals = [g["parameters"][0]["value"] for g in out["gates"]]
    assert vals == [0.001, 0.02, 1.0]                   # capped at 1
    assert props["gates"][1]["parameters"][0]["value"] == 0.01  # input untouched


def test_properties_dict_drops_measure_gates():
    snap = {"format": "ibm_backend_properties",
            "properties": {"gates": [_gate([0, 1], 0.01),
                                     {**_gate([0], 0.02), "gate": "measure"}]}}
    assert [g["gate"] for g in properties_dict(snap)["gates"]] == ["cz"]


def test_time_split():
    s = pd.Series(["S2", "S1", "S3", "S1"])
    t = pd.Series(["2026-11-03", "2026-11-01", "2026-11-05", "2026-11-01"])
    assert time_split(s, t, 0.5) == (["S1"], ["S2", "S3"])


def test_evaluate_recovers_the_scale_that_closes_the_gap():
    rows = []
    for i, sess in enumerate(["S1", "S2", "S3", "S4"]):
        for cid, base in (("a", 0.9), ("b", 0.6)):
            for s2 in (1.0, 2.0):
                for sr in (1.0, 1.5):
                    rows.append({"session_id": sess, "device_id": "d", "circuit_id": cid,
                                 "submit_time_utc": f"2026-11-0{i + 1}", "scale_2q": s2,
                                 "scale_readout": sr,
                                 "sim_fidelity_scaled": base - 0.1 * (s2 - 1) - 0.01 * (sr - 1)})
    grid = pd.DataFrame(rows)
    observed = grid[(grid.scale_2q == 2) & (grid.scale_readout == 1)].rename(
        columns={"sim_fidelity_scaled": "hw_fidelity"})
    r = evaluate(grid, observed, 0.5).iloc[0]
    assert (r["scale_2q"], r["scale_readout"]) == (2.0, 1.0)
    assert r["test_mae_after"] == pytest.approx(0) and r["test_mae_before"] == pytest.approx(0.1)
    assert r["train_sessions"] == "S1,S2" and r["n_test"] == 4


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("raw")
    adapter = get_adapter("mock_fez", load_devices(), load_config())
    run_job(adapter, [ghz(3), bernstein_vazirani("101")], 2000, "T1", 1104, out_dir=out)
    return out


def test_exact_simulator_matches_sampled_one(raw_dir, tmp_path):
    """At scale (1, 1) the C2 simulator must reproduce the main noisy simulator."""
    df = build_table(raw_dir, tmp_path / "sim", reps=20, base_seed=5000)
    grid = corrected_rows(valid_records(raw_dir), [1.0, 2.0], [1.0], 20, 5000, tmp_path / "c2")
    m = grid[grid.scale_2q == 1].merge(df, on=["device_id", "circuit_id"])
    assert np.all(np.abs(m["sim_fidelity_scaled"] - m["sim_fidelity"])
                  < 4 * m["sim_fidelity_sd"] + 1e-3)
    worse = grid[grid.scale_2q == 2].set_index("circuit_id")["sim_fidelity_scaled"]
    assert (worse < grid[grid.scale_2q == 1].set_index("circuit_id")["sim_fidelity_scaled"]).all()
