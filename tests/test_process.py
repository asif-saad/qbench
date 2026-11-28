"""Processing a mock raw record into tidy rows, noisy-sim cache, analysis smoke test."""

import pytest

from qbench.analysis import prediction_gap_table, score_evaluation
from qbench.backends import get_adapter, load_devices
from qbench.circuits import bernstein_vazirani, ghz, load_config
from qbench.process import build_table, noisy_counts_for_job
from qbench.run import load_record, run_job


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("raw")
    adapter = get_adapter("mock_garnet", load_devices(), load_config())
    for i in (1, 2):
        run_job(adapter, [ghz(3), bernstein_vazirani("101")], 400, f"T{i}", 1103 + i, out_dir=out)
    return out


def test_table(raw_dir, tmp_path):
    df = build_table(raw_dir, tmp_path / "cache", reps=3, base_seed=5000)
    assert len(df) == 4 and df["is_mock"].all()
    assert df["hw_fidelity"].between(0, 1).all() and df["sim_fidelity"].between(0, 1).all()
    assert (df["sim_reps"] == 3).all()
    assert df["esp"].between(0, 1).all()
    assert (df["gap"] == df["hw_fidelity"] - df["sim_fidelity"]).all()
    bv = df[df["circuit_id"] == "bv_4"]
    assert (bv["hw_success_prob"] > 0.5).all()  # mostly the secret
    assert len(prediction_gap_table(df, 42)) == 2
    assert set(score_evaluation(df)["predictor"]) >= {"esp", "sim_fidelity"}


def test_noisy_sim_cache_is_reused(raw_dir, tmp_path):
    rec = load_record(next(raw_dir.glob("*.json")))
    first = noisy_counts_for_job(rec, 2, 5000, tmp_path)
    cache = next(tmp_path.glob("*.json"))
    mtime = cache.stat().st_mtime_ns
    assert noisy_counts_for_job(rec, 2, 5000, tmp_path) == first
    assert cache.stat().st_mtime_ns == mtime  # served from cache, not recomputed
    assert first["ghz_3"]["seeds"][0] == 5000
