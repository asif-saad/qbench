"""Raw-record writing and validation on a mock backend (no QPU)."""

import pytest

from qbench.backends import get_adapter, load_devices
from qbench.circuits import bernstein_vazirani, ghz, load_config
from qbench.run import (
    circuit_order,
    load_qpy_b64,
    load_record,
    run_job,
    validate_record,
    write_record,
)

SUITE = [ghz(3), bernstein_vazirani("101"), ghz(5)]


@pytest.fixture(scope="module")
def record_path(tmp_path_factory):
    adapter = get_adapter("mock_fez", load_devices(), load_config())
    out = tmp_path_factory.mktemp("raw")
    return run_job(adapter, SUITE, shots=300, session_id="test_s0", order_seed=1103, out_dir=out)


def test_record_valid_and_mock(record_path):
    rec = load_record(record_path)
    assert validate_record(rec) == []
    assert rec["is_mock"] is True and rec["qpu_seconds"] is None
    assert rec["calibration_snapshot"]["is_mock"] is True
    assert record_path.name.startswith("test_s0__mock_fez__")


def test_order_is_seeded_and_logged(record_path):
    rec = load_record(record_path)
    expected = [SUITE[i].circuit_id for i in circuit_order(len(SUITE), 1103)]
    assert [c["circuit_id"] for c in rec["circuits"]] == expected
    assert circuit_order(12, 7) == circuit_order(12, 7)


def test_transpiled_circuit_roundtrip(record_path):
    for c in load_record(record_path)["circuits"]:
        t = load_qpy_b64(c["transpiled_qpy_b64"])
        assert t.depth() == c["transpiled_depth"]
        assert t.count_ops().get("cz", 0) == c["two_qubit_gate_count"]
        assert list(t.layout.final_index_layout()) == c["layout"]


def test_never_overwrites(record_path):
    with pytest.raises(FileExistsError):
        write_record(load_record(record_path), record_path.parent)


def test_validation_catches_problems(record_path):
    rec = load_record(record_path)
    rec["circuits"][0]["counts"] = {"000": 1}
    rec["calibration_snapshot"] = {}
    errs = validate_record(rec)
    assert any("counts sum" in e for e in errs)
    assert any("calibration" in e for e in errs)
    rec["is_mock"] = False
    assert any("qpu_seconds" in e for e in validate_record(rec))


def test_invalid_record_kept_but_flagged(record_path, tmp_path):
    rec = load_record(record_path)
    rec["circuits"][0]["counts"] = {"000": 1}
    with pytest.raises(ValueError):
        write_record(rec, tmp_path)
    assert len(list(tmp_path.glob("*.invalid.json"))) == 1


def test_pending_removed_after_success(record_path):
    assert not any((record_path.parent / "pending").glob("*.json"))


def test_crash_after_submit_is_resumable(tmp_path):
    adapter = get_adapter("mock_garnet", load_devices(), load_config())
    jobs, real_fetch, real_submit = {}, adapter.fetch, adapter.submit

    def submit(circuits, shots, *, confirm=False):
        job = real_submit(circuits, shots, confirm=confirm)
        jobs[str(job.job_id())] = job
        return job

    def crash(job):
        raise ConnectionError("network died while waiting")

    adapter.submit, adapter.fetch = submit, crash
    with pytest.raises(ConnectionError):
        run_job(adapter, SUITE, 200, "crash", 1, out_dir=tmp_path)
    pending = list((tmp_path / "pending").glob("crash__mock_garnet__*.json"))
    assert len(pending) == 1 and not list(tmp_path.glob("*.json"))

    from qbench.budget import session_already_run
    from qbench.run import resume_pending

    assert session_already_run(tmp_path, "crash", "mock_garnet")  # blocks a resubmission
    adapter.fetch, adapter.retrieve = real_fetch, jobs.__getitem__
    path = resume_pending(adapter, pending[0])
    assert validate_record(load_record(path)) == [] and len(jobs) == 1  # no second job
    assert not pending[0].exists()
