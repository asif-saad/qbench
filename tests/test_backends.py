"""Mock adapters and transpilation helpers (no network, no QPU)."""

import json
from pathlib import Path

import pytest

from qbench.backends import (
    SpendRefused,
    enabled_devices,
    get_adapter,
    load_devices,
)
from qbench.circuits import bernstein_vazirani, ghz, load_config
from qbench.transpile import circuit_stats, measured_physical_qubits, physical_layout

ROOT = Path(__file__).parents[1]
EXPERIMENT = load_config(ROOT / "config" / "experiment.yaml")
DEVICES = load_devices(ROOT / "config" / "devices.yaml")
MOCKS = ["mock_fez", "mock_marrakesh", "mock_garnet"]


@pytest.fixture(scope="module", params=MOCKS)
def adapter(request):
    return get_adapter(request.param, DEVICES, EXPERIMENT)


def test_enabled_device_lists():
    assert set(enabled_devices(DEVICES, mock=True)) == set(MOCKS)
    assert set(enabled_devices(DEVICES, mock=False)) == {"ibm_marrakesh", "ibm_kingston", "iqm_garnet"}


def test_unknown_device():
    with pytest.raises(KeyError):
        get_adapter("nope", DEVICES, EXPERIMENT)


def test_transpile_is_deterministic(adapter):
    qc = bernstein_vazirani("10110").circuit
    a, b = adapter.transpile(qc), adapter.transpile(qc)
    assert physical_layout(a) == physical_layout(b)
    assert circuit_stats(a) == circuit_stats(b)


def test_transpile_respects_layout(adapter):
    t = adapter.transpile(ghz(3).circuit, layout=[2, 3, 4] if adapter.provider == "fake_iqm"
                          else [0, 1, 2])
    assert sorted(measured_physical_qubits(t)) == sorted(physical_layout(t))


def test_stats(adapter):
    s = circuit_stats(adapter.transpile(ghz(5).circuit))
    assert s["n_qubits_used"] == 5
    assert s["two_qubit_gate_count"] >= 4
    assert s["gate_count"] > s["two_qubit_gate_count"]


def test_submit_fetch_counts(adapter):
    circs = [adapter.transpile(ghz(3).circuit), adapter.transpile(bernstein_vazirani("101").circuit)]
    job = adapter.submit(circs, shots=400)
    counts = adapter.fetch(job)
    assert len(counts) == 2
    assert all(sum(c.values()) == 400 for c in counts)
    assert all(len(k) == 3 for c in counts for k in c)
    assert max(counts[1], key=counts[1].get) == "101"
    assert adapter.qpu_seconds(job) is None


def test_calibration_is_json(adapter):
    cal = adapter.get_calibration()
    json.dumps(cal)
    assert cal["format"] in {"ibm_backend_properties", "iqm_fake_error_profile"}


@pytest.mark.parametrize("device", ["ibm_fez", "iqm_garnet"])
def test_real_submit_refused_without_confirm(device):
    real = get_adapter(device, DEVICES, EXPERIMENT)
    with pytest.raises(SpendRefused):
        real.submit([], shots=1)  # refused before any network access


def test_ibm_wait_reconnects_after_expired_login(monkeypatch):
    from qiskit_ibm_runtime.exceptions import IBMNotAuthorizedError

    class StaleJob:
        def job_id(self):
            return "j1"

        def in_final_state(self):
            raise IBMNotAuthorizedError("401")

    class FreshJob(StaleJob):
        def in_final_state(self):
            return True

    real = get_adapter("ibm_marrakesh", DEVICES, EXPERIMENT)
    retrieved = []
    monkeypatch.setattr(real, "retrieve", lambda jid: retrieved.append(jid) or FreshJob())
    job = real.wait(StaleJob(), poll_s=0)
    assert isinstance(job, FreshJob) and retrieved == ["j1"]
