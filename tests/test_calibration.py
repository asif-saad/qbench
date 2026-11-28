"""Calibration normalisation on the saved live snapshots (data/reference) and the IQM mock."""

import json
from pathlib import Path

import pytest
from qiskit_aer.noise import NoiseModel

from qbench.backends import get_adapter, load_devices
from qbench.calibration import ibm_backend_properties, normalize, pair_key, restrict
from qbench.circuits import load_config

REF = Path(__file__).parents[1] / "data" / "reference"
SNAPS = {d: json.loads((REF / f"calibration_{d}_2026-10-31.json").read_text())
         for d in ("ibm_fez", "ibm_kingston", "iqm_garnet")}
SIZES = {"ibm_fez": (156, 176), "ibm_kingston": (156, 176), "iqm_garnet": (20, 30)}
PROB_FIELDS = ("readout_error", "p_meas1_prep0", "p_meas0_prep1", "sq_error")


@pytest.mark.parametrize("device", SNAPS)
def test_normalize_live(device):
    n = normalize(SNAPS[device])
    assert (len(n["qubits"]), len(n["pairs"])) == SIZES[device]
    for q in n["qubits"].values():
        assert all(q[k] is not None and 0 <= q[k] <= 1 for k in PROB_FIELDS)
        assert q["t1_s"] is None or 1e-6 < q["t1_s"] < 1e-2  # seconds, not us
    for k, e in n["pairs"].items():
        a, b = map(int, k.split("__"))
        assert a < b and 0 <= e <= 1


def test_missing_values_stay_none():
    q72 = normalize(SNAPS["ibm_fez"])["qubits"]["72"]
    assert q72["t2_s"] is None  # Fez reported no T2 for qubit 72 on 2026-10-31


def test_iqm_uses_echo_t2_and_qiskit_indices():
    snap = SNAPS["iqm_garnet"]
    n = normalize(snap)
    obs = {o["dut_field"]: o["value"] for o in snap["quality_metric_set"]["observations"]}
    assert n["qubits"]["0"]["t2_s"] == obs["characterization.model.QB1.t2_echo_time"]
    assert n["qubits"]["0"]["t2_ramsey_s"] == obs["characterization.model.QB1.t2_time"]
    assert n["qubits"]["0"]["sq_error"] == pytest.approx(
        1 - obs["metrics.rb.prx.drag_crf_sx.QB1.fidelity:par=d2"])


@pytest.mark.parametrize("device", ["ibm_fez", "ibm_kingston"])
def test_ibm_noise_model_from_snapshot(device):
    nm = NoiseModel.from_backend_properties(ibm_backend_properties(SNAPS[device]))
    assert {"cz", "sx", "measure"} <= set(nm.basis_gates)


def test_ibm_properties_rejects_iqm():
    with pytest.raises(ValueError):
        ibm_backend_properties(SNAPS["iqm_garnet"])


def test_fake_garnet_normalizes():
    snap = get_adapter("mock_garnet", load_devices(), load_config()).get_calibration()
    n = normalize(snap)
    assert (len(n["qubits"]), len(n["pairs"])) == (20, 30)
    assert all(q["sq_error"] is not None for q in n["qubits"].values())


def test_restrict_and_pair_key():
    assert pair_key(5, 2) == "2__5"
    n = restrict(normalize(SNAPS["iqm_garnet"]), [0, 1, 3])
    assert set(n["qubits"]) == {"0", "1", "3"}
    assert set(n["pairs"]) <= {"0__1", "0__3", "1__3"} and n["pairs"]
