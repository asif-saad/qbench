"""Simulator correction by error-rate scaling (SPEC.md §10, C2).

The noisy simulator is rerun with every two-qubit gate error multiplied by
`s_2q` and every readout error (P(1|0), P(0|1)) by `s_ro`. Per device, the pair
(s_2q, s_ro) minimising the mean squared gap on the earliest sessions (grid
search) is applied to the later sessions, and the held-out gap is reported
before (1, 1) and after.

Computation, chosen so the grid is affordable:
- Gate noise: exact density-matrix probabilities of the measured qubits (Aer
  `save_probabilities_dict`, model built with `readout_error=False`), once per
  job and `s_2q`, cached on disk. Same recipe as `qbench.simulate` otherwise.
- Readout: Aer's readout model is an independent 2x2 confusion matrix per
  measured qubit, so it is applied to the exact probabilities here instead, with
  Aer's own `readout_error_values`. Scaling it needs no new simulation.
- Shots: fidelity is the mean over `reps` seeded multinomial draws at the job's
  shot count, so finite-shot effects match the hardware and the main simulator.
"""

from __future__ import annotations

import copy
import json
import math
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_aer.noise.device.models import readout_error_values

from qbench.circuits import from_params, ideal_distribution
from qbench.run import load_qpy_b64
from qbench.shots import fidelity_rows
from qbench.simulate import NOISE_MODEL_VERSION, properties, properties_dict


def scale_2q_errors(props: dict, scale: float) -> dict:
    """Copy of `props` with every two-qubit gate_error multiplied by `scale` (capped at 1)."""
    out = copy.deepcopy(props)
    for gate in out["gates"]:
        if len(gate["qubits"]) == 2:
            for p in gate["parameters"]:
                if p["name"] == "gate_error":
                    p["value"] = min(1.0, p["value"] * scale)
    return out


def measured_qubits(circuit: QuantumCircuit) -> list[int]:
    """Physical qubit measured into each classical bit, in clbit order."""
    m = {circuit.find_bit(i.clbits[0]).index: circuit.find_bit(i.qubits[0]).index
         for i in circuit.data if i.operation.name == "measure"}
    return [m[k] for k in sorted(m)]


def gate_probabilities(circuit: QuantumCircuit, model: NoiseModel) -> np.ndarray:
    """Exact outcome probabilities of the measured qubits under gate noise only.

    Index i = integer value of the bitstring (bit j = classical bit j).
    """
    qubits = measured_qubits(circuit)
    qc = circuit.remove_final_measurements(inplace=False)
    qc.save_probabilities_dict(qubits=qubits)
    probs = AerSimulator(noise_model=model, method="density_matrix").run(qc).result().data(0)[
        "probabilities"]
    vec = np.zeros(2 ** len(qubits))
    for k, v in probs.items():
        vec[int(k, 16) if isinstance(k, str) else int(k)] = v
    return vec


def apply_readout(vec: np.ndarray, flips: list[tuple[float, float]]) -> np.ndarray:
    """Apply per-bit confusion matrices; flips[j] = (P(1|0), P(0|1)) for classical bit j."""
    k = len(flips)
    t = vec.reshape((2,) * k)  # axis 0 = most significant bit = bit k-1
    for j, (p10, p01) in enumerate(flips):
        m = np.array([[1 - p10, p10], [p01, 1 - p01]])  # rows: prepared, cols: measured
        t = np.moveaxis(np.tensordot(t, m, axes=([k - 1 - j], [0])), -1, k - 1 - j)
    return t.reshape(-1)


def readout_flips(props: dict, qubits: list[int], scale: float) -> list[tuple[float, float]]:
    """Scaled (P(1|0), P(0|1)) per measured qubit, as Aer derives them from properties."""
    values = readout_error_values(properties(props))
    out = []
    for q in qubits:
        v = values[q] if q < len(values) and values[q] is not None else (0.0, 0.0)
        out.append((min(1.0, v[0] * scale), min(1.0, v[1] * scale)))
    return out


def _cache_path(cache_dir: Path, record: dict, scale_2q: float) -> Path:
    jid = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in record["job_id"])
    return cache_dir / f"{record['device_id']}__{jid}__s2q{scale_2q:g}.json"


def job_gate_probabilities(record: dict, scale_2q: float, cache_dir: Path) -> dict[str, list]:
    """Gate-noise probabilities per circuit of one job at one 2q scale (cached on disk)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, record, scale_2q)
    key = f"aer{version('qiskit-aer')}_model{NOISE_MODEL_VERSION}"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("key") == key:
            return cached["circuits"]
    props = scale_2q_errors(properties_dict(record["calibration_snapshot"]), scale_2q)
    model = NoiseModel.from_backend_properties(properties(props), readout_error=False)
    out = {c["circuit_id"]: gate_probabilities(load_qpy_b64(c["transpiled_qpy_b64"]),
                                               model).tolist()
           for c in record["circuits"]}
    path.write_text(json.dumps({"key": key, "job_id": record["job_id"],
                                "scale_2q": scale_2q, "circuits": out}))
    return out


def sampled_fidelity(probs: np.ndarray, ideal: dict[str, float], shots: int, reps: int,
                     seed: int) -> float:
    """Mean Hellinger fidelity to `ideal` of `reps` multinomial draws of `shots` shots."""
    k = int(math.log2(len(probs)))
    sq = np.sqrt([ideal.get(format(i, f"0{k}b"), 0.0) for i in range(len(probs))])
    p = np.clip(probs, 0, None)
    draws = np.random.default_rng(seed).multinomial(shots, p / p.sum(), size=reps)
    return float(fidelity_rows(draws, shots, sq).mean())


def corrected_rows(records: list[dict], scales_2q: list[float], scales_ro: list[float],
                   reps: int, seed: int, cache_dir: Path) -> pd.DataFrame:
    """Simulated fidelity of every job x circuit at every (s_2q, s_ro) grid point."""
    rows = []
    for record in records:
        props = properties_dict(record["calibration_snapshot"])
        circuits = {c["circuit_id"]: c for c in record["circuits"]}
        ideals = {cid: ideal_distribution(from_params(c["family"], c["n_qubits"],
                                                      c["params"]).circuit)
                  for cid, c in circuits.items()}
        qubits = {cid: measured_qubits(load_qpy_b64(c["transpiled_qpy_b64"]))
                  for cid, c in circuits.items()}
        for s2 in scales_2q:
            gate = job_gate_probabilities(record, s2, cache_dir)
            for sr in scales_ro:
                for cid, vec in gate.items():
                    probs = apply_readout(np.asarray(vec), readout_flips(props, qubits[cid], sr))
                    rows.append({"session_id": record["session_id"],
                                 "device_id": record["device_id"], "circuit_id": cid,
                                 "submit_time_utc": record["submit_time_utc"],
                                 "scale_2q": s2, "scale_readout": sr,
                                 "sim_fidelity_scaled": sampled_fidelity(
                                     probs, ideals[cid], record["shots"], reps, seed)})
    return pd.DataFrame(rows)


def time_split(sessions: pd.Series, times: pd.Series, train_fraction: float
               ) -> tuple[list[str], list[str]]:
    """Earliest sessions (by first submission) for training, the rest for testing."""
    order = (pd.DataFrame({"s": sessions, "t": times}).groupby("s")["t"].min()
             .sort_values().index.tolist())
    n_train = max(1, int(len(order) * train_fraction))
    return order[:n_train], order[n_train:]


def evaluate(grid: pd.DataFrame, observed: pd.DataFrame, train_fraction: float) -> pd.DataFrame:
    """Per device: fitted scales on the early sessions and held-out gap before / after.

    `observed` holds hw_fidelity per (session_id, device_id, circuit_id).
    Devices with fewer than two sessions are skipped (nothing to hold out).
    """
    d = grid.merge(observed[["session_id", "device_id", "circuit_id", "hw_fidelity"]],
                   on=["session_id", "device_id", "circuit_id"])
    d["gap"] = d["hw_fidelity"] - d["sim_fidelity_scaled"]
    rows = []
    for dev, g in d.groupby("device_id"):
        train, test = time_split(g["session_id"], g["submit_time_utc"], train_fraction)
        if not test:
            continue
        mse = (g[g["session_id"].isin(train)].assign(sq=lambda x: x["gap"] ** 2)
               .groupby(["scale_2q", "scale_readout"])["sq"].mean())
        s2, sr = mse.idxmin()
        held = g[g["session_id"].isin(test)]
        before = held[(held["scale_2q"] == 1) & (held["scale_readout"] == 1)]["gap"]
        after = held[(held["scale_2q"] == s2) & (held["scale_readout"] == sr)]["gap"]
        rows.append({"device_id": dev, "train_sessions": ",".join(train),
                     "test_sessions": ",".join(test), "scale_2q": s2, "scale_readout": sr,
                     "train_mse": float(mse.min()),
                     "train_mse_uncorrected": float(mse.get((1.0, 1.0), np.nan)),
                     "n_test": int(len(after)),
                     "test_mean_gap_before": float(before.mean()),
                     "test_mean_gap_after": float(after.mean()),
                     "test_mae_before": float(before.abs().mean()),
                     "test_mae_after": float(after.abs().mean())})
    return pd.DataFrame(rows)
