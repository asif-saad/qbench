"""Raw job records -> one tidy table (one row per job x circuit).

Each row holds hardware metrics, noisy-simulation metrics (mean and SD over the
seeded repetitions), the prediction gap, ESP and baselines, and calibration
summaries used by the drift analysis, and `hw_fidelity_matched` (fidelity at a
common shot count, for cross-vendor comparisons; see `qbench.shots`). Noisy simulations are cached per job
(keyed by job ID, repetitions, base seed and Aer version), so re-running the
analysis never repeats them.
"""

from __future__ import annotations

import json
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from qbench.calibration import normalize, restrict
from qbench.circuits import from_params, ideal_distribution
from qbench.metrics import circuit_metrics
from qbench.budget import effective_qpu_seconds, usage_amendments
from qbench.run import RAW_DIR, load_qpy_b64, load_record, validate_record
from qbench.score import baseline_predictors, esp
from qbench.shots import matched_fidelity, shot_curve
from qbench.simulate import NOISE_MODEL_VERSION, noise_model, simulate_noisy


def _cache_key(reps: int, base_seed: int) -> str:
    return (f"reps{reps}_seed{base_seed}_aer{version('qiskit-aer')}"
            f"_model{NOISE_MODEL_VERSION}")


def noisy_counts_for_job(record: dict, reps: int, base_seed: int,
                         cache_dir: Path) -> dict[str, dict]:
    """Noisy-sim counts and seeds per circuit for one job (cached on disk)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    jid = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in record["job_id"])
    path = cache_dir / f"{record['device_id']}__{jid}.json"
    key = _cache_key(reps, base_seed)
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("key") == key:
            return cached["circuits"]
    model = noise_model(record["calibration_snapshot"])
    out = {}
    for c in record["circuits"]:
        res = simulate_noisy(load_qpy_b64(c["transpiled_qpy_b64"]), model,
                             record["shots"], reps, base_seed)
        out[c["circuit_id"]] = {"counts": res.counts, "seeds": res.seeds,
                                "base_seed": res.base_seed}
    path.write_text(json.dumps({"key": key, "job_id": record["job_id"], "circuits": out}))
    return out


def _mean(values: list[float | None]) -> float:
    v = [x for x in values if x is not None]
    return float(np.mean(v)) if v else float("nan")


def _hours_between(earlier: str | None, later: str | None) -> float:
    if not earlier or not later:
        return float("nan")
    return (datetime.fromisoformat(later) - datetime.fromisoformat(earlier)).total_seconds() / 3600


def rows_for_record(record: dict, reps: int, base_seed: int, cache_dir: Path,
                    matched: dict | None = None) -> list[dict]:
    """Tidy rows for every circuit in one raw record.

    `matched` = {"shots", "subsamples", "seed"} for `hw_fidelity_matched`; without
    it the column equals `hw_fidelity`.
    """
    norm = normalize(record["calibration_snapshot"])
    noisy = noisy_counts_for_job(record, reps, base_seed, cache_dir)
    device_2q = list(norm["pairs"].values())
    rows = []
    for c in record["circuits"]:
        bc = from_params(c["family"], c["n_qubits"], c["params"])
        ideal = ideal_distribution(bc.circuit)
        hw = circuit_metrics(c["counts"], ideal, c["target"])
        sims = [circuit_metrics(k, ideal, c["target"]) for k in noisy[c["circuit_id"]]["counts"]]
        sim_f = np.array([s["hellinger_fidelity"] for s in sims])
        transpiled = load_qpy_b64(c["transpiled_qpy_b64"])
        used = restrict(norm, c["layout"])
        rows.append({
            "session_id": record["session_id"],
            "device_id": record["device_id"],
            "provider": record["provider"],
            "backend_name": record["backend_name"],
            "job_id": record["job_id"],
            "is_mock": record["is_mock"],
            "submit_time_utc": record["submit_time_utc"],
            "calibration_time": norm["timestamp"],
            "hours_since_calibration": _hours_between(norm["timestamp"],
                                                      record["submit_time_utc"]),
            "circuit_id": c["circuit_id"],
            "family": c["family"],
            "n_qubits": c["n_qubits"],
            "shots": record["shots"],
            "position_in_job": c["position_in_job"],
            "depth": c["transpiled_depth"],
            "two_qubit_gate_count": c["two_qubit_gate_count"],
            "gate_count": c["gate_count"],
            "hw_fidelity": hw["hellinger_fidelity"],
            "hw_tvd": hw["tvd"],
            "hw_success_prob": hw["success_prob"],
            "matched_shots": min(record["shots"], matched["shots"]) if matched else record["shots"],
            "hw_fidelity_matched": (matched_fidelity(c["counts"], ideal, matched["shots"],
                                                     matched["subsamples"], matched["seed"])
                                    if matched else hw["hellinger_fidelity"]),
            "sim_fidelity": float(sim_f.mean()),
            "sim_fidelity_sd": float(sim_f.std(ddof=1)) if len(sim_f) > 1 else float("nan"),
            "sim_tvd": _mean([s["tvd"] for s in sims]),
            "sim_success_prob": _mean([s["success_prob"] for s in sims]),
            "sim_reps": len(sims),
            "gap": hw["hellinger_fidelity"] - float(sim_f.mean()),
            "abs_gap": abs(hw["hellinger_fidelity"] - float(sim_f.mean())),
            "esp": esp(transpiled, norm),
            **baseline_predictors(c["two_qubit_gate_count"], c["transpiled_depth"]),
            "used_mean_2q_error": _mean(list(used["pairs"].values())),
            "used_mean_readout_error": _mean([q["readout_error"]
                                              for q in used["qubits"].values()]),
            "device_median_2q_error": float(np.median(device_2q)) if device_2q else float("nan"),
            "qpu_seconds_job": effective_qpu_seconds(record, usage_amendments(RAW_DIR)),
        })
    return rows


def valid_records(raw_dir: Path, verbose: bool = True) -> list[dict]:
    """Every valid raw record in `raw_dir`, in file order (invalid ones are reported)."""
    records = []
    for path in sorted(raw_dir.glob("*.json")):
        if path.name.endswith(".invalid.json"):
            if verbose:
                print(f"skipping invalid record {path.name}")
            continue
        record = load_record(path)
        if errs := validate_record(record):
            if verbose:
                print(f"skipping {path.name}: {errs}")
            continue
        records.append(record)
    return records


def build_table(raw_dir: Path, cache_dir: Path, reps: int, base_seed: int,
                matched: dict | None = None) -> pd.DataFrame:
    """Tidy table from every valid raw record in `raw_dir`."""
    rows = []
    for record in valid_records(raw_dir):
        rows += rows_for_record(record, reps, base_seed, cache_dir, matched)
    return pd.DataFrame(rows)


def shot_curves(raw_dir: Path, levels: list[int], resamples: int, seed: int) -> pd.DataFrame:
    """RQ3: bootstrap fidelity interval vs shot level for every job x circuit.

    Each job x circuit gets seed `seed + i` (i = its index in file/circuit order),
    stored in the `seed` column.
    """
    frames = []
    i = 0
    for record in valid_records(raw_dir, verbose=False):
        for c in record["circuits"]:
            ideal = ideal_distribution(from_params(c["family"], c["n_qubits"], c["params"]).circuit)
            curve = shot_curve(c["counts"], ideal, levels, resamples, seed + i)
            frames.append(curve.assign(session_id=record["session_id"],
                                       device_id=record["device_id"],
                                       circuit_id=c["circuit_id"], family=c["family"],
                                       shots=record["shots"], seed=seed + i))
            i += 1
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
