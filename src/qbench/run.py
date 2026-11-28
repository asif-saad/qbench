"""Submit one job per (session, device) and write its immutable raw record (SPEC.md §7).

One JSON file per job. Circuits are batched into a single job, so the file holds
the job-level fields and calibration snapshot once, plus a `circuits` list with
the per-circuit fields (including the exact transpiled circuit as base64 QPY, so
the noisy simulation reruns precisely what the hardware ran).

Real data goes to data/raw/ (committed); mock data to data/mock/raw/ (git-ignored).
Files are opened with mode "x": an existing record is never overwritten.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qpy

from qbench.backends import REPO_ROOT, BackendAdapter, jsonable
from qbench.calibration import snapshot
from qbench.circuits import BenchmarkCircuit
from qbench.transpile import circuit_stats, measured_physical_qubits, physical_layout

SCHEMA_VERSION = 1
RAW_DIR = REPO_ROOT / "data" / "raw"
MOCK_RAW_DIR = REPO_ROOT / "data" / "mock" / "raw"
PACKAGES = ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "iqm-client", "numpy", "scipy")

JOB_FIELDS = (
    "schema_version", "job_id", "provider", "device_id", "backend_name", "session_id",
    "submit_time_utc", "created_time", "start_time", "end_time", "queue_time_s",
    "provider_timing", "shots", "circuit_order_seed", "transpile_seed",
    "optimization_level", "qpu_seconds", "calibration_snapshot", "package_versions",
    "is_mock", "circuits",
)
CIRCUIT_FIELDS = (
    "circuit_id", "family", "n_qubits", "target", "params", "position_in_job",
    "transpiled_depth", "two_qubit_gate_count", "gate_count", "n_qubits_used",
    "layout", "measured_qubits", "counts", "transpiled_qpy_b64",
)


def package_versions() -> dict[str, str | None]:
    """Installed versions of the packages that affect results."""
    out: dict[str, str | None] = {}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def circuit_order(n: int, seed: int) -> list[int]:
    """Seeded random permutation of circuit positions."""
    return [int(i) for i in np.random.default_rng(seed).permutation(n)]


def qpy_b64(circuit: QuantumCircuit) -> str:
    """Serialise a circuit exactly (QPY, base64)."""
    buf = io.BytesIO()
    qpy.dump(circuit, buf)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def load_qpy_b64(data: str) -> QuantumCircuit:
    """Inverse of `qpy_b64`."""
    return qpy.load(io.BytesIO(base64.b64decode(data)))[0]


def _seconds_between(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds()


def run_job(
    adapter: BackendAdapter,
    suite: Sequence[BenchmarkCircuit],
    shots: int,
    session_id: str,
    order_seed: int,
    *,
    confirm: bool = False,
    out_dir: Path | None = None,
) -> Path:
    """Snapshot calibration, transpile, submit, fetch, validate and write one raw record.

    Right after submission a pending file (everything but the results) is written to
    `<out_dir>/pending/`, so a crash while waiting never loses a paid job: finish it
    with `resume_pending`. `confirm` is passed to the adapter; real adapters refuse
    to submit without it. Returns the path of the written record.
    """
    out_dir = out_dir or (MOCK_RAW_DIR if adapter.is_mock else RAW_DIR)
    order = circuit_order(len(suite), order_seed)
    ordered = [suite[i] for i in order]
    adapter.get_backend()
    cal = snapshot(adapter)
    transpiled = [adapter.transpile(bc.circuit) for bc in ordered]

    partial = {
        "schema_version": SCHEMA_VERSION,
        "job_id": None,
        "provider": adapter.provider,
        "device_id": adapter.device_id,
        "backend_name": adapter.backend_name,
        "session_id": session_id,
        "submit_time_utc": datetime.now(timezone.utc).isoformat(),
        "shots": shots,
        "circuit_order_seed": order_seed,
        "transpile_seed": adapter.transpile_seed,
        "optimization_level": adapter.optimization_level,
        "calibration_snapshot": cal,
        "package_versions": package_versions(),
        "is_mock": adapter.is_mock,
        "circuits": [
            {
                "circuit_id": bc.circuit_id,
                "family": bc.family,
                "n_qubits": bc.n_qubits,
                "target": bc.target,
                "params": bc.params,
                "position_in_job": pos,
                **circuit_stats(t),
                "layout": physical_layout(t),
                "measured_qubits": measured_physical_qubits(t),
                "transpiled_qpy_b64": qpy_b64(t),
            }
            for pos, (bc, t) in enumerate(zip(ordered, transpiled))
        ],
    }
    job = adapter.submit(transpiled, shots, confirm=confirm)
    partial["job_id"] = adapter.job_id(job)
    pending = out_dir / "pending" / record_filename(partial)
    pending.parent.mkdir(parents=True, exist_ok=True)
    with open(pending, "x") as f:
        json.dump(jsonable(partial), f)
    return _complete(adapter, job, partial, out_dir, pending)


def resume_pending(adapter: BackendAdapter, pending: Path) -> Path:
    """Finish a submitted job from its pending file (no resubmission)."""
    partial = json.loads(pending.read_text())
    job = adapter.retrieve(partial["job_id"])
    return _complete(adapter, job, partial, pending.parent.parent, pending)


def _complete(adapter: BackendAdapter, job, partial: dict, out_dir: Path,
              pending: Path) -> Path:
    """Fetch results and timing, write the final record, remove the pending file."""
    job = adapter.wait(job)
    counts = adapter.fetch(job)
    if len(counts) != len(partial["circuits"]):
        raise ValueError(f"job {partial['job_id']}: {len(counts)} results for "
                         f"{len(partial['circuits'])} circuits (pending file kept)")
    timing = adapter.job_timing(job)
    record = {
        **partial,
        "created_time": timing["created"],
        "start_time": timing["start"],
        "end_time": timing["end"],
        "queue_time_s": _seconds_between(timing["created"], timing["start"]),
        "provider_timing": timing["raw"],
        "qpu_seconds": adapter.qpu_seconds(job),
        "circuits": [{**c, "counts": k} for c, k in zip(partial["circuits"], counts)],
    }
    try:
        path = write_record(record, out_dir)
    finally:
        if any(out_dir.glob(record_filename(record).replace(".json", "*.json"))):
            pending.unlink(missing_ok=True)
    return path


def validate_record(record: dict) -> list[str]:
    """Problems with a raw record (empty list = valid). SPEC.md §13 checks plus schema."""
    errs = [f"missing job field {k}" for k in JOB_FIELDS if k not in record]
    if errs:
        return errs
    if not isinstance(record["is_mock"], bool):
        errs.append("is_mock must be a bool")
    cal = record["calibration_snapshot"]
    if not cal or "format" not in cal or "captured_at_utc" not in cal:
        errs.append("calibration snapshot missing or incomplete")
    if not record["is_mock"] and record["qpu_seconds"] is None:
        errs.append("real job without qpu_seconds")
    if not record["circuits"]:
        errs.append("no circuits")
    for c in record["circuits"]:
        cid = c.get("circuit_id", "?")
        errs += [f"{cid}: missing field {k}" for k in CIRCUIT_FIELDS if k not in c]
        if any(k not in c for k in CIRCUIT_FIELDS):
            continue
        total = sum(c["counts"].values())
        if total != record["shots"]:
            errs.append(f"{cid}: counts sum to {total}, expected {record['shots']}")
        width = len(c["measured_qubits"])
        if any(len(k) != width or set(k) - {"0", "1"} for k in c["counts"]):
            errs.append(f"{cid}: bitstrings are not {width}-bit binary")
    return errs


def record_filename(record: dict) -> str:
    """`<session>__<device>__<job id>.json` (job id sanitised)."""
    jid = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in record["job_id"])
    return f"{record['session_id']}__{record['device_id']}__{jid}.json"


def write_record(record: dict, out_dir: Path) -> Path:
    """Validate and write a raw record; never overwrites an existing file."""
    errs = validate_record(record)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / record_filename(record)
    if errs:
        # Still keep what came back (it may have cost QPU time), but flag it.
        path = path.with_suffix(".invalid.json")
    with open(path, "x") as f:
        json.dump(jsonable(record), f, indent=1)
    if errs:
        raise ValueError(f"record written to {path} but invalid: {errs}")
    return path


def load_record(path: Path) -> dict:
    """Read a raw record."""
    with open(path) as f:
        return json.load(f)
