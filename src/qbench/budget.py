"""QPU budget guard (SPEC.md §7 step 4).

A real submission is refused when
- the device has no cost estimate yet (filled in config/devices.yaml from the pilot),
- the estimate exceeds what remains (IBM: live `service.usage()`; IQM: configured
  credits minus a ledger of QPU seconds already recorded in data/raw), or
- the same session already has a record for that device (no reruns).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Estimate:
    """Estimated cost of one job."""

    device_id: str
    seconds: float | None
    credits: float | None  # IQM only


def estimate_job(device_cfg: dict, provider_cfg: dict, n_circuits: int, shots: int) -> Estimate:
    """seconds = per_job_s + per_shot_s * n_circuits * shots.

    Coefficients come from the pilot (`qpu_estimate` in devices.yaml); None until then.
    """
    est = device_cfg.get("qpu_estimate") or {}
    if any(est.get(k) is None for k in ("per_job_s", "per_shot_s")):
        return Estimate(device_cfg["backend"], None, None)
    seconds = est["per_job_s"] + est["per_shot_s"] * n_circuits * shots
    rate = provider_cfg.get("credits_per_second")
    billed = math.ceil(seconds) if provider_cfg.get("ceil_seconds_per_job") else seconds
    return Estimate(device_cfg["backend"], seconds, None if rate is None else billed * rate)


AMENDMENTS = "usage_amendments.jsonl"


def usage_amendments(raw_dir: Path) -> dict[str, float]:
    """job_id -> QPU seconds re-read from the provider after the record was written.

    Raw records are immutable; when a record's qpu_seconds was wrong (e.g. IBM
    reported 0 before its usage was final), the provider's later value is appended
    to <raw_dir>/usage_amendments.jsonl and takes precedence everywhere.
    """
    path = raw_dir / AMENDMENTS
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            a = json.loads(line)
            out[a["job_id"]] = a["qpu_seconds"]
    return out


def append_amendment(raw_dir: Path, job_id: str, qpu_seconds: float, source: str) -> None:
    """Append one usage amendment (append-only; never rewrites earlier lines)."""
    from datetime import datetime, timezone

    line = {"job_id": job_id, "qpu_seconds": qpu_seconds, "source": source,
            "recorded_utc": datetime.now(timezone.utc).isoformat()}
    with open(raw_dir / AMENDMENTS, "a") as f:
        f.write(json.dumps(line) + "\n")


def effective_qpu_seconds(record: dict, amendments: dict[str, float]) -> float | None:
    """The record's QPU seconds, overridden by an amendment when one exists."""
    return amendments.get(record.get("job_id"), record.get("qpu_seconds"))


def period_start(provider_cfg: dict, now=None) -> str | None:
    """Start of the current credit period (ISO date, UTC).

    `budget_period: calendar_month` (IQM: credits expire at month end) gives the first
    day of the current UTC month; otherwise the fixed `budget_period_start`, if any.
    """
    if provider_cfg.get("budget_period") == "calendar_month":
        from datetime import datetime, timezone

        now = now or datetime.now(timezone.utc)
        return f"{now.year:04d}-{now.month:02d}-01"
    return provider_cfg.get("budget_period_start")


def ledger_seconds(raw_dir: Path, provider: str, since_utc: str | None = None,
                   ceil_per_job: bool = False) -> float:
    """QPU seconds in real raw records for a provider, pilot included (optionally since a date).

    `ceil_per_job` rounds each job up to a whole second, as IQM bills (see devices.yaml).
    """
    amendments = usage_amendments(raw_dir)
    total = 0.0
    for path in raw_dir.rglob("*.json"):
        if "cancelled" in path.parts:
            continue
        rec = json.loads(path.read_text())
        if rec.get("is_mock") or rec.get("provider") != provider:
            continue
        if since_utc and rec.get("submit_time_utc", "") < since_utc:
            continue
        sec = effective_qpu_seconds(rec, amendments) or 0.0
        total += math.ceil(sec) if ceil_per_job else sec
    return total


def session_already_run(raw_dir: Path, session_id: str, device_id: str) -> bool:
    """True if any record (valid, invalid or still pending) exists for this session and device."""
    pattern = f"{session_id}__{device_id}__*.json"
    return any(raw_dir.glob(pattern)) or any((raw_dir / "pending").glob(pattern))


def check(estimate: Estimate, remaining_seconds: float | None,
          remaining_credits: float | None, margin: float = 1.2) -> list[str]:
    """Reasons to refuse (empty = OK). `margin` inflates the estimate for safety."""
    if estimate.seconds is None:
        return [f"{estimate.device_id}: no cost estimate yet (run the pilot first)"]
    reasons = []
    if remaining_seconds is not None and estimate.seconds * margin > remaining_seconds:
        reasons.append(f"{estimate.device_id}: needs ~{estimate.seconds * margin:.1f} s "
                       f"(with x{margin} margin), only {remaining_seconds:.1f} s left")
    if (remaining_credits is not None and estimate.credits is not None
            and estimate.credits * margin > remaining_credits):
        reasons.append(f"{estimate.device_id}: needs ~{estimate.credits * margin:.2f} credits "
                       f"(with x{margin} margin), only {remaining_credits:.2f} left")
    return reasons
