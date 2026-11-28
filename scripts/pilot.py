"""Pilot: measure QPU seconds per job on each real device (SPEC.md §7 step 1).

Two jobs per device (config `pilot`: same circuits, two shot counts). From the two
measured costs it fits seconds = per_job_s + per_shot_s * total_shots and prints
the values to put in config/devices.yaml (qpu_estimate). Nothing is written to the
config automatically: the author reviews first.

Dry-run by default. --confirm submits. A device that already has pilot records is
skipped (no reruns).

  python scripts/pilot.py                       # plan only
  python scripts/pilot.py --devices ibm_fez --confirm
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone

from qbench.backends import REPO_ROOT, enabled_devices, get_adapter, load_devices
from qbench.budget import effective_qpu_seconds, ledger_seconds, session_already_run, usage_amendments
from qbench.circuits import build_suite, load_config
from qbench.run import RAW_DIR, load_record, run_job

warnings.filterwarnings("ignore", category=DeprecationWarning)
PILOT_DIR = RAW_DIR / "pilot"


def fit(points: list[tuple[int, float]]) -> dict[str, float]:
    """Two-point fit of seconds = per_job_s + per_shot_s * total_shots."""
    (x1, y1), (x2, y2) = sorted(points)
    per_shot = (y2 - y1) / (x2 - x1)
    return {"per_job_s": y1 - per_shot * x1, "per_shot_s": per_shot}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--devices", nargs="*", help="default: all enabled real devices")
    p.add_argument("--confirm", action="store_true", help="submit to real hardware")
    args = p.parse_args(argv)

    exp, devs = load_config(REPO_ROOT / "config" / "experiment.yaml"), load_devices()
    suite = {b.circuit_id: b for b in build_suite(exp)}
    devices = args.devices or enabled_devices(devs, mock=False)
    order_seed = exp["seeds"]["circuit_order"]  # session index 0 = pilot

    plan = []
    for d in devices:
        dev = devs["devices"][d]
        cfg = exp["pilot"][dev["provider"]]
        if session_already_run(PILOT_DIR, "PILOT-A", d) or session_already_run(PILOT_DIR, "PILOT-B", d):
            print(f"{d}: pilot records already exist, skipping (no reruns)")
            continue
        for tag, shots in zip("AB", cfg["shots"]):
            plan.append((d, f"PILOT-{tag}", [suite[c] for c in cfg["circuits"]], shots))
    for d, sid, circs, shots in plan:
        print(f"{d} {sid}: {[c.circuit_id for c in circs]} x {shots} shots "
              f"= {len(circs) * shots} total shots")
    iqm = devs["providers"]["iqm"]
    iqm_spent = ledger_seconds(RAW_DIR, "iqm", iqm.get("budget_period_start"),
                               ceil_per_job=iqm.get("ceil_seconds_per_job", False))
    print(f"IQM credits spent this period per ledger: {iqm_spent * iqm['credits_per_second']:.2f}")
    if not args.confirm:
        print("dry run: nothing submitted (pass --confirm to submit)")
        return 0

    for d, sid, circs, shots in plan:
        path = run_job(get_adapter(d, devs, exp), circs, shots, sid, order_seed,
                       confirm=True, out_dir=PILOT_DIR)
        rec = load_record(path)
        print(f"{d} {sid}: qpu_seconds={rec['qpu_seconds']} queue={rec['queue_time_s']} -> "
              f"{path.relative_to(REPO_ROOT)}")

    summary = {}
    amendments = usage_amendments(RAW_DIR)
    for d in {x[0] for x in plan}:
        recs = [json.loads(f.read_text()) for f in PILOT_DIR.glob(f"PILOT-*__{d}__*.json")]
        pts = [(r["shots"] * len(r["circuits"]), effective_qpu_seconds(r, amendments))
               for r in recs if effective_qpu_seconds(r, amendments) is not None]
        summary[d] = {"points": pts, **(fit(pts) if len(pts) == 2 else {})}
        print(f"{d}: {summary[d]}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (PILOT_DIR / f"pilot_summary_{stamp}.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
