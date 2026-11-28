"""Run one session: the circuit set on each device, one job per device (SPEC.md §7).

Dry-run by default: prints the plan and cost estimate and submits nothing.
  --mock      run on the enabled mock devices (local simulators, is_mock=true)
  --confirm   actually submit to real hardware (after the budget guard passes)

Examples:
  python scripts/submit_session.py --session-id S01 --session-index 1            # dry run
  python scripts/submit_session.py --session-id M01 --session-index 1 --mock     # mock data
  python scripts/submit_session.py --session-id S01 --session-index 1 --confirm  # real, spends QPU
"""

from __future__ import annotations

import argparse
import sys
import warnings

from qbench.backends import REPO_ROOT, enabled_devices, get_adapter, load_devices
from qbench.budget import check, estimate_job, ledger_seconds, period_start, session_already_run
from qbench.circuits import build_suite, load_config
from qbench.run import MOCK_RAW_DIR, RAW_DIR, run_job

warnings.filterwarnings("ignore", category=DeprecationWarning)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--session-id", required=True)
    p.add_argument("--session-index", type=int, required=True,
                   help="circuit order seed = seeds.circuit_order + this")
    p.add_argument("--devices", nargs="*", help="device IDs (default: all enabled)")
    p.add_argument("--circuits", nargs="*", help="circuit IDs (default: full suite)")
    p.add_argument("--shots", type=int,
                   help="default: experiment.yaml shots_by_provider, else shots")
    p.add_argument("--mock", action="store_true", help="use mock devices")
    p.add_argument("--confirm", action="store_true", help="submit to real hardware")
    p.add_argument("--budget-margin", type=float, default=1.2,
                   help="safety factor on the cost estimate (default 1.2, minimum 1.0)")
    return p.parse_args(argv)


def device_shots(exp: dict, provider: str, override: int | None = None) -> int:
    """Shot count for a device: --shots, else the provider's entry (mocks use the
    real provider's, e.g. fake_iqm -> iqm), else the global default."""
    if override:
        return override
    return exp.get("shots_by_provider", {}).get(provider.removeprefix("fake_"), exp["shots"])


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.budget_margin < 1.0:
        print("--budget-margin must be >= 1.0")
        return 2
    exp, devs = load_config(REPO_ROOT / "config" / "experiment.yaml"), load_devices()
    suite = build_suite(exp)
    if args.circuits:
        unknown = set(args.circuits) - {b.circuit_id for b in suite}
        if unknown:
            print(f"unknown circuits: {sorted(unknown)}")
            return 2
        suite = [b for b in suite if b.circuit_id in args.circuits]
    devices = args.devices or enabled_devices(devs, mock=args.mock)
    order_seed = exp["seeds"]["circuit_order"] + args.session_index
    raw_dir = MOCK_RAW_DIR if args.mock else RAW_DIR

    shots = {d: device_shots(exp, devs["devices"][d]["provider"], args.shots) for d in devices}
    print(f"session {args.session_id}: {len(suite)} circuits on {devices}, shots {shots}; "
          f"order seed {order_seed}; {'MOCK' if args.mock else 'REAL'}")

    refusals: list[str] = []
    for d in devices:
        dev = devs["devices"][d]
        mock_device = dev["provider"].startswith("fake_")
        if mock_device != args.mock:
            refusals.append(f"{d}: {'mock' if mock_device else 'real'} device in "
                            f"{'mock' if args.mock else 'real'} mode")
            continue
        if session_already_run(raw_dir, args.session_id, d):
            refusals.append(f"{d}: session {args.session_id} already has data (no reruns)")
            continue
        if args.mock:
            continue
        prov = devs["providers"][dev["provider"]]
        est = estimate_job(dev, prov, len(suite), shots[d])
        cost = ("unknown (no pilot estimate)" if est.seconds is None else
                f"~{est.seconds:.1f} s" + (f" = ~{est.credits:.2f} credits" if est.credits else ""))
        print(f"  {d}: estimated {cost}")
        if not args.confirm:
            continue
        if dev["provider"] == "ibm":
            usage = get_adapter(d, devs, exp).service().usage()
            remaining_s, remaining_c = usage["usage_remaining_seconds"], None
            print(f"  {d}: IBM remaining {remaining_s} s")
        else:
            spent = ledger_seconds(RAW_DIR, dev["provider"], period_start(prov),
                                   ceil_per_job=prov.get("ceil_seconds_per_job", False))
            remaining_s = None
            remaining_c = prov["budget_credits"] - spent * prov["credits_per_second"]
            print(f"  {d}: IQM remaining ~{remaining_c:.2f} credits (ledger)")
        refusals += check(est, remaining_s, remaining_c, margin=args.budget_margin)

    if refusals:
        print("REFUSED:\n  " + "\n  ".join(refusals))
        return 1
    if not args.mock and not args.confirm:
        print("dry run: nothing submitted (pass --confirm to submit)")
        return 0

    for d in devices:
        adapter = get_adapter(d, devs, exp)
        path = run_job(adapter, suite, shots[d], args.session_id, order_seed,
                       confirm=args.confirm and not args.mock, out_dir=raw_dir)
        print(f"  {d}: wrote {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
