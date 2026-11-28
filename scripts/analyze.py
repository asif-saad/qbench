"""Raw data -> processed table -> result tables and figures (one command).

  python scripts/analyze.py          # real data: data/raw -> data/processed, results/
  python scripts/analyze.py --mock   # mock data: data/mock/raw -> data/mock/{processed,results}

Real-data runs refuse to continue if any row is mock, so mock numbers can never
reach results/ (SPEC.md §2).
"""

from __future__ import annotations

import argparse
import sys
import warnings

from qbench import analysis as A
from qbench.backends import REPO_ROOT
from qbench.circuits import load_config
from qbench.correction import corrected_rows, evaluate
from qbench.plots import all_figures
from qbench.process import build_table, shot_curves, valid_records
from qbench.shots import shots_summary

warnings.filterwarnings("ignore", category=DeprecationWarning)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--mock", action="store_true")
    args = p.parse_args(argv)

    exp = load_config(REPO_ROOT / "config" / "experiment.yaml")
    base = REPO_ROOT / "data" / "mock" if args.mock else REPO_ROOT / "data"
    raw, processed = base / "raw", base / "processed"
    results = base / "results" if args.mock else REPO_ROOT / "results"
    seed = exp["seeds"]["bootstrap"]
    an = exp["analysis"]

    df = build_table(raw, processed / "noisy_sim", exp["noisy_sim_repetitions"],
                     exp["seeds"]["noisy_sim_base"],
                     matched={"shots": an["comparison_shots"],
                              "subsamples": an["comparison_subsamples"],
                              "seed": exp["seeds"]["matched_subsample"]})
    if df.empty:
        print(f"no valid records in {raw}")
        return 1
    if not args.mock and df["is_mock"].any():
        print("ERROR: mock rows found in real data; refusing to write results")
        return 1
    processed.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed / "results.parquet", index=False)
    df.to_csv(processed / "results.csv", index=False)

    tables = results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    omnibus, posthoc = A.device_comparison(df)
    outputs = {
        "rq1_prediction_gap": A.prediction_gap_table(df, seed),
        "rq2_drift": A.drift_table(df, seed),
        "rq2_session_tests": A.session_tests(df),
        "rq2_device_friedman": omnibus,
        "rq2_device_posthoc": posthoc,
        "rq2_rank_stability": A.rank_stability(df).reset_index(),
        "rq2_calibration_correlation": A.calibration_drift_correlation(df),
        "c1_score_evaluation": A.score_evaluation(df),
    }
    rq3 = an["rq3"]
    curves = shot_curves(raw, rq3["shot_levels"], rq3["resamples"], exp["seeds"]["rq3_resample"])
    outputs["rq3_shot_curves"] = curves
    outputs["rq3_shots_summary"] = shots_summary(curves, rq3["target_half_width"])
    if df.groupby("device_id")["session_id"].nunique().max() >= 2:
        c2 = an["correction"]
        grid = corrected_rows(valid_records(raw, verbose=False), c2["scales_2q"],
                              c2["scales_readout"], exp["noisy_sim_repetitions"],
                              exp["seeds"]["noisy_sim_base"], processed / "correction")
        grid.to_csv(processed / "c2_grid.csv", index=False)
        outputs["c2_correction"] = evaluate(grid, df, c2["train_fraction"])
    else:
        print("C2 skipped: needs at least two sessions on a device")
    for name, table in outputs.items():
        table.to_csv(tables / f"{name}.csv", index=False)
    figs = all_figures(df, results / "figures", curves, rq3["target_half_width"])

    print(f"{len(df)} rows ({df['session_id'].nunique()} sessions, "
          f"{df['device_id'].nunique()} devices, mock={args.mock})")
    print(f"tables -> {tables.relative_to(REPO_ROOT)}: {', '.join(outputs)}")
    print(f"figures -> {', '.join(str(f.relative_to(REPO_ROOT)) for f in figs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
