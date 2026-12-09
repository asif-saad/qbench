# qbench: calibration-based simulators vs. real quantum hardware

Benchmark and drift study. Twelve well-known circuits (GHZ, Bernstein-Vazirani,
Grover, QFT round-trip; three sizes each) run on IBM Heron (`ibm_marrakesh`,
`ibm_kingston`) and IQM Garnet in several sessions. Each run is compared with
the ideal distribution and with a noisy simulator built from the calibration
snapshot taken just before submission.

**Dataset:** 7 sessions (1 Nov -- 5 Dec 2026) x 3 devices x 12 circuits = 252 runs;
8192 shots per circuit on IBM, 2048 on IQM. Paper source: `paper/` (`make paper`).

## Setup

```
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements-lock.txt
uv pip install --python .venv -e . --no-deps
cp .env.example .env        # fill in tokens; never commit .env
.venv/bin/python -m pytest -q
```

Only the data-collection scripts need tokens. Analysis runs offline from `data/raw/`.

## Reproduce the results

```
make analyze      # data/raw -> data/processed -> results/tables, results/figures
make paper        # paper numbers and tables, copy figures, build paper/main.pdf (needs LaTeX with IEEEtran)
```

`scripts/analyze.py` reads every valid raw record and builds the tidy table
`data/processed/results.{parquet,csv}`. Noisy simulations are cached in
`data/processed/` (the first run takes a few minutes). It then writes every table
and figure. It refuses to write results if any row is mock data.

| Output | Content |
|---|---|
| `rq1_prediction_gap` | hardware vs simulator fidelity and gap per device and circuit, bootstrap 95% CIs |
| `rq2_*` | drift per circuit (CV), session tests, device Friedman / Wilcoxon (Holm), rank stability, calibration-drift correlation |
| `c1_score_evaluation` | ESP, simulator and baseline predictors: Spearman, leave-one-session-out MAE / R² |
| `c2_correction` | simulator error-rate scaling fitted on early sessions, gap before / after on later ones |
| `rq3_shot_curves`, `rq3_shots_summary` | CI half-width vs shot count from resampling stored counts |
| `fig1`–`fig5` | predicted vs observed, fidelity vs 2q count, drift, ESP, shots |

## Collecting data (spends QPU time)

Every hardware command is a dry run unless `--confirm` is given, and a budget
guard refuses submissions over the remaining free-tier allowance.

```
python scripts/pilot.py                      # QPU seconds per job (dry run)
python scripts/submit_session.py --session-id S02 --session-index 2 --devices ibm_kingston
python scripts/resume_pending.py [device]    # finish submitted jobs whose results were not saved
scripts/run_session.sh S08 8 [--confirm]     # all devices in parallel, then the analysis
```

Raw records (`data/raw/<session>__<device>__<job id>.json`) hold the counts, the
transpiled circuits (QPY), the layout, the full calibration snapshot, timestamps,
QPU seconds, seeds and package versions. They are never edited. Corrections to
IBM's reported usage are appended to `data/raw/usage_amendments.jsonl`.

## Development without hardware

```
make mock         # mock sessions on fake backends, then the analysis on them
```

Mock data carries `is_mock=true` and lives in `data/mock/` (git-ignored).

## Layout

`config/` (experiment and device settings, seeds), `src/qbench/` (library),
`scripts/` (entry points), `data/raw/` (immutable records), `data/reference/`
(one-off calibration and transpile references, not experiment data), `results/`,
`paper/`, `tests/`.

## License and citation

Code: MIT (`LICENSE`). Data in `data/` and `results/`: CC BY 4.0. To cite, see `CITATION.cff`.
