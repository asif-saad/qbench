"""Analyses on the tidy table (SPEC.md §10): RQ1 gap, RQ2 drift, C1 score evaluation.

Every function takes the processed DataFrame (one row per job x circuit) and
returns a DataFrame ready to save as a table. Sample sizes are always included.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qbench.score import leave_one_session_out
from qbench.stats import (
    bootstrap_ci,
    coefficient_of_variation,
    friedman,
    holm,
    kruskal_wallis,
    spearman,
    wilcoxon_signed_rank,
)

CIRCUIT_KEYS = ["family", "n_qubits", "circuit_id"]


def _ci_cols(prefix: str, values, seed: int) -> dict:
    ci = bootstrap_ci(values, seed=seed)
    return {prefix: ci.estimate, f"{prefix}_lo": ci.low, f"{prefix}_hi": ci.high}


def prediction_gap_table(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """RQ1: per device and circuit, mean hardware / simulator fidelity and gap, with CIs."""
    rows = []
    for (dev, fam, n, cid), g in df.groupby(["device_id", *CIRCUIT_KEYS]):
        rows.append({"device_id": dev, "family": fam, "n_qubits": n, "circuit_id": cid,
                     "n_sessions": len(g),
                     "two_qubit_gate_count": g["two_qubit_gate_count"].median(),
                     **_ci_cols("hw_fidelity", g["hw_fidelity"], seed),
                     **_ci_cols("sim_fidelity", g["sim_fidelity"], seed),
                     **_ci_cols("gap", g["gap"], seed)})
    return pd.DataFrame(rows)


def drift_table(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """RQ2: per device and circuit, fidelity across sessions (mean with CI, CV)."""
    rows = []
    for (dev, cid), g in df.groupby(["device_id", "circuit_id"]):
        rows.append({"device_id": dev, "circuit_id": cid, "n_sessions": len(g),
                     **_ci_cols("hw_fidelity", g["hw_fidelity"], seed),
                     "cv": coefficient_of_variation(g["hw_fidelity"]) if len(g) > 1 else np.nan,
                     "min": g["hw_fidelity"].min(), "max": g["hw_fidelity"].max()})
    return pd.DataFrame(rows)


def _session_matrix(g: pd.DataFrame) -> pd.DataFrame:
    """circuits x sessions matrix of hardware fidelity (complete circuits only)."""
    return g.pivot_table(index="circuit_id", columns="session_id", values="hw_fidelity").dropna()


def session_tests(df: pd.DataFrame) -> pd.DataFrame:
    """RQ2: per device, do sessions differ?

    - Kruskal-Wallis with sessions as groups (circuits pooled), as SPEC.md states.
    - Friedman with circuits as blocks and sessions as treatments (preferred: it
      removes the large between-circuit differences); only with >= 3 sessions.
    Holm correction within each test family across devices.
    """
    rows = []
    for dev, g in df.groupby("device_id"):
        m = _session_matrix(g)
        if m.shape[1] < 2:
            continue
        tests = [kruskal_wallis([m[s].values for s in m.columns])]
        if m.shape[1] >= 3:  # Friedman needs at least three treatments
            tests.append(friedman(m.values))
        for r in tests:
            rows.append({"device_id": dev, "test": r.name, "statistic": r.statistic,
                         "p": r.p_value, "effect": r.effect_size, "effect_name": r.effect_name,
                         "n_circuits": m.shape[0], "n_sessions": m.shape[1]})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = out.groupby("test")["p"].transform(lambda p: holm(p.tolist()))
    return out


# Cross-device comparisons use fidelity at a common shot count (IBM 8192 vs IQM 2048).
CROSS_DEVICE_VALUE = "hw_fidelity_matched"


def device_comparison(df: pd.DataFrame, value: str = CROSS_DEVICE_VALUE
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """RQ2: Friedman across devices (blocks = session x circuit), Wilcoxon post-hoc, Holm."""
    wide = df.pivot_table(index=["session_id", "circuit_id"], columns="device_id",
                          values=value).dropna()
    devices = list(wide.columns)
    omnibus = pd.DataFrame()
    if len(devices) >= 3:
        r = friedman(wide.values)
        omnibus = pd.DataFrame([{"test": r.name, "statistic": r.statistic, "p": r.p_value,
                                 "effect": r.effect_size, "effect_name": r.effect_name,
                                 "n_blocks": r.n, "n_devices": len(devices)}])
    pairs = []
    for i, a in enumerate(devices):
        for b in devices[i + 1:]:
            r = wilcoxon_signed_rank(wide[a], wide[b])
            pairs.append({"device_a": a, "device_b": b, "statistic": r.statistic,
                          "p": r.p_value, "rank_biserial": r.effect_size, "n": r.n,
                          "median_diff": float(np.median(wide[a] - wide[b]))})
    posthoc = pd.DataFrame(pairs)
    if not posthoc.empty:
        posthoc["p_holm"] = holm(posthoc["p"].tolist())
    return omnibus, posthoc


def rank_stability(df: pd.DataFrame, value: str = CROSS_DEVICE_VALUE) -> pd.DataFrame:
    """RQ2: device rank per session by mean fidelity over the circuits all devices ran."""
    wide = df.pivot_table(index=["session_id", "circuit_id"], columns="device_id",
                          values=value).dropna()
    means = wide.groupby("session_id").mean()
    return means.rank(axis=1, ascending=False).astype(int).add_prefix("rank_")


def calibration_drift_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """RQ2: Spearman between within-(device, circuit) deviations of fidelity and of the
    calibration error on the qubits/pairs used (2q error, readout error)."""
    d = df.copy()
    grp = d.groupby(["device_id", "circuit_id"])
    out = []
    for col in ("used_mean_2q_error", "used_mean_readout_error"):
        x = d[col] - grp[col].transform("mean")
        y = d["hw_fidelity"] - grp["hw_fidelity"].transform("mean")
        ok = x.notna() & y.notna() & (grp["hw_fidelity"].transform("size") > 1)
        if ok.sum() < 3 or np.allclose(x[ok], 0, atol=1e-12):  # no calibration change
            out.append({"calibration_variable": col, "rho": np.nan, "p": np.nan,
                        "n": int(ok.sum())})
            continue
        r = spearman(x[ok], y[ok])
        out.append({"calibration_variable": col, "rho": r.statistic, "p": r.p_value,
                    "n": r.n})
    return pd.DataFrame(out)


PREDICTORS = {"esp": 1, "sim_fidelity": 1, "baseline_2q": -1, "baseline_depth_x_2q": -1}


def score_evaluation(df: pd.DataFrame) -> pd.DataFrame:
    """C1: Spearman with observed fidelity and leave-one-session-out MAE / R^2 per predictor.

    Baselines grow with expected error, so their rho is expected to be negative.
    """
    rows = []
    for pred in PREDICTORS:
        d = df[[pred, "hw_fidelity", "session_id"]].dropna()
        r = spearman(d[pred], d["hw_fidelity"])
        row = {"predictor": pred, "spearman_rho": r.statistic, "p": r.p_value, "n": r.n}
        if d["session_id"].nunique() >= 2:
            cv = leave_one_session_out(d, pred, "hw_fidelity")
            row |= {"loso_mae": cv["mae"], "loso_r2": cv["r2"], "folds": cv["folds"]}
        rows.append(row)
    return pd.DataFrame(rows)
