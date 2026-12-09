"""Numbers and LaTeX tables for the paper, computed from the real-data results only.

  python scripts/paper_numbers.py

Reads data/processed/results.parquet, data/raw/*.json (queue times) and
results/tables/*.csv. Writes
  results/tables/paper_summary.csv   key, value (every derived number quoted in the text)
  paper/tables/rq1_gap.tex           prediction gap per circuit and device, 95% CI
  paper/tables/tests.tex             statistical tests with effect sizes, Holm p-values
Refuses to run if any row is mock.
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from qbench.backends import REPO_ROOT
from qbench.circuits import load_config
from qbench.stats import bootstrap_ci, spearman

DEVICES = ["ibm_kingston", "ibm_marrakesh", "iqm_garnet"]
LABEL = {"ibm_kingston": "Kingston", "ibm_marrakesh": "Marrakesh", "iqm_garnet": "Garnet"}
FAMILY_ORDER = ["ghz", "bv", "grover", "qft_roundtrip"]
FAMILY_LABEL = {"ghz": "GHZ", "bv": "BV", "grover": "Grover", "qft_roundtrip": "QFT"}


def fmt(x: float, d: int = 2) -> str:
    """Signed number with a real minus sign for LaTeX."""
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"  # no negative zero
    return s.replace("-", "$-$")


def summary(df: pd.DataFrame, gap: pd.DataFrame, drift: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows: list[tuple[str, object]] = []
    add = lambda k, v: rows.append((k, v))  # noqa: E731
    add("n_runs", len(df))
    add("n_sessions", df["session_id"].nunique())
    add("first_session_utc", df["submit_time_utc"].min()[:16])
    add("last_session_utc", df["submit_time_utc"].max()[:16])
    for vendor, devs in {"ibm": ["ibm_kingston", "ibm_marrakesh"], "iqm": ["iqm_garnet"]}.items():
        q = df[df["device_id"].isin(devs)]["two_qubit_gate_count"]
        add(f"{vendor}_2q_min", int(q.min()))
        add(f"{vendor}_2q_max", int(q.max()))
    for dev in DEVICES:
        g = df[df["device_id"] == dev]
        ci = bootstrap_ci(g["gap"], seed=seed)
        add(f"{dev}_mean_gap", ci.estimate)
        add(f"{dev}_mean_gap_lo", ci.low)
        add(f"{dev}_mean_gap_hi", ci.high)
        add(f"{dev}_mean_gap_n", ci.n)
        add(f"{dev}_median_cv", drift[drift["device_id"] == dev]["cv"].median())
        h = g["hours_since_calibration"].dropna()
        if len(h):
            add(f"{dev}_hours_since_cal_min", h.min())
            add(f"{dev}_hours_since_cal_max", h.max())
    add("cells", len(gap))
    add("cells_gap_ci_below_0", int((gap["gap_hi"] < 0).sum()))
    add("cells_gap_ci_above_0", int((gap["gap_lo"] > 0).sum()))
    add("cells_gap_ci_contains_0", int(((gap["gap_lo"] <= 0) & (gap["gap_hi"] >= 0)).sum()))
    s = spearman(gap["two_qubit_gate_count"], gap["gap"])
    add("spearman_gap_vs_2q_cells_rho", s.statistic)
    add("spearman_gap_vs_2q_cells_p", s.p_value)
    add("spearman_gap_vs_2q_cells_n", s.n)
    s = spearman(df["two_qubit_gate_count"], df["gap"])
    add("spearman_gap_vs_2q_runs_rho", s.statistic)
    add("spearman_gap_vs_2q_runs_p", s.p_value)
    add("spearman_gap_vs_2q_runs_n", s.n)
    return pd.DataFrame(rows, columns=["key", "value"])


def queue_times(raw_dir) -> pd.DataFrame:
    rows = []
    for path in sorted(raw_dir.glob("S*__*.json")):
        if path.name.endswith(".invalid.json"):
            continue
        r = json.loads(path.read_text())
        if r.get("is_mock"):
            continue
        rows.append({"device_id": path.name.split("__")[1], "session_id": r["session_id"],
                     "queue_time_s": r.get("queue_time_s"),
                     "submit_time_utc": r["submit_time_utc"]})
    return pd.DataFrame(rows)


def uniform_floor(exp: dict) -> list[tuple[str, float]]:
    """Hellinger fidelity a fully mixed (uniform) output would score against each ideal output."""
    from qbench.circuits import build_suite, ideal_distribution

    out = []
    for b in build_suite(exp):
        p = ideal_distribution(b.circuit)
        n = len(next(iter(p)))
        out.append((f"uniform_fidelity_{b.circuit_id}",
                    sum((v / 2 ** n) ** 0.5 for v in p.values()) ** 2))
    return out


def gap_table(gap: pd.DataFrame) -> str:
    gap = gap.assign(fo=gap["family"].map(FAMILY_ORDER.index)).sort_values(["fo", "n_qubits"])
    lines = [r"\begin{table*}[t]",
             r"\caption{Prediction gap $F_{\mathrm{hw}}-F_{\mathrm{sim}}$ per circuit and device: "
             r"mean over sessions with bootstrap 95\% CI, and the transpiled two-qubit gate count "
             r"(median over sessions). Bold: CI excludes zero.}",
             r"\label{tab:gap}", r"\centering", r"\small",
             r"\begin{tabular}{@{}l" + "rr" * len(DEVICES) + r"@{}}", r"\toprule",
             "Circuit & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{LABEL[d]}}}" for d in DEVICES)
             + r" \\",
             "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(DEVICES))),
             " & " + " & ".join(["2q & gap [95\\% CI]"] * len(DEVICES)) + r" \\", r"\midrule"]
    for cid, g in gap.groupby("circuit_id", sort=False):
        first = g.iloc[0]
        cells = []
        for d in DEVICES:
            r = g[g["device_id"] == d].iloc[0]
            txt = f"{fmt(r['gap'])} [{fmt(r['gap_lo'])}, {fmt(r['gap_hi'])}]"
            if r["gap_hi"] < 0 or r["gap_lo"] > 0:
                txt = rf"\textbf{{{fmt(r['gap'])}}} [{fmt(r['gap_lo'])}, {fmt(r['gap_hi'])}]"
            cells += [str(int(r["two_qubit_gate_count"])), txt]
        lines.append(f"{FAMILY_LABEL[first['family']]} {int(first['n_qubits'])} & "
                     + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def p_fmt(p: float) -> str:
    return r"$<$0.001" if p < 0.001 else f"{p:.3f}"


def tests_table(tables) -> str:
    st = pd.read_csv(tables / "rq2_session_tests.csv")
    fr = pd.read_csv(tables / "rq2_device_friedman.csv").iloc[0]
    ph = pd.read_csv(tables / "rq2_device_posthoc.csv")
    name = {"kruskal_wallis": "K--W", "friedman": "Friedman"}
    eff = {"epsilon_squared": r"$\varepsilon^2$", "kendalls_w": "$W$", "rank_biserial": "$r$"}
    lines = [r"\begin{table}[t]",
             r"\caption{Statistical tests. Sessions: per device, across sessions (Friedman with "
             r"circuits as blocks). Devices: fidelity at 2048 matched shots, (circuit, session) "
             r"as blocks; post hoc Wilcoxon signed-rank. K--W: Kruskal--Wallis. Holm correction across the three devices "
             r"for each session test, and across the three pairs post hoc.}",
             r"\label{tab:tests}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}llrrl@{}}", r"\toprule",
             r"Comparison & Test & Stat. & $p_{\mathrm{Holm}}$ & Effect \\", r"\midrule"]
    for _, r in st.iterrows():
        lines.append(f"Sessions, {LABEL[r['device_id']]} & {name[r['test']]} & "
                     f"{r['statistic']:.1f} & {p_fmt(r['p_holm'])} & "
                     f"{eff[r['effect_name']]} = {r['effect']:.2f} \\\\")
    lines.append(r"\midrule")
    lines.append(f"Devices (3) & Friedman & {fr['statistic']:.1f} & {p_fmt(fr['p'])} & "
                 f"{eff[fr['effect_name']]} = {fr['effect']:.2f} \\\\")
    for _, r in ph.iterrows():
        lines.append(f"{LABEL[r['device_a']]} vs {LABEL[r['device_b']]} & Wilcoxon & "
                     f"{r['statistic']:.0f} & {p_fmt(r['p_holm'])} & "
                     f"{eff['rank_biserial']} = {r['rank_biserial']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> int:
    exp = load_config(REPO_ROOT / "config" / "experiment.yaml")
    df = pd.read_parquet(REPO_ROOT / "data" / "processed" / "results.parquet")
    if df["is_mock"].any():
        print("ERROR: mock rows in processed results; refusing")
        return 1
    tables = REPO_ROOT / "results" / "tables"
    gap = pd.read_csv(tables / "rq1_prediction_gap.csv")
    drift = pd.read_csv(tables / "rq2_drift.csv")
    out = summary(df, gap, drift, exp["seeds"]["bootstrap"])
    q = queue_times(REPO_ROOT / "data" / "raw")
    extra = []
    for dev in DEVICES:
        s = q[q["device_id"] == dev]["queue_time_s"].dropna()
        extra += [(f"{dev}_queue_s_min", s.min()), (f"{dev}_queue_s_max", s.max()),
                  (f"{dev}_queue_s_median", s.median())]
    qs = q["queue_time_s"].dropna()
    extra += [("jobs", len(q)), ("jobs_queue_under_60s", int((qs < 60).sum())),
              ("jobs_queue_over_1h", int((qs > 3600).sum())), ("queue_s_max", qs.max())]
    t = pd.to_datetime(q["submit_time_utc"], format="ISO8601")
    spread = t.groupby(q["session_id"]).agg(lambda x: (x.max() - x.min()).total_seconds())
    extra += [("max_submit_spread_within_session_s", spread.max())]
    extra += uniform_floor(exp)
    out = pd.concat([out, pd.DataFrame(extra, columns=["key", "value"])], ignore_index=True)
    out.to_csv(tables / "paper_summary.csv", index=False)
    tex = REPO_ROOT / "paper" / "tables"
    tex.mkdir(parents=True, exist_ok=True)
    (tex / "rq1_gap.tex").write_text(gap_table(gap))
    (tex / "tests.tex").write_text(tests_table(tables))
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
