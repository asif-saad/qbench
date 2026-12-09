"""Paper figures: vector PDF at IEEE column width.

Colour follows the device, never its rank: each device keeps one categorical slot
in every figure (validated three-slot palette; 3 series max), and each device also
has its own marker shape so identity never depends on colour alone (print, CVD).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLUMN_IN = 3.5  # IEEEtran column width
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a"]  # blue, orange, aqua
MARKERS = ["o", "s", "^"]
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# Fixed slot per device; mocks share the slot of the device they stand in for.
DEVICE_SLOT = {"ibm_marrakesh": 0, "ibm_fez": 0, "mock_fez": 0, "ibm_kingston": 1,
               "mock_marrakesh": 1, "iqm_garnet": 2, "mock_garnet": 2}
FAMILY_LABEL = {"ghz": "GHZ", "bv": "Bernstein-Vazirani", "grover": "Grover",
                "qft_roundtrip": "QFT round-trip"}

STYLE = {
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "font.family": "sans-serif",
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK_2,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
}


def _device_style(device: str) -> dict:
    slot = DEVICE_SLOT.get(device)
    if slot is None:
        raise ValueError(f"no colour slot for {device!r}; add it to DEVICE_SLOT (max 3)")
    return {"color": SLOTS[slot], "marker": MARKERS[slot]}


def _devices(df: pd.DataFrame) -> list[str]:
    return sorted(df["device_id"].unique(), key=lambda d: DEVICE_SLOT.get(d, 99))


def _identity(ax) -> None:
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--", zorder=1, label="y = x")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")


def _scatter_by_device(ax, df: pd.DataFrame, x: str, y: str) -> None:
    for dev in _devices(df):
        d = df[df["device_id"] == dev]
        ax.scatter(d[x], d[y], s=14, linewidths=0.5, edgecolors="white", alpha=0.9,
                   zorder=3, label=dev, **_device_style(dev))


def predicted_vs_observed(df: pd.DataFrame, path: Path) -> Path:
    """Fig. 1: noisy-simulator vs hardware Hellinger fidelity, one point per circuit x session."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN_IN, COLUMN_IN * 0.9))
        _identity(ax)
        _scatter_by_device(ax, df, "sim_fidelity", "hw_fidelity")
        ax.set_xlabel("Predicted fidelity (calibration-based noisy simulator)")
        ax.set_ylabel("Observed fidelity (hardware)")
        ax.legend(loc="upper left")
        return _save(fig, path)


def fidelity_vs_2q(df: pd.DataFrame, path: Path) -> Path:
    """Fig. 2: hardware fidelity vs two-qubit gate count, small multiples by family.

    Points are means over sessions; bars span the session min to max.
    """
    families = [f for f in FAMILY_LABEL if f in set(df["family"])]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(COLUMN_IN, COLUMN_IN * 0.85),
                                 sharey=True, constrained_layout=True)
        for ax, fam in zip(axes.flat, families):
            d = df[df["family"] == fam]
            for dev in _devices(d):
                g = (d[d["device_id"] == dev].groupby("circuit_id")
                     .agg(x=("two_qubit_gate_count", "median"), m=("hw_fidelity", "mean"),
                          lo=("hw_fidelity", "min"), hi=("hw_fidelity", "max")).sort_values("x"))
                st = _device_style(dev)
                ax.errorbar(g["x"], g["m"], yerr=[g["m"] - g["lo"], g["hi"] - g["m"]],
                            color=st["color"], marker=st["marker"], ms=3.5, lw=1.2,
                            elinewidth=0.8, capsize=0, mec="white", mew=0.4, label=dev)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_title(FAMILY_LABEL[fam], color=INK_2, loc="left")
            ax.set_ylim(0, 1.02)
        for ax in axes.flat[len(families):]:
            ax.set_visible(False)
        fig.supxlabel("Two-qubit gates after transpilation (log scale)", fontsize=7, color=INK_2)
        fig.supylabel("Observed fidelity", fontsize=7, color=INK_2)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=3)
        return _save(fig, path)


def drift(df: pd.DataFrame, path: Path) -> Path:
    """Fig. 3: per device, each circuit's fidelity minus its own mean, across sessions."""
    devices = _devices(df)
    sessions = sorted(df["session_id"].unique(),
                      key=lambda s: df.loc[df["session_id"] == s, "submit_time_utc"].min())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(devices), figsize=(COLUMN_IN, COLUMN_IN * 0.55),
                                 sharey=True, constrained_layout=True, squeeze=False)
        for ax, dev in zip(axes[0], devices):
            d = df[df["device_id"] == dev].copy()
            d["dev"] = d["hw_fidelity"] - d.groupby("circuit_id")["hw_fidelity"].transform("mean")
            wide = d.pivot_table(index="session_id", columns="circuit_id", values="dev")
            wide = wide.reindex([s for s in sessions if s in wide.index])
            x = np.arange(len(wide))
            for cid in wide.columns:
                ax.plot(x, wide[cid], color=MUTED, lw=0.6, alpha=0.6)
            st = _device_style(dev)
            ax.plot(x, wide.median(axis=1), color=st["color"], marker=st["marker"], lw=2,
                    ms=4, mec="white", mew=0.4, label="median over circuits")
            ax.axhline(0, color=AXIS, lw=0.6)
            ax.set_xticks(x, wide.index, rotation=90)
            ax.set_title(dev, color=INK_2, loc="left")
        axes[0][0].set_ylabel("Fidelity minus circuit mean")
        fig.supxlabel("Session (chronological)", fontsize=7, color=INK_2)
        return _save(fig, path)


def esp_vs_observed(df: pd.DataFrame, path: Path) -> Path:
    """Fig. 4: estimated success probability vs observed fidelity."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN_IN, COLUMN_IN * 0.9))
        _identity(ax)
        _scatter_by_device(ax, df, "esp", "hw_fidelity")
        ax.set_xlabel("Estimated success probability (ESP, calibration)")
        ax.set_ylabel("Observed fidelity (hardware)")
        ax.legend(loc="upper left")
        return _save(fig, path)


def shots_curve(curves: pd.DataFrame, path: Path, target: float) -> Path:
    """Fig. 5: bootstrap CI half-width of fidelity vs shots, with the 1/sqrt(N) reference.

    Lines are medians over circuits and sessions per device.
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN_IN, COLUMN_IN * 0.7))
        top = None
        for dev in _devices(curves):
            m = curves[curves["device_id"] == dev].groupby("shots_level")["half_width"].median()
            st = _device_style(dev)
            ax.plot(m.index, m.values, color=st["color"], marker=st["marker"], lw=1.2, ms=3.5,
                    mec="white", mew=0.4, label=dev, zorder=3)
            if top is None or m.index.max() > top[0]:
                top = (m.index.max(), m.iloc[-1])
        n = np.geomspace(curves["shots_level"].min(), curves["shots_level"].max(), 50)
        ax.plot(n, top[1] * np.sqrt(top[0] / n), color=MUTED, lw=0.8, ls="--",
                label=r"$\propto 1/\sqrt{N}$", zorder=2)
        ax.axhline(target, color=AXIS, lw=0.8, ls=":", zorder=1)
        ax.text(n[0], target, f" target ±{target:g}", va="bottom", color=INK_2, fontsize=6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Shots N")
        ax.set_ylabel("95% CI half-width of fidelity")
        ax.legend(loc="upper right")
        return _save(fig, path)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})  # no timestamp: identical bytes on rerun
    plt.close(fig)
    return path


def all_figures(df: pd.DataFrame, out_dir: Path, curves: pd.DataFrame | None = None,
                target: float = 0.02) -> list[Path]:
    """Write every figure to `out_dir` (Fig. 5 only when shot curves are given)."""
    figs = [
        predicted_vs_observed(df, out_dir / "fig1_predicted_vs_observed.pdf"),
        fidelity_vs_2q(df, out_dir / "fig2_fidelity_vs_2q.pdf"),
        drift(df, out_dir / "fig3_drift.pdf"),
        esp_vs_observed(df, out_dir / "fig4_esp_vs_observed.pdf"),
    ]
    if curves is not None and not curves.empty:
        figs.append(shots_curve(curves, out_dir / "fig5_shots.pdf", target))
    return figs
