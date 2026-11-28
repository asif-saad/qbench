"""Estimated success probability (ESP) and baseline predictors (SPEC.md §10, C1).

ESP = prod over gates (1 - gate error) * prod over measured qubits (1 - readout error),
from the session's calibration snapshot and the transpiled circuit as submitted.
Virtual Z rotations (`rz`) are error-free; barriers, delays and measurements are
not gates. Any other single-qubit gate uses the qubit's `sq_error`; two-qubit gates
use the pair's error. A missing calibration value makes ESP NaN (never guessed).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit

from qbench.calibration import pair_key
from qbench.transpile import NON_GATE_OPS, measured_physical_qubits

VIRTUAL_GATES = frozenset({"rz"})


def esp(transpiled: QuantumCircuit, norm: dict) -> float:
    """Estimated success probability (see module docstring)."""
    log_p = 0.0
    for inst in transpiled.data:
        name = inst.operation.name
        if name in NON_GATE_OPS or name in VIRTUAL_GATES:
            continue
        qs = [transpiled.find_bit(q).index for q in inst.qubits]
        if len(qs) == 1:
            err = norm["qubits"].get(str(qs[0]), {}).get("sq_error")
        elif len(qs) == 2:
            err = norm["pairs"].get(pair_key(*qs))
        else:
            raise ValueError(f"unexpected {len(qs)}-qubit gate {name}")
        if err is None:
            return float("nan")
        if err >= 1:
            return 0.0
        log_p += math.log1p(-err)
    for q in measured_physical_qubits(transpiled):
        err = norm["qubits"].get(str(q), {}).get("readout_error")
        if err is None:
            return float("nan")
        log_p += math.log1p(-err)
    return math.exp(log_p)


def baseline_predictors(two_qubit_gate_count: int, depth: int) -> dict[str, float]:
    """Baselines (a) 2q count and (b) depth x 2q count (larger = worse)."""
    return {"baseline_2q": float(two_qubit_gate_count),
            "baseline_depth_x_2q": float(depth * two_qubit_gate_count)}


def leave_one_session_out(df: pd.DataFrame, predictor: str, target: str,
                          group: str = "session_id") -> dict[str, float]:
    """Fit target ~ a + b * predictor on all sessions but one; score the held-out one.

    Returns pooled held-out MAE and R^2 (R^2 against the held-out mean of the
    target, i.e. 1 - SSE / SST over all held-out points), plus the fold count.
    """
    d = df[[predictor, target, group]].dropna()
    preds = pd.Series(index=d.index, dtype=float)
    groups = d[group].unique()
    if len(groups) < 2:
        raise ValueError("need at least two sessions")
    for g in groups:
        train, test = d[d[group] != g], d[d[group] == g]
        b, a = np.polyfit(train[predictor], train[target], 1)
        preds[test.index] = a + b * test[predictor]
    resid = d[target] - preds
    sst = ((d[target] - d[target].mean()) ** 2).sum()
    return {"mae": float(resid.abs().mean()),
            "r2": float(1 - (resid ** 2).sum() / sst) if sst > 0 else float("nan"),
            "n": int(len(d)), "folds": int(len(groups))}
