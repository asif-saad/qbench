"""Calibration snapshots: capture at run time, normalise across providers (SPEC.md §7-8).

The raw snapshot (provider format, stored verbatim in each job record) is the
source of truth. `normalize` reduces it to one provider-independent form used by
the ESP score and the IQM noise model:

    {"source_format", "timestamp",
     "qubits": {"<physical index>": {"t1_s", "t2_s", "readout_error",
                                     "p_meas1_prep0", "p_meas0_prep1", "sq_error"}},
     "pairs":  {"<a>__<b>" (a < b): two-qubit gate error},
     "pair_durations": {"<a>__<b>": two-qubit gate duration in s}}
    Per-qubit entries also carry sq_duration_s and readout_duration_s.

Field choices (PROGRESS.md, 2026-10-31):
- IBM: T1/T2 converted from us to s; sq_error = `sx` gate_error; pairs = `cz`
  gate_error (identical in both directions on the snapshots checked).
- IQM: readout = `metrics.ssro.measure.constant` without heralding (what a plain
  `measure` uses); sq_error = 1 - `metrics.rb.prx.drag_crf_sx` fidelity; pairs =
  1 - `metrics.irb.cz.slepian_crf` fidelity; t2_s = T2 echo (IBM's T2 is an echo
  measurement); Ramsey T2 kept as t2_ramsey_s.
- Durations: IBM `gate_length` / `readout_length`; IQM `gates.<gate>.<impl>.<locus>.duration`
  from the calibration set (stored in the snapshot as `gate_durations`).
- Missing values are None, never filled in here.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from qbench.backends import BackendAdapter


def snapshot(adapter: BackendAdapter) -> dict:
    """Capture the device calibration now (call immediately before submission)."""
    cal = adapter.get_calibration()
    cal["captured_at_utc"] = datetime.now(timezone.utc).isoformat()
    cal["is_mock"] = adapter.is_mock
    return cal


def pair_key(a: int, b: int) -> str:
    """Canonical undirected pair key."""
    return f"{min(a, b)}__{max(a, b)}"


def _empty_qubit() -> dict[str, float | None]:
    return {k: None for k in ("t1_s", "t2_s", "readout_error", "p_meas1_prep0",
                              "p_meas0_prep1", "sq_error", "sq_duration_s",
                              "readout_duration_s")}


# ------------------------------------------------------------------ IBM

_IBM_QUBIT_FIELDS = {"readout_error": "readout_error", "prob_meas1_prep0": "p_meas1_prep0",
                     "prob_meas0_prep1": "p_meas0_prep1"}
_US = {"us": 1e-6, "ns": 1e-9, "ms": 1e-3, "s": 1.0}


def _normalize_ibm(snap: dict) -> dict:
    props = snap["properties"]
    qubits: dict[str, dict] = {}
    for idx, params in enumerate(props["qubits"]):
        q = _empty_qubit()
        for p in params:
            if p["name"] in ("T1", "T2"):
                q[f"t{p['name'][1]}_s"] = p["value"] * _US[p.get("unit") or "us"]
            elif p["name"] in _IBM_QUBIT_FIELDS:
                q[_IBM_QUBIT_FIELDS[p["name"]]] = p["value"]
            elif p["name"] == "readout_length":
                q["readout_duration_s"] = p["value"] * _US[p.get("unit") or "ns"]
        qubits[str(idx)] = q
    pairs: dict[str, list[float]] = {}
    pair_durations: dict[str, float] = {}
    for g in props["gates"]:
        params = {p["name"]: p for p in g["parameters"]}
        length = params.get("gate_length")
        dur = None if length is None else length["value"] * _US[length.get("unit") or "ns"]
        err = params.get("gate_error", {}).get("value")
        if g["gate"] == "sx":
            qubits[str(g["qubits"][0])]["sq_error"] = err
            qubits[str(g["qubits"][0])]["sq_duration_s"] = dur
        elif g["gate"] == "cz":
            if err is not None:
                pairs.setdefault(pair_key(*g["qubits"]), []).append(err)
            if dur is not None:
                pair_durations[pair_key(*g["qubits"])] = dur
    return {
        "source_format": snap["format"],
        "timestamp": snap["last_update_date"],
        "qubits": qubits,
        "pairs": {k: sum(v) / len(v) for k, v in pairs.items()},
        "pair_durations": pair_durations,
    }


# ------------------------------------------------------------------ IQM

_IQM_PATTERNS: list[tuple[re.Pattern, str, bool]] = [
    # (pattern, normalised field, value is a fidelity -> store 1 - value)
    (re.compile(r"^characterization\.model\.(QB\d+)\.t1_time$"), "t1_s", False),
    (re.compile(r"^characterization\.model\.(QB\d+)\.t2_echo_time$"), "t2_s", False),
    (re.compile(r"^characterization\.model\.(QB\d+)\.t2_time$"), "t2_ramsey_s", False),
    (re.compile(r"^metrics\.ssro\.measure\.constant\.(QB\d+)\.assignment_error$"),
     "readout_error", False),
    (re.compile(r"^metrics\.ssro\.measure\.constant\.(QB\d+)\.error_0_to_1$"),
     "p_meas1_prep0", False),
    (re.compile(r"^metrics\.ssro\.measure\.constant\.(QB\d+)\.error_1_to_0$"),
     "p_meas0_prep1", False),
    (re.compile(r"^metrics\.rb\.prx\.drag_crf_sx\.(QB\d+)\.fidelity(:.*)?$"), "sq_error", True),
]
_IQM_CZ = re.compile(r"^metrics\.irb\.cz\.slepian_crf\.(QB\d+)__(QB\d+)\.fidelity(:.*)?$")
_IQM_DUR_1Q = {
    re.compile(r"^gates\.prx\.drag_crf_sx\.(QB\d+)\.duration$"): "sq_duration_s",
    re.compile(r"^gates\.measure\.constant\.(QB\d+)\.duration$"): "readout_duration_s",
}
_IQM_DUR_CZ = re.compile(r"^gates\.cz\.slepian_crf\.(QB\d+)__(QB\d+)\.duration$")


def _iqm_durations(snap: dict, name_to_idx: dict[str, int], qubits: dict,
                   pair_durations: dict[str, float]) -> None:
    """Fill gate durations (seconds) from the snapshot's calibration-set observations."""
    for obs in snap.get("gate_durations", []):
        field, value = obs["dut_field"], obs["value"]
        if (m := _IQM_DUR_CZ.match(field)) and m[1] in name_to_idx and m[2] in name_to_idx:
            pair_durations[pair_key(name_to_idx[m[1]], name_to_idx[m[2]])] = value
            continue
        for pat, key in _IQM_DUR_1Q.items():
            if (m := pat.match(field)) and m[1] in name_to_idx:
                qubits[str(name_to_idx[m[1]])][key] = value


def _normalize_iqm(snap: dict) -> dict:
    name_to_idx = {name: int(i) for i, name in snap["qubit_names"].items()}
    qubits = {str(i): {**_empty_qubit(), "t2_ramsey_s": None} for i in name_to_idx.values()}
    pairs: dict[str, float] = {}
    pair_durations: dict[str, float] = {}
    _iqm_durations(snap, name_to_idx, qubits, pair_durations)
    for obs in snap["quality_metric_set"]["observations"]:
        if obs.get("invalid"):
            continue
        field, value = obs["dut_field"], obs["value"]
        if m := _IQM_CZ.match(field):
            if m[1] in name_to_idx and m[2] in name_to_idx:
                pairs[pair_key(name_to_idx[m[1]], name_to_idx[m[2]])] = 1.0 - value
            continue
        for pat, key, is_fidelity in _IQM_PATTERNS:
            if (m := pat.match(field)) and m[1] in name_to_idx:
                qubits[str(name_to_idx[m[1]])][key] = 1.0 - value if is_fidelity else value
                break
    return {
        "source_format": snap["format"],
        "timestamp": snap["quality_metric_set"]["created_timestamp"],
        "calibration_set_id": snap.get("calibration_set_id"),
        "qubits": qubits,
        "pairs": pairs,
        "pair_durations": pair_durations,
    }


def _normalize_iqm_fake(snap: dict) -> dict:
    """IQM fake error profile. Its gate numbers are depolarizing parameters, not
    benchmarked errors; acceptable because mock data never reaches the paper."""
    ep = snap["error_profile"]
    name_to_idx = {name: int(i) for i, name in snap["qubit_names"].items()}
    qubits = {}
    for name, i in name_to_idx.items():
        ro = ep["readout_errors"].get(name, {})
        p01, p10 = ro.get("0"), ro.get("1")
        qubits[str(i)] = {
            **_empty_qubit(),
            "t1_s": ep["t1s"].get(name) and ep["t1s"][name] * 1e-9,
            "t2_s": ep["t2s"].get(name) and ep["t2s"][name] * 1e-9,
            "p_meas1_prep0": p01,
            "p_meas0_prep1": p10,
            "readout_error": None if p01 is None or p10 is None else (p01 + p10) / 2,
            "sq_error": ep["single_qubit_gate_depolarizing_error_parameters"].get("prx", {}).get(name),
            "sq_duration_s": ep["single_qubit_gate_durations"].get("prx", 0) * 1e-9 or None,
        }
    pairs = {}
    for key, err in ep["two_qubit_gate_depolarizing_error_parameters"].get("cz", {}).items():
        a, b = key.split("__")
        if a in name_to_idx and b in name_to_idx:
            pairs[pair_key(name_to_idx[a], name_to_idx[b])] = err
    cz_ns = ep["two_qubit_gate_durations"].get("cz")
    return {"source_format": snap["format"], "timestamp": snap.get("captured_at_utc"),
            "qubits": qubits, "pairs": pairs,
            "pair_durations": {k: cz_ns * 1e-9 for k in pairs} if cz_ns else {}}


_NORMALIZERS = {
    "ibm_backend_properties": _normalize_ibm,
    "iqm_quality_metric_set": _normalize_iqm,
    "iqm_fake_error_profile": _normalize_iqm_fake,
}


def normalize(snap: dict) -> dict:
    """Provider-independent per-qubit / per-pair calibration (see module docstring)."""
    return _NORMALIZERS[snap["format"]](snap)


def restrict(norm: dict, physical_qubits: list[int]) -> dict:
    """Keep only the given qubits and the pairs between them."""
    keep = {str(q) for q in physical_qubits}
    return {
        **norm,
        "qubits": {q: v for q, v in norm["qubits"].items() if q in keep},
        "pairs": {k: v for k, v in norm["pairs"].items() if set(k.split("__")) <= keep},
    }


# ------------------------------------------------------- IBM offline properties

def ibm_backend_properties(snap: dict) -> Any:
    """Rebuild BackendProperties from a saved IBM snapshot (for Aer noise models).

    Live IBM properties omit qubit frequency, and occasionally T1/T2 for a qubit.
    The returned object reports those as None instead of raising, so Aer applies
    its own conventions (frequency unused at temperature 0; missing T2 -> 2*T1).
    """
    from qiskit_ibm_runtime.models import BackendProperties
    from qiskit_ibm_runtime.models.exceptions import BackendPropertyError

    class _LenientProperties(BackendProperties):
        def _or_none(self, getter, qubit):
            try:
                return getter(qubit)
            except BackendPropertyError:
                return None

        def frequency(self, qubit):
            return self._or_none(super().frequency, qubit)

        def t1(self, qubit):
            return self._or_none(super().t1, qubit)

        def t2(self, qubit):
            return self._or_none(super().t2, qubit)

    if snap["format"] != "ibm_backend_properties":
        raise ValueError(f"not an IBM snapshot: {snap['format']}")
    return _LenientProperties.from_dict(snap["properties"])
