"""Ideal and calibration-based noisy simulation (SPEC.md §8).

Both providers get the same noise-model recipe: Aer's
`NoiseModel.from_backend_properties` (gate error as depolarizing + thermal
relaxation over the gate duration, plus per-qubit readout error).
- IBM: built from the saved BackendProperties in the session's snapshot.
- IQM: the normalised snapshot is rewritten as a BackendProperties dict
  (gates `r` and `cz`, T1/T2, readout, durations) and passed to the same builder.
- Readout error is applied once, as a classical confusion matrix. IBM Heron
  properties also list `measure` as a gate whose gate_error equals the qubit's
  readout_error (identical on all 156 qubits, 2026-11-01 snapshots); Aer would turn
  that into a second, depolarizing error on every measurement. Measure-type gate
  entries are therefore dropped (IQM has none), so both vendors get the same model.

Noisy runs use the session's saved snapshot, the transpiled circuit exactly as
submitted, the same shot count, and `repetitions` seeded repetitions in one Aer
call. Aer derives one seed per repetition from the base seed; those seeds are
returned and logged.
"""

from __future__ import annotations

from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

from qbench.calibration import ibm_backend_properties, normalize
from qbench.circuits import ideal_distribution

IQM_1Q_GATE = "r"
IQM_2Q_GATE = "cz"
MEASURE_GATES = frozenset({"measure", "measure_2", "measure_reset", "measure_reset_2"})
# Bump when the noise-model recipe changes, so cached simulations are redone.
NOISE_MODEL_VERSION = 2


@dataclass(frozen=True)
class NoisyResult:
    """Counts of each repetition and the seed Aer used for it."""

    counts: list[dict[str, int]]
    seeds: list[int]
    base_seed: int


def _param(name: str, value: float | None, unit: str, date: str) -> list[dict]:
    return [] if value is None else [{"date": date, "name": name, "unit": unit, "value": value}]


def iqm_properties_dict(snap: dict) -> dict:
    """BackendProperties-format dict from an IQM snapshot (real or fake).

    Units follow IBM's: T1/T2 in us, durations in ns. Missing values are left
    out, so Aer treats them as unknown (as for IBM).
    """
    norm = normalize(snap)
    date = norm["timestamp"]
    n = 1 + max(int(q) for q in norm["qubits"])
    qubits = []
    for i in range(n):
        q = norm["qubits"].get(str(i), {})
        to_us = lambda v: None if v is None else v * 1e6  # noqa: E731
        to_ns = lambda v: None if v is None else v * 1e9  # noqa: E731
        qubits.append(
            _param("T1", to_us(q.get("t1_s")), "us", date)
            + _param("T2", to_us(q.get("t2_s")), "us", date)
            + _param("readout_error", q.get("readout_error"), "", date)
            + _param("prob_meas0_prep1", q.get("p_meas0_prep1"), "", date)
            + _param("prob_meas1_prep0", q.get("p_meas1_prep0"), "", date)
            + _param("readout_length", to_ns(q.get("readout_duration_s")), "ns", date)
        )
    gates = []
    for i in range(n):
        q = norm["qubits"].get(str(i), {})
        params = (_param("gate_error", q.get("sq_error"), "", date)
                  + _param("gate_length", None if q.get("sq_duration_s") is None
                           else q["sq_duration_s"] * 1e9, "ns", date))
        if params:
            gates.append({"qubits": [i], "gate": IQM_1Q_GATE, "parameters": params,
                          "name": f"{IQM_1Q_GATE}{i}"})
    for key, err in norm["pairs"].items():
        a, b = map(int, key.split("__"))
        dur = norm.get("pair_durations", {}).get(key)
        params = (_param("gate_error", err, "", date)
                  + _param("gate_length", None if dur is None else dur * 1e9, "ns", date))
        for x, y in ((a, b), (b, a)):  # CZ is symmetric; the circuit may use either order
            gates.append({"qubits": [x, y], "gate": IQM_2Q_GATE, "parameters": params,
                          "name": f"{IQM_2Q_GATE}{x}_{y}"})
    return {"backend_name": norm["source_format"], "backend_version": "0",
            "last_update_date": date, "qubits": qubits, "gates": gates, "general": []}


def properties_dict(snap: dict) -> dict:
    """BackendProperties-format dict for a snapshot of either vendor, measure gates removed."""
    props = (snap["properties"] if snap["format"] == "ibm_backend_properties"
             else iqm_properties_dict(snap))
    return {**props, "gates": [g for g in props["gates"] if g["gate"] not in MEASURE_GATES]}


def properties(props: dict):
    """BackendProperties object from a properties dict (lenient about missing values)."""
    return ibm_backend_properties({"format": "ibm_backend_properties", "properties": props})


def noise_model(snap: dict, readout_error: bool = True) -> NoiseModel:
    """Noise model from a saved calibration snapshot (see module docstring)."""
    return NoiseModel.from_backend_properties(properties(properties_dict(snap)),
                                              readout_error=readout_error)


def simulate_noisy(transpiled: QuantumCircuit, model: NoiseModel, shots: int,
                   repetitions: int, base_seed: int) -> NoisyResult:
    """Noisy counts for `repetitions` seeded repetitions (density matrix on active qubits)."""
    sim = AerSimulator(noise_model=model, method="density_matrix")
    result = sim.run([transpiled] * repetitions, shots=shots, seed_simulator=base_seed).result()
    return NoisyResult(
        counts=[dict(result.get_counts(i)) for i in range(repetitions)],
        seeds=[int(r.seed_simulator) for r in result.results],
        base_seed=base_seed,
    )


def simulate_ideal(circuit: QuantumCircuit) -> dict[str, float]:
    """Exact ideal distribution of the logical circuit."""
    return ideal_distribution(circuit)
