"""Fixed transpilation settings and transpiled-circuit statistics (SPEC.md §7).

Every device, IBM and IQM alike, uses the same preset pass manager
(optimization level and seed from config/experiment.yaml).
"""

from __future__ import annotations

from collections.abc import Sequence

from qiskit import QuantumCircuit
from qiskit.providers import BackendV2
from qiskit.transpiler import generate_preset_pass_manager

NON_GATE_OPS = frozenset({"measure", "barrier", "delay", "reset"})


def transpile_circuit(
    circuit: QuantumCircuit,
    backend: BackendV2,
    seed: int,
    optimization_level: int = 1,
    initial_layout: Sequence[int] | None = None,
) -> QuantumCircuit:
    """Transpile one circuit with the study's fixed preset pass manager."""
    pm = generate_preset_pass_manager(
        optimization_level=optimization_level,
        backend=backend,
        seed_transpiler=seed,
        initial_layout=list(initial_layout) if initial_layout is not None else None,
    )
    return pm.run(circuit)


def physical_layout(transpiled: QuantumCircuit) -> list[int]:
    """Physical qubit of each logical qubit (index = logical qubit) after routing."""
    return list(transpiled.layout.final_index_layout())


def measured_physical_qubits(transpiled: QuantumCircuit) -> list[int]:
    """Physical qubit measured into each classical bit (index = classical bit)."""
    by_clbit: dict[int, int] = {}
    for inst in transpiled.data:
        if inst.operation.name == "measure":
            by_clbit[transpiled.find_bit(inst.clbits[0]).index] = transpiled.find_bit(
                inst.qubits[0]
            ).index
    return [by_clbit[c] for c in sorted(by_clbit)]


def circuit_stats(transpiled: QuantumCircuit) -> dict:
    """Depth, two-qubit gate count, total gate count and active qubits.

    Gate counts exclude measurements, barriers, delays and resets.
    """
    gates = [i for i in transpiled.data if i.operation.name not in NON_GATE_OPS]
    active = {transpiled.find_bit(q).index for i in transpiled.data for q in i.qubits
              if i.operation.name != "barrier"}
    return {
        "transpiled_depth": transpiled.depth(),
        "two_qubit_gate_count": sum(1 for i in gates if len(i.qubits) == 2),
        "gate_count": len(gates),
        "n_qubits_used": len(active),
    }
