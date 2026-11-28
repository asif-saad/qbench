"""Benchmark circuit builders and exact ideal output distributions.

Bitstrings follow Qiskit's counts convention: the rightmost character is
classical bit 0, which is measured from logical qubit 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Statevector

FAMILIES = ("ghz", "bv", "grover", "qft_roundtrip")


@dataclass(frozen=True)
class BenchmarkCircuit:
    """A logical benchmark circuit with metadata."""

    circuit_id: str
    family: str
    n_qubits: int
    circuit: QuantumCircuit
    target: str | None = None  # expected bitstring for deterministic circuits
    params: dict = field(default_factory=dict)


def _apply_bitstring(qc: QuantumCircuit, bits: str) -> None:
    """Apply X to each qubit whose bit is 1 (rightmost char = qubit 0)."""
    for i, b in enumerate(reversed(bits)):
        if b == "1":
            qc.x(i)


def ghz(n: int) -> BenchmarkCircuit:
    """GHZ state with a linear CNOT chain, all qubits measured."""
    qc = QuantumCircuit(n, n, name=f"ghz_{n}")
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.measure(range(n), range(n))
    return BenchmarkCircuit(f"ghz_{n}", "ghz", n, qc)


def bernstein_vazirani(secret: str) -> BenchmarkCircuit:
    """Bernstein-Vazirani with a phase-kickback ancilla.

    Uses len(secret) data qubits plus one ancilla (the last qubit); only the
    data qubits are measured.
    """
    m = len(secret)
    n = m + 1
    data = QuantumRegister(m, "q")
    anc = QuantumRegister(1, "anc")
    c = ClassicalRegister(m, "c")
    qc = QuantumCircuit(data, anc, c, name=f"bv_{n}")
    qc.x(anc[0])
    qc.h(anc[0])
    qc.h(data)
    for i, b in enumerate(reversed(secret)):
        if b == "1":
            qc.cx(data[i], anc[0])
    qc.h(data)
    qc.measure(data, c)
    return BenchmarkCircuit(f"bv_{n}", "bv", n, qc, target=secret, params={"secret": secret})


def _mcz(qc: QuantumCircuit, n: int) -> None:
    """Multi-controlled Z on all n qubits (no ancillas)."""
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)


def grover_iterations(n: int) -> int:
    """Optimal Grover iteration count for one marked item among 2**n."""
    return math.floor(math.pi / 4 * math.sqrt(2**n))


def grover(marked: str) -> BenchmarkCircuit:
    """Ancilla-free Grover search for a single marked bitstring."""
    n = len(marked)
    k = grover_iterations(n)
    qc = QuantumCircuit(n, n, name=f"grover_{n}")
    qc.h(range(n))
    zeros = [i for i, b in enumerate(reversed(marked)) if b == "0"]
    for _ in range(k):
        # oracle: phase-flip |marked>
        if zeros:
            qc.x(zeros)
        _mcz(qc, n)
        if zeros:
            qc.x(zeros)
        # diffuser
        qc.h(range(n))
        qc.x(range(n))
        _mcz(qc, n)
        qc.x(range(n))
        qc.h(range(n))
    qc.measure(range(n), range(n))
    return BenchmarkCircuit(
        f"grover_{n}", "grover", n, qc, target=marked, params={"marked": marked, "iterations": k}
    )


def qft_roundtrip(bits: str) -> BenchmarkCircuit:
    """Prepare |bits>, apply QFT, barrier, inverse QFT, measure."""
    n = len(bits)
    qc = QuantumCircuit(n, n, name=f"qft_{n}")
    _apply_bitstring(qc, bits)
    qc.append(QFTGate(n), range(n))
    qc.barrier()
    qc.append(QFTGate(n).inverse(), range(n))
    qc.measure(range(n), range(n))
    return BenchmarkCircuit(
        f"qft_{n}", "qft_roundtrip", n, qc, target=bits, params={"input": bits}
    )


def ideal_distribution(circuit: QuantumCircuit, tol: float = 1e-12) -> dict[str, float]:
    """Exact output distribution over the classical bits via statevector simulation.

    Final measurements are removed; the state is marginalised onto the measured
    qubits in classical-bit order, so keys match Qiskit counts keys.
    """
    clbit_to_qubit: dict[int, int] = {}
    for inst in circuit.data:
        if inst.operation.name == "measure":
            q = circuit.find_bit(inst.qubits[0]).index
            c = circuit.find_bit(inst.clbits[0]).index
            clbit_to_qubit[c] = q
    if sorted(clbit_to_qubit) != list(range(circuit.num_clbits)):
        raise ValueError("every classical bit must be written by exactly one measurement")
    qargs = [clbit_to_qubit[c] for c in range(circuit.num_clbits)]
    sv = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
    probs = sv.probabilities_dict(qargs=qargs)
    return {k: float(v) for k, v in probs.items() if v > tol}


def load_config(path: str | Path = "config/experiment.yaml") -> dict:
    """Load the experiment YAML config."""
    with open(path) as f:
        return yaml.safe_load(f)


def build_suite(config: dict) -> list[BenchmarkCircuit]:
    """Build the core circuit suite (4 families x 3 sizes) from the config."""
    cc = config["circuits"]
    suite = [ghz(n) for n in cc["ghz"]["sizes"]]
    suite += [bernstein_vazirani(s) for s in cc["bv"]["secrets"].values()]
    suite += [grover(m) for m in cc["grover"]["marked"].values()]
    suite += [qft_roundtrip(b) for b in cc["qft_roundtrip"]["inputs"].values()]
    return suite


def from_params(family: str, n_qubits: int, params: dict) -> BenchmarkCircuit:
    """Rebuild a benchmark circuit from the family and params stored in a raw record."""
    if family == "ghz":
        return ghz(n_qubits)
    if family == "bv":
        return bernstein_vazirani(params["secret"])
    if family == "grover":
        return grover(params["marked"])
    if family == "qft_roundtrip":
        return qft_roundtrip(params["input"])
    raise ValueError(f"unknown family {family!r}")
