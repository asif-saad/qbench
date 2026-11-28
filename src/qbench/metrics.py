"""Distribution metrics (SPEC.md §9).

Hellinger fidelity uses Qiskit's definition, F = (sum_x sqrt(p_x q_x))^2
(`qiskit.quantum_info.hellinger_fidelity`), so values are comparable with the
literature that uses it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping


def to_probs(counts: Mapping[str, float]) -> dict[str, float]:
    """Normalise counts (or weights) to probabilities."""
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("counts are empty")
    return {k: v / total for k, v in counts.items()}


def hellinger_fidelity(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    """(sum_x sqrt(p_x q_x))^2 for two distributions (inputs are normalised first)."""
    p, q = to_probs(p), to_probs(q)
    bc = sum(math.sqrt(p[k] * q[k]) for k in p.keys() & q.keys())
    return min(1.0, bc * bc)


def tvd(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    """Total variation distance, 0.5 * sum_x |p_x - q_x|."""
    p, q = to_probs(p), to_probs(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in p.keys() | q.keys())


def success_probability(counts: Mapping[str, float], target: str) -> float:
    """Fraction of shots that returned the target bitstring."""
    return to_probs(counts).get(target, 0.0)


def circuit_metrics(counts: Mapping[str, float], ideal: Mapping[str, float],
                    target: str | None) -> dict[str, float | None]:
    """Hellinger fidelity and TVD to the ideal distribution, and success probability."""
    return {
        "hellinger_fidelity": hellinger_fidelity(counts, ideal),
        "tvd": tvd(counts, ideal),
        "success_prob": None if target is None else success_probability(counts, target),
    }
