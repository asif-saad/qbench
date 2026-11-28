"""Shot-count analysis by resampling stored counts (SPEC.md §10, RQ3), and the
matched-shot fidelity used for cross-vendor comparisons. No extra QPU time.

- `matched_fidelity`: IBM runs 8192 shots, Garnet 2048 (PROGRESS.md, option A).
  Hellinger fidelity from finite shots depends on the shot count, so cross-device
  comparisons use the mean fidelity over seeded subsamples of `n` shots drawn
  without replacement from the stored counts (multivariate hypergeometric).
- RQ3: for each shot level N, resample N shots with replacement from the observed
  distribution (multinomial bootstrap) and take the percentile 95% interval of the
  fidelity. Half-widths are compared with the 1/sqrt(N) scaling.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def _arrays(counts: Mapping[str, int], ideal: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Observed counts and sqrt(ideal probability) over the observed outcomes.

    Outcomes never observed contribute nothing to the Hellinger overlap.
    """
    keys = list(counts)
    c = np.array([counts[k] for k in keys], dtype=np.int64)
    sq = np.sqrt(np.array([ideal.get(k, 0.0) for k in keys], dtype=float))
    return c, sq


def fidelity_rows(draws: np.ndarray, n: int, sqrt_ideal: np.ndarray) -> np.ndarray:
    """Hellinger fidelity (sum sqrt(p q))^2 of each row of drawn counts."""
    return np.minimum(1.0, (np.sqrt(draws / n) @ sqrt_ideal) ** 2)


def matched_fidelity(counts: Mapping[str, int], ideal: Mapping[str, float], n: int,
                     subsamples: int, seed: int) -> float:
    """Mean fidelity over `subsamples` draws of `n` shots without replacement.

    Returns the plain fidelity when the run has `n` shots or fewer.
    """
    c, sq = _arrays(counts, ideal)
    total = int(c.sum())
    if total <= n:
        return float(fidelity_rows(c[None, :], total, sq)[0])
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_hypergeometric(c, n, size=subsamples)
    return float(fidelity_rows(draws, n, sq).mean())


def bootstrap_fidelity(counts: Mapping[str, int], ideal: Mapping[str, float], n: int,
                       resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Fidelities of `resamples` multinomial draws of `n` shots from the observed distribution."""
    c, sq = _arrays(counts, ideal)
    draws = rng.multinomial(n, c / c.sum(), size=resamples)
    return fidelity_rows(draws, n, sq)


def shot_curve(counts: Mapping[str, int], ideal: Mapping[str, float], levels: Sequence[int],
               resamples: int, seed: int) -> pd.DataFrame:
    """Mean fidelity and percentile 95% interval at each shot level up to the run's shots."""
    total = sum(counts.values())
    rng = np.random.default_rng(seed)
    rows = []
    for n in sorted({int(x) for x in levels if x <= total} | {total}):
        f = bootstrap_fidelity(counts, ideal, n, resamples, rng)
        lo, hi = np.quantile(f, [0.025, 0.975])
        rows.append({"shots_level": n, "fidelity_mean": float(f.mean()), "ci_lo": float(lo),
                     "ci_hi": float(hi), "half_width": float((hi - lo) / 2)})
    return pd.DataFrame(rows)


def shots_summary(curves: pd.DataFrame, target: float) -> pd.DataFrame:
    """Per device and circuit: shots needed for a target half-width, and the scaling exponent.

    - `min_shots_level`: smallest tested level whose median half-width over sessions
      is <= target (NaN if none is).
    - `slope`: fitted b in half_width ~ a * N^b on log-log axes (1/sqrt(N) gives -0.5).
    - `shots_needed_sqrt`: N from the 1/sqrt(N) law scaled from the largest level.
    """
    rows = []
    for (dev, cid), g in curves.groupby(["device_id", "circuit_id"]):
        med = g.groupby("shots_level")["half_width"].median()
        ok = med[med <= target]
        pos = med[med > 0]
        slope = (float(np.polyfit(np.log(pos.index), np.log(pos.values), 1)[0])
                 if len(pos) >= 2 else np.nan)
        n_max = med.index.max()
        rows.append({"device_id": dev, "circuit_id": cid, "n_sessions": g["session_id"].nunique(),
                     "half_width_at_max": float(med[n_max]), "max_shots": int(n_max),
                     "min_shots_level": float(ok.index.min()) if len(ok) else np.nan,
                     "shots_needed_sqrt": float(n_max * (med[n_max] / target) ** 2),
                     "slope": slope})
    return pd.DataFrame(rows)
