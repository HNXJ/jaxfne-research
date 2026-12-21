"""Practical Common-Random-Numbers (CRN) & Best-Iterate Optimization Tracker.

Downstream consolidation from AGSDR Block B/C:
- Evaluates candidate/iterate proposals on shared CRN seeds to cut comparison variance.
- Tracks the best iterate on CRN seeds (preventing divergence from noisy surrogate steps).
- Enforces final winner reevaluation on strictly disjoint independent seeds, reporting
  the empirical ``selection_optimism_gap = reeval_mean - crn_best_score``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np


@dataclass
class CRNBestIterateResult:
    best_params: Any
    best_crn_score: float
    best_step: int
    reevaluated_scores: list[float]
    reevaluated_mean: float
    reevaluated_sem: float
    selection_optimism_gap: float
    n_candidates_evaluated: int
    n_reeval_seeds: int
    history: list[dict[str, Any]] = field(default_factory=list)


class CRNBestIterateTracker:
    """Tracks the best candidate under shared CRN seeds with disjoint winner reevaluation."""

    def __init__(self, crn_seeds: Sequence[int]) -> None:
        if len(crn_seeds) == 0:
            raise ValueError("crn_seeds must be non-empty")
        self.crn_seeds = tuple(int(s) for s in crn_seeds)
        if len(set(self.crn_seeds)) != len(self.crn_seeds):
            raise ValueError("crn_seeds must contain distinct integer seeds")
        self.crn_seed_set = frozenset(self.crn_seeds)
        self.best_score: float = float("inf")
        self.best_params: Any = None
        self.best_step: int = -1
        self.history: list[dict[str, Any]] = []

    def evaluate(
        self,
        params: Any,
        eval_seed_fn: Callable[[Any, int], float],
        *,
        step: int | None = None,
    ) -> float:
        """Evaluate ``params`` across all shared CRN seeds; update best if strictly improved."""
        idx = len(self.history) if step is None else int(step)
        scores = [float(eval_seed_fn(params, s)) for s in self.crn_seeds]
        mean_score = float(np.mean(scores)) if all(math.isfinite(x) for x in scores) else float("inf")
        accepted = math.isfinite(mean_score) and mean_score < self.best_score
        if accepted:
            self.best_score = mean_score
            self.best_params = params.copy() if hasattr(params, "copy") else params
            self.best_step = idx
        self.history.append({
            "step": idx,
            "crn_mean_score": mean_score if math.isfinite(mean_score) else None,
            "crn_scores": [x if math.isfinite(x) else None for x in scores],
            "accepted": accepted,
        })
        return mean_score

    def finalize(
        self,
        eval_seed_fn: Callable[[Any, int], float],
        reeval_seeds: Sequence[int],
    ) -> CRNBestIterateResult:
        """Reevaluate the winning parameters on strictly disjoint independent seeds."""
        if self.best_params is None:
            raise RuntimeError("No finite candidate was evaluated before finalize()")
        ind_seeds = tuple(int(s) for s in reeval_seeds)
        if len(ind_seeds) == 0:
            raise ValueError("reeval_seeds must be non-empty")
        if len(set(ind_seeds)) != len(ind_seeds):
            raise ValueError("reeval_seeds must contain distinct integer seeds")
        overlap = self.crn_seed_set.intersection(ind_seeds)
        if overlap:
            raise ValueError(f"reeval_seeds must be disjoint from crn_seeds; overlap={sorted(overlap)}")
        reeval_scores = [float(eval_seed_fn(self.best_params, s)) for s in ind_seeds]
        finite_scores = [x for x in reeval_scores if math.isfinite(x)]
        arr = np.asarray(finite_scores, dtype=np.float64)
        mu = float(np.mean(arr)) if arr.size else float("inf")
        sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        sem = sd / math.sqrt(max(arr.size, 1)) if arr.size else float("inf")
        gap = (mu - self.best_score) if math.isfinite(mu) else float("inf")
        return CRNBestIterateResult(
            best_params=self.best_params,
            best_crn_score=self.best_score,
            best_step=self.best_step,
            reevaluated_scores=reeval_scores,
            reevaluated_mean=mu,
            reevaluated_sem=sem,
            selection_optimism_gap=gap,
            n_candidates_evaluated=len(self.history),
            n_reeval_seeds=len(ind_seeds),
            history=list(self.history),
        )
