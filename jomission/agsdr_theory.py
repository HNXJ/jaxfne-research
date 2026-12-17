"""AGSDR statistical gradient-mixing theory and nested optimizers (AGSDR-P1/P3).

Implements:
  - Closed-form variance-optimal (`alpha_var_opt`) and MSE-optimal (`alpha_mse_opt`)
    mixing weights.
  - Candidate adaptive rules: AGSDR-V, AGSDR-MV, AGSDR-C, AGSDR-B, AGSDR-H,
    AGSDR-W (weight-adaptive), and AGSDR-X (activity-adaptive).
  - Layer-wise adaptive statistics (`LayerwiseAdaptiveStats`) for per-group `alpha_{l,t}`.
  - Nested optimizers: AGSDR-SGD, AGSDR-Adam, AGSDR-AdamW, each reducing
    bit-for-bit to its supervised counterpart when alpha_t == 1.0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def alpha_var_opt(v_s: float, v_r: float, c_sr: float = 0.0, eps: float = 1e-12) -> float:
    """Variance-minimizing mixing weight clipped to [0, 1]."""
    denom = float(v_s) + float(v_r) - 2.0 * float(c_sr)
    if denom <= eps:
        return 1.0 if v_s <= v_r else 0.0
    return float(np.clip((float(v_r) - float(c_sr)) / denom, 0.0, 1.0))


def alpha_mse_opt(
    v_s: float,
    v_r: float,
    bias_sq: float,
    c_sr: float = 0.0,
    eps: float = 1e-12,
) -> float:
    """Bias-variance MSE-minimizing mixing weight clipped to [0, 1]."""
    denom = float(v_s) + float(v_r) + float(bias_sq) - 2.0 * float(c_sr)
    if denom <= eps:
        return 1.0 if v_s <= (v_r + bias_sq) else 0.0
    return float(np.clip((float(v_r) + float(bias_sq) - float(c_sr)) / denom, 0.0, 1.0))


def combined_mse(alpha: float, v_s: float, v_r: float, bias_sq: float, c_sr: float = 0.0) -> float:
    """Exact combined MSE: alpha^2 V_S + (1-alpha)^2 (V_R + ||b||^2) + 2*alpha*(1-alpha)*C_SR."""
    a = float(alpha)
    return (a ** 2) * float(v_s) + ((1.0 - a) ** 2) * (float(v_r) + float(bias_sq)) + 2.0 * a * (1.0 - a) * float(c_sr)


@dataclass
class AdaptiveRuleStats:
    """Running debiased EMA estimates of supervised/unsupervised gradient statistics."""

    ema_decay: float = 0.9
    alpha_ema_decay: float = 0.85
    step: int = 0
    mu_s: np.ndarray | None = None
    mu_r: np.ndarray | None = None
    v_s: float = 0.0
    v_r: float = 0.0
    c_sr: float = 0.0
    _v_s_raw: float = 0.0
    _v_r_raw: float = 0.0
    _c_sr_raw: float = 0.0
    alpha_hist: float | None = None

    def update(self, s_t: np.ndarray, r_t: np.ndarray) -> dict[str, float]:
        s = np.asarray(s_t, dtype=np.float64)
        r = np.asarray(r_t, dtype=np.float64)
        self.step += 1
        if self.mu_s is None:
            self.mu_s = s.copy()
            self.mu_r = r.copy()
            self._v_s_raw = 0.0
            self._v_r_raw = 0.0
            self._c_sr_raw = 0.0
            self.v_s = 0.0
            self.v_r = 0.0
            self.c_sr = 0.0
        else:
            d = self.ema_decay
            ds = s - self.mu_s
            dr = r - self.mu_r
            self.mu_s = d * self.mu_s + (1.0 - d) * s
            self.mu_r = d * self.mu_r + (1.0 - d) * r
            self._v_s_raw = d * self._v_s_raw + (1.0 - d) * float(np.dot(ds, ds))
            self._v_r_raw = d * self._v_r_raw + (1.0 - d) * float(np.dot(dr, dr))
            self._c_sr_raw = d * self._c_sr_raw + (1.0 - d) * float(np.dot(ds, dr))
            debias = max(1.0 - (d ** (self.step - 1)), 1e-12)
            self.v_s = self._v_s_raw / debias
            self.v_r = self._v_r_raw / debias
            self.c_sr = self._c_sr_raw / debias

        bias_vec = self.mu_r - self.mu_s
        bias_sq = float(np.dot(bias_vec, bias_vec))
        cos_align = float(np.dot(self.mu_s, self.mu_r)) / max(
            float(np.linalg.norm(self.mu_s) * np.linalg.norm(self.mu_r)), 1e-12
        )
        out: dict[str, float] = {
            "v_s": self.v_s,
            "v_r": self.v_r,
            "c_sr": self.c_sr,
            "bias_sq": bias_sq,
            "cos_align": cos_align,
            "alpha_ema_decay": self.alpha_ema_decay,
        }
        if self.alpha_hist is not None:
            out["alpha_hist"] = self.alpha_hist
        return out

    def smooth_alpha(self, alpha_raw: float) -> float:
        """Apply history-smoothed EMA to a raw mixing weight (AGSDR-H)."""
        a_raw = float(np.clip(alpha_raw, 0.0, 1.0))
        if self.alpha_hist is None:
            self.alpha_hist = a_raw
        else:
            g = self.alpha_ema_decay
            self.alpha_hist = float(np.clip(g * self.alpha_hist + (1.0 - g) * a_raw, 0.0, 1.0))
        return self.alpha_hist


class LayerwiseAdaptiveStats:
    """Per-parameter-group adaptive gradient statistics producing alpha_{l,t}."""

    def __init__(self, group_names: tuple[str, ...] | list[str], ema_decay: float = 0.9, alpha_ema_decay: float = 0.85) -> None:
        self.groups: dict[str, AdaptiveRuleStats] = {
            name: AdaptiveRuleStats(ema_decay=ema_decay, alpha_ema_decay=alpha_ema_decay)
            for name in group_names
        }

    def update(self, s_groups: dict[str, np.ndarray], r_groups: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
        return {name: tracker.update(s_groups[name], r_groups[name]) for name, tracker in self.groups.items()}

    def compute_alphas(
        self,
        mode: str,
        stats_by_group: dict[str, dict[str, float]],
        static_alpha: float = 0.5,
    ) -> dict[str, float]:
        alphas: dict[str, float] = {}
        for name, st in stats_by_group.items():
            a = compute_candidate_alpha(mode, st, static_alpha=static_alpha)
            if mode == "AGSDR-H":
                a = self.groups[name].smooth_alpha(a)
            alphas[name] = a
        return alphas


class MultiscaleAdaptiveController:
    """Two-timescale AGSDR controller with sparse auxiliary gradient & alpha updates.

    - `k_aux` (K_R >= 1): recompute auxiliary R_t only every K_R steps, reusing
      cached R_hat_{t-1} on intermediate steps (saving the auxiliary backward pass).
    - `update_interval` (K_alpha >= 1): update statistics and alpha_t every K_alpha steps.
    When `k_aux == 1` and `update_interval == K`, this preserves backward compatibility.
    """

    def __init__(
        self,
        mode: str = "AGSDR-H",
        update_interval: int = 1,
        k_aux: int = 1,
        ema_decay: float = 0.9,
        alpha_ema_decay: float = 0.85,
        static_alpha: float = 0.5,
    ) -> None:
        if int(update_interval) < 1:
            raise ValueError(f"update_interval must be >= 1, got {update_interval!r}")
        if int(k_aux) < 1:
            raise ValueError(f"k_aux must be >= 1, got {k_aux!r}")
        self.mode = mode
        self.update_interval = int(update_interval)
        self.k_aux = int(k_aux)
        self.static_alpha = float(static_alpha)
        self.stats = AdaptiveRuleStats(ema_decay=ema_decay, alpha_ema_decay=alpha_ema_decay)
        self.step_count = 0
        self.alpha_updates = 0
        self.aux_evals = 0
        self.cached_alpha = float(np.clip(static_alpha, 0.0, 1.0))
        self.cached_r: np.ndarray | None = None

    def should_recompute_aux(self) -> bool:
        """Return True if the current step should evaluate fresh R(W_t, X_t)."""
        return (self.step_count % self.k_aux) == 0 or self.cached_r is None

    def step_two_timescale(
        self,
        s_t: np.ndarray,
        r_fn: Any,
    ) -> tuple[float, np.ndarray]:
        """Advance one step with K_R-sparse R_t evaluation and K_alpha-sparse alpha_t update."""
        if self.should_recompute_aux():
            r_fresh = np.asarray(r_fn(), dtype=np.float64)
            self.cached_r = r_fresh.copy()
            self.aux_evals += 1
        assert self.cached_r is not None
        r_hat = self.cached_r
        alpha = self.step_alpha(s_t, r_hat)
        return alpha, r_hat

    def step_alpha(self, s_t: np.ndarray, r_t: np.ndarray) -> float:
        """Return alpha_t, recomputing statistics only every `update_interval` steps."""
        idx = self.step_count
        self.step_count += 1
        if idx % self.update_interval == 0:
            st = self.stats.update(s_t, r_t)
            if self.mode == "AGSDR-H":
                a_raw = compute_candidate_alpha("AGSDR-B", st, static_alpha=self.static_alpha)
                self.cached_alpha = self.stats.smooth_alpha(a_raw)
            else:
                self.cached_alpha = compute_candidate_alpha(self.mode, st, static_alpha=self.static_alpha)
            self.alpha_updates += 1
        return self.cached_alpha


def compute_candidate_alpha(mode: str, stats: dict[str, float], static_alpha: float = 0.5) -> float:
    """Evaluate alpha_t for supervised, static GSDR, or candidate AGSDR families."""
    if mode == "supervised":
        return 1.0
    if mode == "unsupervised":
        return 0.0
    if mode == "static_gsdr":
        return float(np.clip(static_alpha, 0.0, 1.0))
    if mode == "AGSDR-V":
        return alpha_var_opt(stats["v_s"], stats["v_r"], c_sr=0.0)
    if mode == "AGSDR-MV":
        return alpha_mse_opt(stats["v_s"], stats["v_r"], stats["bias_sq"], c_sr=0.0)
    if mode == "AGSDR-C":
        a_var = alpha_var_opt(stats["v_s"], stats["v_r"], c_sr=stats["c_sr"])
        # Gate out unsupervised signal when mean directions oppose (cos_align < 0)
        if stats["cos_align"] < 0.0:
            return 1.0
        return a_var
    if mode == "AGSDR-B":
        return alpha_mse_opt(stats["v_s"], stats["v_r"], stats["bias_sq"], c_sr=stats["c_sr"])
    if mode == "AGSDR-H":
        a_raw = alpha_mse_opt(stats["v_s"], stats["v_r"], stats["bias_sq"], c_sr=stats["c_sr"])
        if "alpha_hist" in stats:
            g = float(stats.get("alpha_ema_decay", 0.85))
            return float(np.clip(g * float(stats["alpha_hist"]) + (1.0 - g) * a_raw, 0.0, 1.0))
        return a_raw
    if mode == "AGSDR-W":
        a_b = alpha_mse_opt(stats["v_s"], stats["v_r"], stats["bias_sq"], c_sr=stats["c_sr"])
        ratio = max(0.0, float(stats.get("weight_ratio", 0.0)))
        scale = max(0.0, float(stats.get("weight_scale", 1.0)))
        return float(np.clip(a_b / (1.0 + scale * ratio), 0.0, 1.0))
    if mode == "AGSDR-X":
        a_b = alpha_mse_opt(stats["v_s"], stats["v_r"], stats["bias_sq"], c_sr=stats["c_sr"])
        dev = max(0.0, float(stats.get("activity_dev", 0.0)))
        scale = max(0.0, float(stats.get("activity_scale", 0.5)))
        return float(np.clip(a_b / (1.0 + scale * dev), 0.0, 1.0))
    raise ValueError(f"Unknown AGSDR mode: {mode!r}")


def compute_weight_adaptive_alpha(
    stats: dict[str, float],
    w: np.ndarray,
    w_ref: np.ndarray | None = None,
    weight_scale: float = 1.0,
    eps: float = 1e-12,
) -> float:
    """AGSDR-W: modulate AGSDR-B mixing using parameter norm or relative weight-drift ratio."""
    a_b = compute_candidate_alpha("AGSDR-B", stats)
    w_arr = np.asarray(w, dtype=np.float64)
    if w_ref is not None:
        w_ref_arr = np.asarray(w_ref, dtype=np.float64)
        drift = float(np.linalg.norm(w_arr - w_ref_arr))
        ref_norm = max(float(np.linalg.norm(w_ref_arr)), eps)
        ratio = drift / ref_norm
    else:
        ratio = float(np.sqrt(np.mean(w_arr ** 2))) if w_arr.size > 0 else 0.0
    scale = max(0.0, float(weight_scale))
    return float(np.clip(a_b / (1.0 + scale * ratio), 0.0, 1.0))


def compute_activity_adaptive_alpha(
    stats: dict[str, float],
    act_var: float,
    act_sparsity: float = 0.0,
    target_var: float = 1.0,
    activity_scale: float = 0.5,
    eps: float = 1e-12,
) -> float:
    """AGSDR-X: modulate AGSDR-B mixing using hidden-layer activation variance and sparsity."""
    a_b = compute_candidate_alpha("AGSDR-B", stats)
    var_ratio = max(0.0, float(act_var)) / max(float(target_var), eps)
    sparsity = float(np.clip(act_sparsity, 0.0, 1.0))
    dev = abs(var_ratio - 1.0) + sparsity
    scale = max(0.0, float(activity_scale))
    return float(np.clip(a_b / (1.0 + scale * dev), 0.0, 1.0))


class NestedOptimizer:
    """Nested SGD, Adam, or AdamW taking G_t = alpha_t * S_t + (1 - alpha_t) * R_t."""

    def __init__(
        self,
        kind: str,
        shape: tuple[int, ...],
        lr: float = 1e-2,
        momentum: float = 0.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if kind not in ("sgd", "adam", "adamw"):
            raise ValueError(f"Unsupported optimizer kind: {kind!r}")
        self.kind = kind
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.t = 0
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)

    def step(self, w: np.ndarray, s_t: np.ndarray, r_t: np.ndarray, alpha_t: float) -> np.ndarray:
        """Apply one nested step assuming descent on gradient-like directions S_t, R_t."""
        a = float(alpha_t)
        g_t = a * np.asarray(s_t, dtype=np.float64) + (1.0 - a) * np.asarray(r_t, dtype=np.float64)
        self.t += 1
        w_arr = np.asarray(w, dtype=np.float64)
        if self.kind == "sgd":
            if self.weight_decay != 0.0:
                g_t = g_t + self.weight_decay * w_arr
            if self.momentum != 0.0:
                self.m = self.momentum * self.m + g_t
                upd = self.m
            else:
                upd = g_t
            return w_arr - self.lr * upd

        if self.kind == "adam" and self.weight_decay != 0.0:
            g_t = g_t + self.weight_decay * w_arr
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g_t
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (g_t ** 2)
        m_hat = self.m / (1.0 - self.beta1 ** self.t)
        v_hat = self.v / (1.0 - self.beta2 ** self.t)
        if self.kind == "adamw" and self.weight_decay != 0.0:
            w_arr = w_arr * (1.0 - self.lr * self.weight_decay)
        return w_arr - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
