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


class AdaptiveComputeGSDRController:
    """T16/T18-guided adaptive auxiliary-gradient recomputation controller K_R(t).

    Uses ONLY inexpensive observables (zero auxiliary backward pass needed to decide):
      - accumulated parameter drift `d_W(t) = sum_{s=tau}^{t-1} ||W_{s+1} - W_s||_2`
      - normalized supervised-gradient shift `delta_S(t) = ||S_t - S_tau||_2 / max(||S_tau||_2, eps)`
      - alpha-weighted budget trigger `(1 - alpha_t) * drift_scale * (d_W + delta_S) > eps_budget`
        plus abrupt transition override when `delta_S > transition_thresh` or `age >= k_max`.
    """

    def __init__(
        self,
        eps_budget: float = 0.25,
        drift_scale: float = 1.0,
        transition_thresh: float = 1.25,
        k_min: int = 1,
        k_max: int = 12,
        ema_decay: float = 0.88,
        alpha_ema_decay: float = 0.82,
    ) -> None:
        if k_min < 1 or k_max < k_min:
            raise ValueError(f"Invalid bounds k_min={k_min}, k_max={k_max}")
        self.eps_budget = float(eps_budget)
        self.drift_scale = float(drift_scale)
        self.transition_thresh = float(transition_thresh)
        self.k_min = int(k_min)
        self.k_max = int(k_max)
        self.stats = AdaptiveRuleStats(ema_decay=ema_decay, alpha_ema_decay=alpha_ema_decay)
        self.layer_stats: LayerwiseAdaptiveStats | None = None
        self.step_count = 0
        self.aux_evals = 0
        self.alpha_updates = 0
        self.steps_since_aux = 0
        self.accum_w_drift = 0.0
        self.s_anchor_vec: np.ndarray | None = None
        self.w_prev_vec: np.ndarray | None = None
        self.cached_r: Any = None
        self.cached_alpha: Any = 0.5
        self.intervals_history: list[int] = []

    def observe_weight_step(self, w_curr_vec: np.ndarray) -> None:
        """Update cumulative parameter displacement since last auxiliary recomputation."""
        w_arr = np.asarray(w_curr_vec, dtype=np.float64)
        if self.w_prev_vec is not None:
            self.accum_w_drift += float(np.linalg.norm(w_arr - self.w_prev_vec))
        self.w_prev_vec = w_arr.copy()

    def should_recompute(self, s_vec: np.ndarray, alpha_mean: float) -> bool:
        """Decide without evaluating R_t whether to recompute R_t on the current step."""
        if self.cached_r is None or self.steps_since_aux >= self.k_max:
            return True
        if self.steps_since_aux < self.k_min:
            return False
        s_arr = np.asarray(s_vec, dtype=np.float64)
        if self.s_anchor_vec is None:
            return True
        delta_s = float(np.linalg.norm(s_arr - self.s_anchor_vec)) / max(
            float(np.linalg.norm(self.s_anchor_vec)), 1e-8
        )
        # Abrupt regime transition in supervised signal S_t -> immediate recompute if R active
        if (1.0 - alpha_mean) > 0.05 and delta_s > self.transition_thresh:
            return True
        weighted_err = (1.0 - float(np.clip(alpha_mean, 0.0, 1.0))) * self.drift_scale * (
            self.accum_w_drift + 0.35 * delta_s
        )
        return weighted_err > self.eps_budget

    def step_layerwise(
        self,
        s_groups: dict[str, np.ndarray],
        r_fn: Any,
        w_curr_vec: np.ndarray,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Run one layer-wise AGSDR-B step with T18 adaptive auxiliary recomputation K_R(t)."""
        s_flat = {k: np.asarray(v, dtype=np.float64).ravel() for k, v in s_groups.items()}
        if self.layer_stats is None:
            self.layer_stats = LayerwiseAdaptiveStats(
                list(s_flat.keys()),
                ema_decay=self.stats.ema_decay,
                alpha_ema_decay=self.stats.alpha_ema_decay,
            )
        self.observe_weight_step(w_curr_vec)
        s_vec = np.concatenate([s_flat[k] for k in s_flat])
        alpha_mean = (
            float(np.mean(list(self.cached_alpha.values())))
            if isinstance(self.cached_alpha, dict)
            else float(self.cached_alpha)
        )
        recomp = self.should_recompute(s_vec, alpha_mean)
        if recomp:
            if self.cached_r is not None and self.steps_since_aux > 0:
                self.intervals_history.append(self.steps_since_aux)
            self.cached_r = r_fn()
            self.aux_evals += 1
            self.steps_since_aux = 0
            self.accum_w_drift = 0.0
            self.s_anchor_vec = s_vec.copy()
            r_flat = {k: np.asarray(v, dtype=np.float64).ravel() for k, v in self.cached_r.items()}
            lst = self.layer_stats.update(s_flat, r_flat)
            self.cached_alpha = self.layer_stats.compute_alphas("AGSDR-B", lst)
            self.alpha_updates += 1
        self.steps_since_aux += 1
        self.step_count += 1
        assert isinstance(self.cached_alpha, dict) and isinstance(self.cached_r, dict)
        return self.cached_alpha, self.cached_r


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


def oscillatory_alpha(alpha_0: float, amplitude: float, phase: float) -> float:
    """T23 admissible oscillatory mixing coefficient alpha(t) = alpha_0 + A * cos(phase)."""
    if alpha_0 - abs(amplitude) < -1e-12 or alpha_0 + abs(amplitude) > 1.0 + 1e-12:
        raise ValueError(
            f"Inadmissible oscillatory parameters: alpha_0={alpha_0}, amplitude={amplitude}"
        )
    return float(np.clip(alpha_0 + amplitude * np.cos(phase), 0.0, 1.0))


class AdaptiveOscillatoryController:
    """Adaptive phase-and-amplitude AGSDR controller estimating quadrature correlation.

    Tracks the cycle-averaged phase alignment between the scalar difference signal
    `d(t) = <S_t - R_t, e_ref>` (using the smoothed gradient direction as `e_ref`)
    and complex phasor `e^{i theta_t}` to adapt both phase offset `phi` and amplitude
    `A <= min(alpha_0, 1 - alpha_0)` without oracle knowledge of target phase `psi`.
    """

    def __init__(
        self,
        alpha_0: float = 0.5,
        max_amp: float = 0.35,
        ema_decay: float = 0.85,
    ) -> None:
        if alpha_0 - abs(max_amp) < 0.0 or alpha_0 + abs(max_amp) > 1.0:
            raise ValueError("Inadmissible alpha_0 / max_amp bounds for [0, 1]")
        self.alpha_0 = float(alpha_0)
        self.max_amp = float(max_amp)
        self.ema_decay = float(ema_decay)
        self.cos_proj = 0.0
        self.sin_proj = 0.0
        self.mag_proj = 1e-8
        self.ref_vec: np.ndarray | None = None
        self.phi = 0.0
        self.amp = 0.0
        self.steps = 0

    def step(self, s_t: np.ndarray, r_t: np.ndarray, theta_t: float) -> float:
        """Observe current signals + neural phase theta_t, update (phi, A), return alpha_t."""
        s_arr = np.asarray(s_t, dtype=np.float64).ravel()
        r_arr = np.asarray(r_t, dtype=np.float64).ravel()
        diff = s_arr - r_arr
        if self.ref_vec is None:
            norm_s = float(np.linalg.norm(s_arr))
            self.ref_vec = s_arr / max(norm_s, 1e-8)
        else:
            # Slow anchor update along supervised trend
            self.ref_vec = 0.95 * self.ref_vec + 0.05 * s_arr / max(float(np.linalg.norm(s_arr)), 1e-8)
            self.ref_vec /= max(float(np.linalg.norm(self.ref_vec)), 1e-8)
        scalar_d = float(np.dot(diff, self.ref_vec))
        # Complex correlation with exp(i theta_t): aligns alpha_t = alpha_0 + A cos(theta_t - phi)
        # Note cos(theta - phi) = cos(theta) cos(phi) + sin(theta) sin(phi) -> +d when in phase with psi
        d = self.ema_decay
        self.cos_proj = d * self.cos_proj + (1.0 - d) * scalar_d * float(np.cos(theta_t))
        self.sin_proj = d * self.sin_proj + (1.0 - d) * scalar_d * float(np.sin(theta_t))
        self.mag_proj = d * self.mag_proj + (1.0 - d) * abs(scalar_d)
        phasor_norm = float(np.hypot(self.cos_proj, self.sin_proj))
        coherence = float(np.clip(phasor_norm / max(self.mag_proj, 1e-8), 0.0, 1.0))
        if phasor_norm > 1e-9:
            self.phi = float(np.arctan2(-self.sin_proj, self.cos_proj))
        # Modulate amplitude smoothly by oscillation coherence (suppressed when d1 ~ 0)
        self.amp = float(self.max_amp * np.clip((coherence - 0.15) / 0.55, 0.0, 1.0))
        self.steps += 1
        return oscillatory_alpha(self.alpha_0, self.amp, float(theta_t) + self.phi)
