"""AGSDR statistical gradient-mixing theory and nested optimizers (AGSDR-P1/P3).

Implements:
  - Closed-form variance-optimal (`alpha_var_opt`) and MSE-optimal (`alpha_mse_opt`)
    mixing weights.
  - Candidate adaptive rules: AGSDR-V, AGSDR-MV, AGSDR-C, AGSDR-B.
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
    """Running EMA estimates of supervised/unsupervised gradient statistics."""

    ema_decay: float = 0.9
    step: int = 0
    mu_s: np.ndarray | None = None
    mu_r: np.ndarray | None = None
    v_s: float = 0.0
    v_r: float = 0.0
    c_sr: float = 0.0

    def update(self, s_t: np.ndarray, r_t: np.ndarray) -> dict[str, float]:
        s = np.asarray(s_t, dtype=np.float64)
        r = np.asarray(r_t, dtype=np.float64)
        self.step += 1
        if self.mu_s is None:
            self.mu_s = s.copy()
            self.mu_r = r.copy()
            self.v_s = float(np.dot(s, s)) * 0.1
            self.v_r = float(np.dot(r, r)) * 0.1
            self.c_sr = 0.0
        else:
            d = self.ema_decay
            ds = s - self.mu_s
            dr = r - self.mu_r
            self.mu_s = d * self.mu_s + (1.0 - d) * s
            self.mu_r = d * self.mu_r + (1.0 - d) * r
            self.v_s = d * self.v_s + (1.0 - d) * float(np.dot(ds, ds))
            self.v_r = d * self.v_r + (1.0 - d) * float(np.dot(dr, dr))
            self.c_sr = d * self.c_sr + (1.0 - d) * float(np.dot(ds, dr))

        bias_vec = self.mu_r - self.mu_s
        bias_sq = float(np.dot(bias_vec, bias_vec))
        cos_align = float(np.dot(self.mu_s, self.mu_r)) / max(
            float(np.linalg.norm(self.mu_s) * np.linalg.norm(self.mu_r)), 1e-12
        )
        return {
            "v_s": self.v_s,
            "v_r": self.v_r,
            "c_sr": self.c_sr,
            "bias_sq": bias_sq,
            "cos_align": cos_align,
        }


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
    raise ValueError(f"Unknown AGSDR mode: {mode!r}")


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
