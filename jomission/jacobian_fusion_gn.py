"""Downstream Jacobian-Fusion Gauss-Newton (LM trust-region + Rockafellar AL).

Strictly downstream research module (`jomission/jacobian_fusion_gn.py`).
Not promoted upstream to `jaxfne` without independent qualification.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np


@dataclass
class JFGNFitResult:
    theta: np.ndarray
    loss_history_crn: list[float]
    mean_k_history: list[float]
    accepted_steps: int
    rejected_steps: int
    n_fwd_evals: int
    n_ad_evals: int
    elapsed_s: float


def compute_fusion_gain(
    J_zo_mean: np.ndarray,
    J_zo_var_of_mean: np.ndarray,
    J_ad: np.ndarray,
    *,
    mode: str = "adaptive",
    eps: float = 1e-12,
    row_wise: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute elementwise/row-wise shrinkage fusion gain K in [0, 1] and fused Jacobian J_hat.

    mode:
      - "adaptive": empirical-Bayes K = max(0, ||delta||^2 - var_eta) / (max(0, ||delta||^2 - var_eta) + var_eta)
      - "surrogate_only": K = 0 (Surrogate Gauss-Newton)
      - "df_only": K = 1 (Derivative-Free Gauss-Newton)
    """
    if mode == "surrogate_only":
        K = np.zeros_like(J_zo_mean)
        return K, J_ad.copy()
    if mode == "df_only":
        K = np.ones_like(J_zo_mean)
        return K, J_zo_mean.copy()
    if mode != "adaptive":
        raise ValueError(f"Unknown fusion mode: {mode!r}")

    delta_sq = (J_zo_mean - J_ad) ** 2
    if row_wise:
        # Pool across parameter columns per residual row for lower estimator variance
        v_safe = np.maximum(0.0, J_zo_var_of_mean)
        d2 = np.mean(delta_sq, axis=1, keepdims=True)
        v_eta = np.mean(v_safe, axis=1, keepdims=True)
        s_e_sq = np.maximum(0.0, d2 - v_eta)
        K_row = s_e_sq / (s_e_sq + v_eta + eps)
        K = np.broadcast_to(K_row, J_zo_mean.shape).copy()
    else:
        v_safe = np.maximum(0.0, J_zo_var_of_mean)
        s_e_sq = np.maximum(0.0, delta_sq - v_safe)
        K = s_e_sq / (s_e_sq + v_safe + eps)
    J_hat = J_ad + K * (J_zo_mean - J_ad)
    return K, J_hat


def rockafellar_al_value_and_grad(
    h_vals: np.ndarray,
    J_h: np.ndarray,
    mu: np.ndarray,
    lam: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Smooth Rockafellar-Wets AL value, gradient wrt theta, and diagonal Gauss-Newton Hessian approximation."""
    if lam <= 0.0:
        raise ValueError(f"Rockafellar AL requires lam > 0, got {lam!r}")
    u = np.maximum(0.0, mu + lam * h_vals)
    val = float(np.sum((u * u - mu * mu) / (2.0 * lam)))
    grad = J_h.T @ u
    active = (mu + lam * h_vals > 0.0).astype(np.float64)
    H_al = (J_h.T * (lam * active)) @ J_h
    return val, grad, H_al


def solve_lm_trust_region_step(
    J_hat: np.ndarray,
    r0_mean: np.ndarray,
    *,
    mu_lm: float,
    max_step_norm: float,
    extra_grad: np.ndarray | None = None,
    extra_hess: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Solve damped Gauss-Newton step and return (delta, predicted_decrease)."""
    d = J_hat.shape[1]
    H = J_hat.T @ J_hat
    g = J_hat.T @ r0_mean
    if extra_hess is not None:
        H = H + extra_hess
    if extra_grad is not None:
        g = g + extra_grad
    diag_scale = max(float(np.mean(np.diag(H))), 1e-4)
    A = H + (mu_lm * diag_scale) * np.eye(d)
    delta = -np.linalg.solve(A, g)
    n_d = float(np.linalg.norm(delta))
    if n_d > max_step_norm and n_d > 0.0:
        delta = delta * (max_step_norm / n_d)
    pred_dec = float(-(g @ delta + 0.5 * (delta @ (H @ delta))))
    return delta, pred_dec
