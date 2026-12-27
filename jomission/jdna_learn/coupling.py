"""Universal model coupling (subset & all-parameter modes) + Theorem 1 ISS verifiers.

Supports applying a JDNA-Learn cortical modulator to:
- Subset of layers/parameters (e.g., last readout layer ``W_3``), OR
- All layers/parameters of an existing frozen host model ``M`` (``W_1, W_2, W_3``),
via zero-initialized multiplicative precision gating or bounded additive residual.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class CouplingConfig:
    """Per-layer zero-init coupling gains for subset or all-parameter mode."""

    alpha_l: tuple[float, ...] = (0.0, 0.0, 1.0)
    eps_mult_clip: float = 0.50     # multiplicative envelope [1 - eps, 1 + eps]


def _mlp_forward_with_mods(
    params: Mapping[str, jnp.ndarray],
    x: jnp.ndarray,
    *,
    delta_w3: jnp.ndarray | None = None,
    gain_mult: tuple[float, ...] | None = None,
    alpha_l: tuple[float, ...] = (0.0, 0.0, 1.0),
    eps_mult_clip: float = 0.50,
) -> jnp.ndarray:
    """Forward pass of frozen 3-layer MLP with optional subset/all-layer JDNA modulation."""
    w1, b1 = params["w1"], params["b1"]
    w2, b2 = params["w2"], params["b2"]
    w3, b3 = params["w3"], params["b3"]

    g1 = 1.0
    g2 = 1.0
    g3 = 1.0
    if gain_mult is not None:
        g1 = 1.0 + jnp.clip(alpha_l[0] * gain_mult[0], -eps_mult_clip, eps_mult_clip)
        g2 = 1.0 + jnp.clip(alpha_l[1] * gain_mult[1], -eps_mult_clip, eps_mult_clip)
        g3 = 1.0 + jnp.clip(alpha_l[2] * gain_mult[2], -eps_mult_clip, eps_mult_clip)

    h1 = jnp.tanh((w1 * g1) @ x + b1)
    h2 = jnp.tanh((w2 * g2) @ h1 + b2)
    w3_eff = w3 * g3
    if delta_w3 is not None:
        w3_eff = w3_eff + alpha_l[2] * delta_w3
    return w3_eff @ h2 + b3


def apply_subset_param_mlp(
    params: Mapping[str, jnp.ndarray],
    x: jnp.ndarray,
    delta_w3: jnp.ndarray,
    *,
    alpha: float = 1.0,
) -> jnp.ndarray:
    """Subset mode: modulate only final readout weight block ``W_3``."""
    return _mlp_forward_with_mods(
        params, x, delta_w3=delta_w3, gain_mult=None, alpha_l=(0.0, 0.0, alpha)
    )


def apply_all_param_mlp(
    params: Mapping[str, jnp.ndarray],
    x: jnp.ndarray,
    delta_w3: jnp.ndarray,
    layer_gains: tuple[float, float, float],
    *,
    alpha_l: tuple[float, float, float] = (0.12, 0.12, 1.0),
    eps_mult_clip: float = 0.50,
) -> jnp.ndarray:
    """All-parameter mode: modulate ALL weight matrices (W_1, W_2, W_3) under Theorem 1."""
    return _mlp_forward_with_mods(
        params,
        x,
        delta_w3=delta_w3,
        gain_mult=layer_gains,
        alpha_l=alpha_l,
        eps_mult_clip=eps_mult_clip,
    )


def verify_zero_harm_identity(
    params: Mapping[str, jnp.ndarray],
    x_batch: jnp.ndarray,
    delta_w3: jnp.ndarray,
) -> dict[str, float]:
    """Theorem 1 part (a): exact identity when alpha_l = 0 in subset & all-param modes."""
    y_base = jax.vmap(lambda x: _mlp_forward_with_mods(params, x, alpha_l=(0.0, 0.0, 0.0)))(x_batch)
    y_sub0 = jax.vmap(lambda x: apply_subset_param_mlp(params, x, delta_w3, alpha=0.0))(x_batch)
    y_all0 = jax.vmap(
        lambda x: apply_all_param_mlp(
            params, x, delta_w3, (0.8, -0.7, 0.9), alpha_l=(0.0, 0.0, 0.0)
        )
    )(x_batch)
    diff_sub = float(jnp.max(jnp.abs(y_base - y_sub0)))
    diff_all = float(jnp.max(jnp.abs(y_base - y_all0)))
    return {
        "max_abs_diff_subset": diff_sub,
        "max_abs_diff_all_param": diff_all,
        "exact_identity": float(diff_sub == 0.0 and diff_all == 0.0),
    }


def compute_parallel_small_gain(
    alpha_l: tuple[float, ...],
    l_m_l: tuple[float, ...],
    l_phi_l: tuple[float, ...],
    norm_e_l: tuple[float, ...],
    norm_d_l: tuple[float, ...],
) -> dict[str, float | bool]:
    """Theorem 1 part (b): parallel-feedback small-gain sum condition < 1."""
    terms = [
        abs(a) * lm * lp * ne * nd
        for a, lm, lp, ne, nd in zip(alpha_l, l_m_l, l_phi_l, norm_e_l, norm_d_l)
    ]
    total = float(sum(terms))
    return {"parallel_gain_sum": total, "is_iss_stable": bool(total < 1.0)}


def compute_series_spectral_radius(
    params: Mapping[str, jnp.ndarray],
    alpha_l: tuple[float, float, float],
    eps_mult_clip: float,
    l_phi: float = 0.25,
) -> dict[str, float | bool]:
    """Theorem 1 part (c): spectral radius rho(Gamma) < 1 for series all-layer coupling."""
    # Upper-bound layer Lipschitz constants via spectral norms under multiplicative envelope.
    s1 = float(np.linalg.svd(np.asarray(params["w1"]), compute_uv=False)[0])
    s2 = float(np.linalg.svd(np.asarray(params["w2"]), compute_uv=False)[0])
    s3 = float(np.linalg.svd(np.asarray(params["w3"]), compute_uv=False)[0])
    m1 = 1.0 + min(abs(alpha_l[0]), eps_mult_clip)
    m2 = 1.0 + min(abs(alpha_l[1]), eps_mult_clip)
    m3 = 1.0 + min(abs(alpha_l[2]), eps_mult_clip)
    # 3-layer + shared cortical feedback interconnection matrix Gamma (4x4: h1, h2, y, ctx)
    gamma = np.array(
        [
            [0.0, 0.0, 0.0, abs(alpha_l[0]) * s1 * l_phi],
            [m2 * s2, 0.0, 0.0, abs(alpha_l[1]) * s2 * l_phi],
            [0.0, m3 * s3, 0.0, abs(alpha_l[2]) * l_phi],
            [0.0, 0.0, l_phi, 0.0],
        ],
        dtype=np.float64,
    )
    rho = float(np.max(np.abs(np.linalg.eigvals(gamma))))
    return {
        "spectral_norms_w": [s1, s2, s3],
        "multipliers": [m1, m2, m3],
        "spectral_radius_gamma": rho,
        "is_iss_stable": bool(rho < 1.0),
    }
