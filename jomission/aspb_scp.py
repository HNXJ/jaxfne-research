"""Pure-JAX Optax-compliant Active-Set Physiological Barrier + Sparse Curvature Preconditioning (ASPB-SCP).

Distinct successor lineage to linear convex gradient mixing (AGSDR-P5e, CLOSED).
Replaces biased linear gradient mixing ``G_t = alpha_t S_t + (1 - alpha_t) R_t`` with:

1. **Zero-Interior-Bias Active-Set Physiological Barrier (ASPB):**
   For smooth physiological inequality constraints ``h_k(theta) <= 0`` (``k = 1..m``),
   defines the exact squared-hinge barrier potential

       Phi(theta) = 0.5 * sum_k lambda_k * max(0, h_k(theta))^2

   with optional augmented-Lagrangian dual multipliers ``mu_k >= 0`` updated as
   ``mu_k <- max(0, mu_k + rho * h_k(theta))``. Inside the feasible interior
   (``h_k(theta) <= 0`` for all ``k`` and ``mu_k == 0``), the barrier gradient is
   bit-exact ``0.0``, preserving stationary points ``grad L_sup(theta*) = 0`` with
   exact zero bias (``B_R^2 = 0``).

2. **Sparse Curvature Preconditioning (SCP):**
   On a sparse schedule ``t % k_curv == 0`` (``k_curv >= 10``, wall-clock cost
   multiplier ``c_cost <= 1.10``), updates an EMA diagonal Gauss-Newton / Fisher
   curvature estimate ``d_phys`` from the label-free physiological probe and forms
   a symmetric positive-definite preconditioner

       P_t = (1 - scp_strength) * I + scp_strength * clip(d_norm, c_min, c_max),

   applying ``P_t^{-1} S_t`` before the inner Optax optimizer. Because ``P_t > 0``
   is strictly positive definite, ``P_t^{-1} S_t = 0 <=> S_t = 0`` (exact
   stationary fixed-point preservation).

Exact invariants:
- Pure-JAX ``jax.jit`` and ``jax.lax.scan`` compatible (``float32`` and ``float64``).
- When ``mode == "aspb_only"`` (or ``scp_strength == 0.0``) and ``h_vals <= 0``
  with ``mu == 0``, output updates are bit-exact identical to ``inner_optimizer``.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

VALID_ASPB_SCP_MODES = frozenset({
    "aspb_scp",
    "aspb_only",
    "scp_only",
    "aug_lag",
    "projected_only",
})


class ASPBScpState(NamedTuple):
    """Pure-JAX pytree state for ASPB-SCP Optax transformation."""

    step: jax.Array
    inner_state: Any
    curv_ema: Any
    has_curv: jax.Array
    curv_updates: jax.Array
    dual_mu: jax.Array
    last_barrier_norm: jax.Array
    last_max_violation: jax.Array


def _tree_l2_norm(tree: Any) -> jax.Array:
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.asarray(0.0, dtype=jnp.float32)
    dtype = leaves[0].dtype
    sq = sum((jnp.sum(x * x) for x in leaves), jnp.asarray(0.0, dtype=dtype))
    return jnp.sqrt(jnp.maximum(sq, jnp.asarray(0.0, dtype=dtype)))


def _tree_mean_abs_scale(tree: Any, eps: float = 1e-12) -> jax.Array:
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.asarray(1.0, dtype=jnp.float32)
    dtype = leaves[0].dtype
    total_sum = sum((jnp.sum(jnp.abs(x)) for x in leaves), jnp.asarray(0.0, dtype=dtype))
    total_cnt = sum((x.size for x in leaves), 0)
    mean_val = total_sum / jnp.asarray(max(total_cnt, 1), dtype=dtype)
    return jnp.maximum(mean_val, jnp.asarray(eps, dtype=dtype))


def squared_hinge_barrier_potential(
    h_vals: jax.Array,
    *,
    barrier_weight: float = 1.0,
    dual_mu: jax.Array | None = None,
) -> jax.Array:
    """Compute exact active-set squared-hinge (+ optional augmented-Lagrangian) potential.

    For ``h_k <= 0`` and ``dual_mu == 0``, both value and gradient are identically ``0.0``.
    """
    pos = jnp.maximum(jnp.asarray(0.0, dtype=h_vals.dtype), h_vals)
    pen = jnp.asarray(0.5 * barrier_weight, dtype=h_vals.dtype) * jnp.sum(pos * pos)
    if dual_mu is None:
        return pen
    # Rockafellar-Wets exact augmented Lagrangian term for inequalities h_k <= 0:
    # sum_k [ max(0, mu_k + lam * h_k)^2 - mu_k^2 ] / (2 * lam)
    # Here we use the simple active-set linear+quadratic form mu_k * max(0, h_k) + 0.5 * lam * max(0, h_k)^2
    # so that strictly feasible interior points with mu_k == 0 have bit-exact zero gradient.
    return pen + jnp.sum(dual_mu * pos)


def aspb_scp_optax_transform(
    inner_optimizer: optax.GradientTransformation | None = None,
    *,
    mode: str = "aspb_scp",
    barrier_weight: float = 1.0,
    aug_lag_rho: float = 0.0,
    n_constraints: int = 1,
    scp_strength: float = 0.5,
    k_curv: int = 10,
    curv_ema_decay: float = 0.85,
    curv_damping: float = 1e-2,
    curv_clip: tuple[float, float] = (0.2, 5.0),
) -> optax.GradientTransformationExtraArgs:
    """Build a pure-JAX Optax ``GradientTransformationExtraArgs`` for ASPB-SCP.

    Parameters
    ----------
    inner_optimizer:
        Base Optax optimizer (defaults to ``optax.adamw(learning_rate=1e-2, weight_decay=1e-4)``).
    mode:
        One of ``"aspb_scp"``, ``"aspb_only"``, ``"scp_only"``, ``"aug_lag"``, ``"projected_only"``.
    barrier_weight:
        Quadratic active-set barrier stiffness ``lambda >= 0`` applied outside ``h_k <= 0``.
    aug_lag_rho:
        Dual ascent step size ``rho >= 0`` for augmented-Lagrangian multipliers ``mu_k``.
        When ``mode == "aug_lag"`` and ``aug_lag_rho == 0.0``, defaults to ``0.5 * barrier_weight``.
    n_constraints:
        Number of scalar inequality constraints ``m`` tracked in ``dual_mu``.
    scp_strength:
        Interpolation weight ``gamma in [0, 1]`` between identity ``I`` and normalized
        biophysical curvature diagonal ``P_t = (1 - gamma) * I + gamma * clip(d_norm, c_min, c_max)``.
    k_curv:
        Sparse curvature refresh interval ``K_R >= 1`` (recommended ``>= 10`` for ``c_cost <= 1.10``).
    curv_ema_decay:
        Exponential moving average decay for ``curv_ema`` on refresh steps.
    curv_damping:
        Positive Tikhonov damping ``delta > 0`` guaranteeing strict positive definiteness.
    curv_clip:
        ``(c_min, c_max)`` positive bounds on normalized preconditioner diagonal entries.
    """
    if mode not in VALID_ASPB_SCP_MODES:
        raise ValueError(f"Unknown ASPB-SCP mode {mode!r}; expected one of {sorted(VALID_ASPB_SCP_MODES)}")
    if int(k_curv) < 1:
        raise ValueError(f"k_curv must be >= 1, got {k_curv}")
    if not (0.0 <= float(scp_strength) <= 1.0):
        raise ValueError(f"scp_strength must be in [0, 1], got {scp_strength}")
    if float(curv_damping) <= 0.0:
        raise ValueError(f"curv_damping must be > 0, got {curv_damping}")
    if not (0.0 < float(curv_clip[0]) <= float(curv_clip[1])):
        raise ValueError(f"curv_clip must satisfy 0 < c_min <= c_max, got {curv_clip}")
    if int(n_constraints) < 1:
        raise ValueError(f"n_constraints must be >= 1, got {n_constraints}")

    base_opt = inner_optimizer if inner_optimizer is not None else optax.adamw(learning_rate=1e-2, weight_decay=1e-4)
    use_barrier = mode in ("aspb_scp", "aspb_only", "aug_lag")
    use_scp = mode in ("aspb_scp", "scp_only") and float(scp_strength) > 0.0
    eff_rho = float(aug_lag_rho) if (mode != "aug_lag" or float(aug_lag_rho) > 0.0) else 0.5 * float(barrier_weight)
    k_curv_i = int(k_curv)
    c_min_f, c_max_f = float(curv_clip[0]), float(curv_clip[1])

    def init_fn(params: Any) -> ASPBScpState:
        leaves = jax.tree_util.tree_leaves(params)
        dtype = leaves[0].dtype if leaves else jnp.float32
        ones_like_params = jax.tree_util.tree_map(lambda x: jnp.ones_like(x), params)
        return ASPBScpState(
            step=jnp.asarray(0, dtype=jnp.int32),
            inner_state=base_opt.init(params),
            curv_ema=ones_like_params,
            has_curv=jnp.asarray(False),
            curv_updates=jnp.asarray(0, dtype=jnp.int32),
            dual_mu=jnp.zeros((int(n_constraints),), dtype=dtype),
            last_barrier_norm=jnp.asarray(0.0, dtype=dtype),
            last_max_violation=jnp.asarray(0.0, dtype=dtype),
        )

    def update_fn(
        updates: Any,
        state: ASPBScpState,
        params: Any = None,
        *,
        h_vals: jax.Array | None = None,
        barrier_grad: Any = None,
        curv_diag: Any = None,
    ) -> tuple[Any, ASPBScpState]:
        leaves = jax.tree_util.tree_leaves(updates)
        dtype = leaves[0].dtype if leaves else jnp.float32
        zero_s = jnp.asarray(0.0, dtype=dtype)

        # 1. Sparse Curvature Preconditioning (SCP)
        new_curv_ema = state.curv_ema
        new_has_curv = state.has_curv
        new_curv_updates = state.curv_updates
        precond_updates = updates

        if use_scp:
            if curv_diag is not None:
                do_refresh = (state.step % k_curv_i) == 0
                curv_pos = jax.tree_util.tree_map(
                    lambda c: jnp.maximum(jnp.asarray(c, dtype=dtype), zero_s) + jnp.asarray(curv_damping, dtype=dtype),
                    curv_diag,
                )
                updated_ema = jax.tree_util.tree_map(
                    lambda old, new: jnp.where(
                        state.has_curv,
                        jnp.asarray(curv_ema_decay, dtype=dtype) * old
                        + jnp.asarray(1.0 - curv_ema_decay, dtype=dtype) * new,
                        new,
                    ),
                    state.curv_ema,
                    curv_pos,
                )
                new_curv_ema = jax.tree_util.tree_map(
                    lambda old, upd: jnp.where(do_refresh, upd, old),
                    state.curv_ema,
                    updated_ema,
                )
                new_has_curv = state.has_curv | do_refresh
                new_curv_updates = state.curv_updates + jnp.where(do_refresh, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32))

            # Normalize diagonal so geometric/mean scale is O(1), preserving inner LR scale
            mean_scale = _tree_mean_abs_scale(new_curv_ema)
            gamma = jnp.asarray(scp_strength, dtype=dtype)
            one_m_gamma = jnp.asarray(1.0 - scp_strength, dtype=dtype)
            c_min_j = jnp.asarray(c_min_f, dtype=dtype)
            c_max_j = jnp.asarray(c_max_f, dtype=dtype)

            def _apply_precond(g: jax.Array, c: jax.Array) -> jax.Array:
                p_diag = one_m_gamma + gamma * jnp.clip(c / mean_scale, c_min_j, c_max_j)
                return jnp.where(new_has_curv, g / p_diag, g)

            precond_updates = jax.tree_util.tree_map(_apply_precond, updates, new_curv_ema)

        # 2. Active-Set Physiological Barrier (ASPB) + optional Augmented-Lagrangian dual update
        new_dual_mu = state.dual_mu
        max_viol = zero_s
        b_norm = zero_s
        combined_grad = precond_updates

        if use_barrier and h_vals is not None and barrier_grad is not None:
            h_arr = jnp.asarray(h_vals, dtype=dtype)
            max_viol = jnp.max(jnp.maximum(zero_s, h_arr))
            any_viol = max_viol > zero_s
            # Bit-exact zero barrier contribution when strictly inside feasible interior (max_viol == 0 and mu == 0)
            has_dual = jnp.any(state.dual_mu > zero_s)
            active_mask = any_viol | has_dual
            zero_tree = jax.tree_util.tree_map(jnp.zeros_like, updates)
            eff_b_grad = jax.tree_util.tree_map(
                lambda b, z: jnp.where(active_mask, jnp.asarray(b, dtype=dtype), z),
                barrier_grad,
                zero_tree,
            )
            b_norm = _tree_l2_norm(eff_b_grad)
            combined_grad = jax.tree_util.tree_map(lambda g, b: g + b, precond_updates, eff_b_grad)
            if eff_rho > 0.0:
                new_dual_mu = jnp.maximum(zero_s, state.dual_mu + jnp.asarray(eff_rho, dtype=dtype) * h_arr)

        # 3. Inner Optax optimizer step
        out_updates, new_inner_state = base_opt.update(combined_grad, state.inner_state, params)
        new_state = ASPBScpState(
            step=state.step + jnp.asarray(1, dtype=jnp.int32),
            inner_state=new_inner_state,
            curv_ema=new_curv_ema,
            has_curv=new_has_curv,
            curv_updates=new_curv_updates,
            dual_mu=new_dual_mu,
            last_barrier_norm=b_norm,
            last_max_violation=max_viol,
        )
        return out_updates, new_state

    return optax.GradientTransformationExtraArgs(init=init_fn, update=update_fn)
