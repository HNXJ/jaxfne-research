"""Pure-JAX Optax-compliant Adaptive GSDR (AGSDR) gradient transformations.

Implements ``agsdr_optax_transform(inner_optimizer, ...)`` returning an
``optax.GradientTransformationExtraArgs`` that wraps any Optax optimizer
(``optax.sgd``, ``optax.adam``, ``optax.adamw``, ``optax.chain(...)``) via:

    G_t = alpha_t * S_t + (1 - alpha_t) * R_t
    updates, inner_state = inner_optimizer.update(G_t, inner_state, params)

Exact invariants:
- When ``alpha_t == 1.0`` (``mode="supervised"`` or ``aux_updates is None``),
  ``G_t`` is bit-for-bit identical to ``S_t`` and ``inner_optimizer`` receives
  ``updates`` unmodified.
- Full ``jax.jit`` and ``jax.lax.scan`` compatibility with pytree state
  ``AGSDRStatsState``.
- Supports ``supervised``, ``unsupervised``, ``static_gsdr``, ``AGSDR-V``,
  ``AGSDR-MV``, ``AGSDR-C``, ``AGSDR-B``, ``AGSDR-H``, ``AGSDR-W``, and
  ``AGSDR-X`` plus sparse ``k_aux`` / ``k_alpha`` and T18 ``adaptive_kr``.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

VALID_AGSDR_MODES = frozenset({
    "supervised",
    "unsupervised",
    "static_gsdr",
    "AGSDR-V",
    "AGSDR-MV",
    "AGSDR-C",
    "AGSDR-B",
    "AGSDR-H",
    "AGSDR-W",
    "AGSDR-X",
})


class AGSDRStatsState(NamedTuple):
    """Pure-JAX pytree state for Optax-compliant nested AGSDR."""

    step: jax.Array
    inner_state: Any
    mu_s: Any
    mu_r: Any
    v_s_raw: jax.Array
    v_r_raw: jax.Array
    c_sr_raw: jax.Array
    v_s: jax.Array
    v_r: jax.Array
    c_sr: jax.Array
    alpha_hist: jax.Array
    has_alpha_hist: jax.Array
    cached_r: Any
    has_cached_r: jax.Array
    cached_alpha: jax.Array
    steps_since_aux: jax.Array
    aux_evals: jax.Array
    accum_w_drift: jax.Array
    w_prev: Any
    s_anchor: Any
    has_anchor: jax.Array


def _tree_dot(a: Any, b: Any) -> jax.Array:
    leaves = jax.tree_util.tree_leaves(jax.tree_util.tree_map(lambda x, y: jnp.sum(x * y), a, b))
    return sum(leaves, jnp.asarray(0.0, dtype=jnp.float32))


def _tree_l2_norm(a: Any) -> jax.Array:
    return jnp.sqrt(jnp.maximum(_tree_dot(a, a), 0.0))


def _alpha_var_opt_jax(v_s: jax.Array, v_r: jax.Array, c_sr: jax.Array, eps: float = 1e-12) -> jax.Array:
    denom = v_s + v_r - 2.0 * c_sr
    fallback = jnp.where(v_s <= v_r, 1.0, 0.0)
    raw = jnp.clip((v_r - c_sr) / jnp.maximum(denom, eps), 0.0, 1.0)
    return jnp.where(denom <= eps, fallback, raw)


def _alpha_mse_opt_jax(
    v_s: jax.Array,
    v_r: jax.Array,
    bias_sq: jax.Array,
    c_sr: jax.Array,
    eps: float = 1e-12,
) -> jax.Array:
    denom = v_s + v_r + bias_sq - 2.0 * c_sr
    fallback = jnp.where(v_s <= (v_r + bias_sq), 1.0, 0.0)
    raw = jnp.clip((v_r + bias_sq - c_sr) / jnp.maximum(denom, eps), 0.0, 1.0)
    return jnp.where(denom <= eps, fallback, raw)


def agsdr_optax_transform(
    inner_optimizer: optax.GradientTransformation | None = None,
    *,
    mode: str = "AGSDR-H",
    static_alpha: float = 0.5,
    ema_decay: float = 0.9,
    alpha_ema_decay: float = 0.85,
    k_aux: int = 1,
    k_alpha: int = 1,
    adaptive_kr: bool = False,
    eps_budget: float = 0.25,
    drift_scale: float = 1.0,
    transition_thresh: float = 1.25,
    k_min: int = 1,
    k_max: int = 12,
    weight_scale: float = 1.0,
    activity_scale: float = 0.5,
    apply_cosine_safety: bool = False,
) -> optax.GradientTransformationExtraArgs:
    """Create a pure-JAX Optax ``GradientTransformationExtraArgs`` for nested AGSDR."""
    if mode not in VALID_AGSDR_MODES:
        raise ValueError(f"Unknown AGSDR mode {mode!r}; expected one of {sorted(VALID_AGSDR_MODES)}")
    if int(k_aux) < 1 or int(k_alpha) < 1:
        raise ValueError(f"k_aux and k_alpha must be >= 1, got k_aux={k_aux}, k_alpha={k_alpha}")
    if int(k_min) < 1 or int(k_max) < int(k_min):
        raise ValueError(f"Invalid k_min/k_max: {k_min}/{k_max}")

    inner = optax.adam(1e-3) if inner_optimizer is None else inner_optimizer
    d = float(ema_decay)
    g = float(alpha_ema_decay)
    a_static = float(min(max(static_alpha, 0.0), 1.0))

    def init_fn(params: Any) -> AGSDRStatsState:
        zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
        # Keep float32 precision for scalar trackers even if params are float32
        f0 = jnp.asarray(0.0, dtype=jnp.float32)
        return AGSDRStatsState(
            step=jnp.asarray(0, dtype=jnp.int32),
            inner_state=inner.init(params),
            mu_s=zeros,
            mu_r=zeros,
            v_s_raw=f0,
            v_r_raw=f0,
            c_sr_raw=f0,
            v_s=f0,
            v_r=f0,
            c_sr=f0,
            alpha_hist=jnp.asarray(a_static, dtype=jnp.float32),
            has_alpha_hist=jnp.asarray(False),
            cached_r=zeros,
            has_cached_r=jnp.asarray(False),
            cached_alpha=jnp.asarray(1.0 if mode == "supervised" else a_static, dtype=jnp.float32),
            steps_since_aux=jnp.asarray(0, dtype=jnp.int32),
            aux_evals=jnp.asarray(0, dtype=jnp.int32),
            accum_w_drift=f0,
            w_prev=zeros if params is not None else None,
            s_anchor=zeros,
            has_anchor=jnp.asarray(False),
        )

    def update_fn(
        updates: Any,
        state: AGSDRStatsState,
        params: Any = None,
        *,
        aux_updates: Any = None,
        w_drift_ratio: jax.Array | float | None = None,
        act_dev: jax.Array | float | None = None,
        **extra_args: Any,
    ) -> tuple[Any, AGSDRStatsState]:
        # Exact identity short-circuit for supervised mode or missing auxiliary signal
        if mode == "supervised" or aux_updates is None:
            inner_updates, next_inner_state = inner.update(updates, state.inner_state, params)
            next_state = state._replace(
                step=state.step + 1,
                inner_state=next_inner_state,
                cached_alpha=jnp.asarray(1.0, dtype=jnp.float32),
            )
            return inner_updates, next_state

        step_next = state.step + 1

        # Parameter drift accumulation for T18 adaptive K_R(t)
        if params is not None:
            step_drift = jnp.where(
                state.step > 0,
                _tree_l2_norm(jax.tree_util.tree_map(lambda a, b: a - b, params, state.w_prev)),
                0.0,
            )
            accum_drift = state.accum_w_drift + step_drift
            w_prev_next = params
        else:
            accum_drift = state.accum_w_drift
            w_prev_next = state.w_prev

        # Decide whether to accept fresh aux_updates into cached_r
        if adaptive_kr:
            anchor_norm = jnp.maximum(_tree_l2_norm(state.s_anchor), 1e-8)
            delta_s = _tree_l2_norm(jax.tree_util.tree_map(lambda a, b: a - b, updates, state.s_anchor)) / anchor_norm
            override = ((1.0 - state.cached_alpha) > 0.05) & (delta_s > transition_thresh)
            budget_trig = ((1.0 - state.cached_alpha) * drift_scale * (accum_drift + 0.35 * delta_s)) > eps_budget
            recompute_aux = (~state.has_cached_r) | (state.steps_since_aux >= k_max) | (
                (state.steps_since_aux >= k_min) & (override | budget_trig)
            )
        else:
            recompute_aux = (~state.has_cached_r) | ((state.step % k_aux) == 0)

        r_hat = jax.tree_util.tree_map(
            lambda fresh, old: jnp.where(recompute_aux, fresh, old),
            aux_updates,
            state.cached_r,
        )
        s_anchor_next = jax.tree_util.tree_map(
            lambda fresh, old: jnp.where(recompute_aux, fresh, old),
            updates,
            state.s_anchor,
        )
        accum_drift_next = jnp.where(recompute_aux, 0.0, accum_drift)
        steps_since_aux_next = jnp.where(recompute_aux, jnp.asarray(1, dtype=jnp.int32), state.steps_since_aux + 1)
        aux_evals_next = state.aux_evals + jnp.where(recompute_aux, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32))

        # Update running debiased EMA statistics on k_alpha schedule
        do_alpha_update = (state.step % k_alpha) == 0
        is_first = state.step == 0

        mu_s_next = jax.tree_util.tree_map(
            lambda s, m: jnp.where(is_first, s, d * m + (1.0 - d) * s),
            updates,
            state.mu_s,
        )
        mu_r_next = jax.tree_util.tree_map(
            lambda r, m: jnp.where(is_first, r, d * m + (1.0 - d) * r),
            r_hat,
            state.mu_r,
        )
        ds = jax.tree_util.tree_map(lambda s, m: s - m, updates, state.mu_s)
        dr = jax.tree_util.tree_map(lambda r, m: r - m, r_hat, state.mu_r)
        v_s_raw_cand = jnp.where(is_first, 0.0, d * state.v_s_raw + (1.0 - d) * _tree_dot(ds, ds))
        v_r_raw_cand = jnp.where(is_first, 0.0, d * state.v_r_raw + (1.0 - d) * _tree_dot(dr, dr))
        c_sr_raw_cand = jnp.where(is_first, 0.0, d * state.c_sr_raw + (1.0 - d) * _tree_dot(ds, dr))

        debias = jnp.maximum(1.0 - jnp.power(d, jnp.maximum(state.step, 1)), 1e-12)
        v_s_cand = jnp.where(is_first, 0.0, v_s_raw_cand / debias)
        v_r_cand = jnp.where(is_first, 0.0, v_r_raw_cand / debias)
        c_sr_cand = jnp.where(is_first, 0.0, c_sr_raw_cand / debias)

        mu_s_out = jax.tree_util.tree_map(lambda nw, old: jnp.where(do_alpha_update, nw, old), mu_s_next, state.mu_s)
        mu_r_out = jax.tree_util.tree_map(lambda nw, old: jnp.where(do_alpha_update, nw, old), mu_r_next, state.mu_r)
        v_s_raw_out = jnp.where(do_alpha_update, v_s_raw_cand, state.v_s_raw)
        v_r_raw_out = jnp.where(do_alpha_update, v_r_raw_cand, state.v_r_raw)
        c_sr_raw_out = jnp.where(do_alpha_update, c_sr_raw_cand, state.c_sr_raw)
        v_s_out = jnp.where(do_alpha_update, v_s_cand, state.v_s)
        v_r_out = jnp.where(do_alpha_update, v_r_cand, state.v_r)
        c_sr_out = jnp.where(do_alpha_update, c_sr_cand, state.c_sr)

        bias_vec = jax.tree_util.tree_map(lambda mr, ms: mr - ms, mu_r_out, mu_s_out)
        bias_sq = _tree_dot(bias_vec, bias_vec)
        norm_prod = jnp.maximum(_tree_l2_norm(mu_s_out) * _tree_l2_norm(mu_r_out), 1e-12)
        cos_align = _tree_dot(mu_s_out, mu_r_out) / norm_prod

        if mode == "unsupervised":
            alpha_cand = jnp.asarray(0.0, dtype=jnp.float32)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
        elif mode == "static_gsdr":
            alpha_cand = jnp.asarray(a_static, dtype=jnp.float32)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
        elif mode == "AGSDR-V":
            alpha_cand = _alpha_var_opt_jax(v_s_out, v_r_out, jnp.asarray(0.0, dtype=jnp.float32))
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
        elif mode == "AGSDR-MV":
            alpha_cand = _alpha_mse_opt_jax(v_s_out, v_r_out, bias_sq, jnp.asarray(0.0, dtype=jnp.float32))
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
        elif mode == "AGSDR-C":
            a_var = _alpha_var_opt_jax(v_s_out, v_r_out, c_sr_out)
            alpha_cand = jnp.where(cos_align < 0.0, 1.0, a_var)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
        elif mode == "AGSDR-B":
            alpha_cand = _alpha_mse_opt_jax(v_s_out, v_r_out, bias_sq, c_sr_out)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
        elif mode == "AGSDR-H":
            a_raw = _alpha_mse_opt_jax(v_s_out, v_r_out, bias_sq, c_sr_out)
            smoothed = jnp.where(state.has_alpha_hist, g * state.alpha_hist + (1.0 - g) * a_raw, a_raw)
            alpha_cand = jnp.clip(smoothed, 0.0, 1.0)
            alpha_hist_out = jnp.where(do_alpha_update, alpha_cand, state.alpha_hist)
            has_hist_out = state.has_alpha_hist | do_alpha_update
        elif mode == "AGSDR-W":
            a_b = _alpha_mse_opt_jax(v_s_out, v_r_out, bias_sq, c_sr_out)
            ratio = jnp.asarray(0.0, dtype=jnp.float32) if w_drift_ratio is None else jnp.maximum(jnp.asarray(w_drift_ratio, dtype=jnp.float32), 0.0)
            a_mod = jnp.clip(a_b / (1.0 + float(weight_scale) * ratio), 0.0, 1.0)
            alpha_cand = jnp.where(cos_align < 0.0, 1.0, a_mod) if apply_cosine_safety else a_mod
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
        elif mode == "AGSDR-X":
            a_b = _alpha_mse_opt_jax(v_s_out, v_r_out, bias_sq, c_sr_out)
            dev = jnp.asarray(0.0, dtype=jnp.float32) if act_dev is None else jnp.maximum(jnp.asarray(act_dev, dtype=jnp.float32), 0.0)
            a_mod = jnp.clip(a_b / (1.0 + float(activity_scale) * dev), 0.0, 1.0)
            alpha_cand = jnp.where(cos_align < 0.0, 1.0, a_mod) if apply_cosine_safety else a_mod
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
        else:
            alpha_cand = jnp.asarray(a_static, dtype=jnp.float32)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist

        alpha_t = jnp.where(do_alpha_update, alpha_cand, state.cached_alpha)
        mixed_grad = jax.tree_util.tree_map(
            lambda s, r: alpha_t.astype(s.dtype) * s + (1.0 - alpha_t.astype(s.dtype)) * r,
            updates,
            r_hat,
        )
        inner_updates, next_inner_state = inner.update(mixed_grad, state.inner_state, params)
        next_state = AGSDRStatsState(
            step=step_next,
            inner_state=next_inner_state,
            mu_s=mu_s_out,
            mu_r=mu_r_out,
            v_s_raw=v_s_raw_out,
            v_r_raw=v_r_raw_out,
            c_sr_raw=c_sr_raw_out,
            v_s=v_s_out,
            v_r=v_r_out,
            c_sr=c_sr_out,
            alpha_hist=alpha_hist_out,
            has_alpha_hist=has_hist_out,
            cached_r=r_hat,
            has_cached_r=jnp.asarray(True),
            cached_alpha=alpha_t,
            steps_since_aux=steps_since_aux_next,
            aux_evals=aux_evals_next,
            accum_w_drift=accum_drift_next,
            w_prev=w_prev_next,
            s_anchor=s_anchor_next,
            has_anchor=jnp.asarray(True),
        )
        return inner_updates, next_state

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


class AGSDROscState(NamedTuple):
    """Pure-JAX pytree state for endogenous/oscillatory Optax AGSDR."""

    step: jax.Array
    inner_state: Any
    ref_vec: Any
    has_ref: jax.Array
    cos_proj: jax.Array
    sin_proj: jax.Array
    mag_proj: jax.Array
    phi: jax.Array
    amp: jax.Array
    last_alpha: jax.Array


def oscillatory_agsdr_optax_transform(
    inner_optimizer: optax.GradientTransformation | None = None,
    *,
    alpha_0: float = 0.5,
    max_amp: float = 0.35,
    ema_decay: float = 0.88,
    coherence_floor: float = 0.15,
    coherence_span: float = 0.55,
) -> optax.GradientTransformationExtraArgs:
    """Pure-JAX Optax transform for endogenous/oscillatory AGSDR (T23–T27).

    Tracks causal quadrature correlation between the directional gradient
    difference ``<S_t - R_t, e_ref>`` and the endogenous oscillator phasor
    ``exp(i * osc_phase)`` to adapt ``(phi, amp)`` online with zero oracle
    knowledge of target phase ``psi``.

    Invariants:
    - Admissible bounds: ``0 <= alpha_0 - |max_amp|`` and ``alpha_0 + |max_amp| <= 1``.
    - Exact supervised identity: when ``alpha_0 == 1.0`` and ``max_amp == 0.0``
      (or ``aux_updates is None``), ``inner_optimizer`` receives ``updates``
      bit-for-bit unmodified.
    - Full ``jax.jit`` and ``jax.lax.scan`` compatibility.
    """
    a0 = float(alpha_0)
    m_amp = float(abs(max_amp))
    if a0 - m_amp < -1e-12 or a0 + m_amp > 1.0 + 1e-12:
        raise ValueError(
            f"Inadmissible oscillatory bounds for [0, 1]: alpha_0={alpha_0}, max_amp={max_amp}"
        )
    if not (0.0 <= float(ema_decay) < 1.0):
        raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")

    inner = optax.adam(1e-3) if inner_optimizer is None else inner_optimizer
    d = float(ema_decay)
    c_floor = float(coherence_floor)
    c_span = max(float(coherence_span), 1e-6)

    def init_fn(params: Any) -> AGSDROscState:
        zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
        f0 = jnp.asarray(0.0, dtype=jnp.float32)
        return AGSDROscState(
            step=jnp.asarray(0, dtype=jnp.int32),
            inner_state=inner.init(params),
            ref_vec=zeros,
            has_ref=jnp.asarray(False),
            cos_proj=f0,
            sin_proj=f0,
            mag_proj=jnp.asarray(1e-8, dtype=jnp.float32),
            phi=f0,
            amp=f0,
            last_alpha=jnp.asarray(a0, dtype=jnp.float32),
        )

    def update_fn(
        updates: Any,
        state: AGSDROscState,
        params: Any = None,
        *,
        aux_updates: Any = None,
        osc_phase: jax.Array | float | None = None,
        alpha_override: jax.Array | float | None = None,
        **extra_args: Any,
    ) -> tuple[Any, AGSDROscState]:
        # Exact identity short-circuit when aux_updates is absent or fixed alpha=1
        if aux_updates is None or (alpha_override is None and a0 == 1.0 and m_amp == 0.0):
            inner_updates, next_inner = inner.update(updates, state.inner_state, params)
            return inner_updates, state._replace(
                step=state.step + 1,
                inner_state=next_inner,
                last_alpha=jnp.asarray(1.0, dtype=jnp.float32),
            )

        if alpha_override is not None:
            alpha_t = jnp.clip(jnp.asarray(alpha_override, dtype=jnp.float32), 0.0, 1.0)
            mixed_grad = jax.tree_util.tree_map(
                lambda s, r: alpha_t.astype(s.dtype) * s + (1.0 - alpha_t.astype(s.dtype)) * r,
                updates,
                aux_updates,
            )
            inner_updates, next_inner = inner.update(mixed_grad, state.inner_state, params)
            return inner_updates, state._replace(
                step=state.step + 1,
                inner_state=next_inner,
                last_alpha=alpha_t,
            )

        theta = jnp.asarray(0.0 if osc_phase is None else osc_phase, dtype=jnp.float32)
        s_norm = jnp.maximum(_tree_l2_norm(updates), 1e-8)
        s_unit = jax.tree_util.tree_map(lambda x: x / s_norm.astype(x.dtype), updates)
        ref_raw = jax.tree_util.tree_map(
            lambda su, rv: jnp.where(state.has_ref, 0.95 * rv + 0.05 * su, su),
            s_unit,
            state.ref_vec,
        )
        ref_norm = jnp.maximum(_tree_l2_norm(ref_raw), 1e-8)
        ref_next = jax.tree_util.tree_map(lambda x: x / ref_norm.astype(x.dtype), ref_raw)

        diff = jax.tree_util.tree_map(lambda s, r: s - r, updates, aux_updates)
        scalar_d = _tree_dot(diff, ref_next)

        cos_next = d * state.cos_proj + (1.0 - d) * scalar_d * jnp.cos(theta)
        sin_next = d * state.sin_proj + (1.0 - d) * scalar_d * jnp.sin(theta)
        mag_next = d * state.mag_proj + (1.0 - d) * jnp.abs(scalar_d)
        phasor_norm = jnp.hypot(cos_next, sin_next)
        coherence = jnp.clip(phasor_norm / jnp.maximum(mag_next, 1e-8), 0.0, 1.0)
        phi_next = jnp.where(phasor_norm > 1e-9, jnp.arctan2(-sin_next, cos_next), state.phi)
        amp_next = jnp.asarray(m_amp, dtype=jnp.float32) * jnp.clip((coherence - c_floor) / c_span, 0.0, 1.0)
        alpha_t = jnp.clip(jnp.asarray(a0, dtype=jnp.float32) + amp_next * jnp.cos(theta + phi_next), 0.0, 1.0)

        mixed_grad = jax.tree_util.tree_map(
            lambda s, r: alpha_t.astype(s.dtype) * s + (1.0 - alpha_t.astype(s.dtype)) * r,
            updates,
            aux_updates,
        )
        inner_updates, next_inner = inner.update(mixed_grad, state.inner_state, params)
        next_state = AGSDROscState(
            step=state.step + 1,
            inner_state=next_inner,
            ref_vec=ref_next,
            has_ref=jnp.asarray(True),
            cos_proj=cos_next,
            sin_proj=sin_next,
            mag_proj=mag_next,
            phi=phi_next,
            amp=amp_next,
            last_alpha=alpha_t,
        )
        return inner_updates, next_state

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


class StateDependentAGSDRState(NamedTuple):
    """Pure-JAX pytree state for minimal nonoscillatory state-dependent AGSDR (P5d)."""

    step: jax.Array
    inner_state: Any
    mu_s: Any
    mu_r: Any
    v_s_slow_raw: jax.Array
    v_s_fast_raw: jax.Array
    v_r_raw: jax.Array
    c_sr_raw: jax.Array
    cached_alpha: jax.Array


def state_dependent_agsdr_optax_transform(
    inner_optimizer: optax.GradientTransformation | None = None,
    *,
    ema_slow: float = 0.90,
    ema_fast: float = 0.50,
    group_spec: tuple[tuple[int, ...], ...] | None = None,
) -> optax.GradientTransformationExtraArgs:
    """Minimal nonoscillatory state-dependent AGSDR reference transform (P5d).

    Implements the conditional MSE-optimal mixing rule (T3, T5, T10, T12, T14, T20b):
    - Debiased slow EMA (``ema_slow``) for ``mu_s, mu_r, V_S_slow, V_R, C_SR``
      and fast EMA (``ema_fast``) for ``V_S_fast``; effective variance
      ``V_S_eff = max(V_S_slow, V_S_fast)``.
    - Smooth cosine alignment safety gate: when ``cos(mu_s, mu_r) < 0``,
      ``alpha_t = alpha_mse + (1 - alpha_mse) * (-cos)``.
    - When ``group_spec`` is provided (tuple of index tuples for a 1D parameter
      vector, e.g. ``((0, 1), (2, 5), (3, 4))``), computes ``alpha_g(t)``
      independently per group (T12 ``N3-AGSDR-B-Layer``).
    - Exact identity pass-through when ``aux_updates is None``.
    """
    inner = optax.adam(1e-3) if inner_optimizer is None else inner_optimizer
    d_slow = float(ema_slow)
    d_fast = float(ema_fast)
    n_groups = 1 if group_spec is None else len(group_spec)
    group_indices = (
        None
        if group_spec is None
        else tuple(jnp.asarray(g, dtype=jnp.int32) for g in group_spec)
    )

    def init_fn(params: Any) -> StateDependentAGSDRState:
        zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
        shape = () if group_indices is None else (n_groups,)
        z_arr = jnp.zeros(shape, dtype=jnp.float32)
        return StateDependentAGSDRState(
            step=jnp.asarray(0, dtype=jnp.int32),
            inner_state=inner.init(params),
            mu_s=zeros,
            mu_r=zeros,
            v_s_slow_raw=z_arr,
            v_s_fast_raw=z_arr,
            v_r_raw=z_arr,
            c_sr_raw=z_arr,
            cached_alpha=jnp.ones(shape, dtype=jnp.float32),
        )

    def update_fn(
        updates: Any,
        state: StateDependentAGSDRState,
        params: Any = None,
        *,
        aux_updates: Any = None,
        **extra_args: Any,
    ) -> tuple[Any, StateDependentAGSDRState]:
        if aux_updates is None:
            inner_updates, next_inner = inner.update(updates, state.inner_state, params)
            shape = () if group_indices is None else (n_groups,)
            return inner_updates, state._replace(
                step=state.step + 1,
                inner_state=next_inner,
                cached_alpha=jnp.ones(shape, dtype=jnp.float32),
            )

        is_first = state.step == 0
        mu_s_next = jax.tree_util.tree_map(
            lambda s, m: jnp.where(is_first, s, d_slow * m + (1.0 - d_slow) * s),
            updates,
            state.mu_s,
        )
        mu_r_next = jax.tree_util.tree_map(
            lambda r, m: jnp.where(is_first, r, d_slow * m + (1.0 - d_slow) * r),
            aux_updates,
            state.mu_r,
        )
        ds = jax.tree_util.tree_map(lambda s, m: s - m, updates, state.mu_s)
        dr = jax.tree_util.tree_map(lambda r, m: r - m, aux_updates, state.mu_r)

        debias_slow = jnp.maximum(1.0 - jnp.power(d_slow, jnp.maximum(state.step, 1)), 1e-12)
        debias_fast = jnp.maximum(1.0 - jnp.power(d_fast, jnp.maximum(state.step, 1)), 1e-12)

        if group_indices is None:
            ds_sq = _tree_dot(ds, ds)
            dr_sq = _tree_dot(dr, dr)
            ds_dr = _tree_dot(ds, dr)
            v_s_slow_raw = jnp.where(is_first, 0.0, d_slow * state.v_s_slow_raw + (1.0 - d_slow) * ds_sq)
            v_s_fast_raw = jnp.where(is_first, 0.0, d_fast * state.v_s_fast_raw + (1.0 - d_fast) * ds_sq)
            v_r_raw = jnp.where(is_first, 0.0, d_slow * state.v_r_raw + (1.0 - d_slow) * dr_sq)
            c_sr_raw = jnp.where(is_first, 0.0, d_slow * state.c_sr_raw + (1.0 - d_slow) * ds_dr)

            v_s_eff = jnp.where(is_first, 0.0, jnp.maximum(v_s_slow_raw / debias_slow, v_s_fast_raw / debias_fast))
            v_r = jnp.where(is_first, 0.0, v_r_raw / debias_slow)
            c_sr = jnp.where(is_first, 0.0, c_sr_raw / debias_slow)

            bias_vec = jax.tree_util.tree_map(lambda mr, ms: mr - ms, mu_r_next, mu_s_next)
            bias_sq = _tree_dot(bias_vec, bias_vec)
            norm_prod = jnp.maximum(_tree_l2_norm(mu_s_next) * _tree_l2_norm(mu_r_next), 1e-12)
            cos_align = _tree_dot(mu_s_next, mu_r_next) / norm_prod

            a_mse = _alpha_mse_opt_jax(v_s_eff, v_r, bias_sq, c_sr)
            neg_cos = jnp.maximum(-cos_align, 0.0)
            alpha_t = jnp.clip(a_mse + (1.0 - a_mse) * neg_cos, 0.0, 1.0)
            mixed_grad = jax.tree_util.tree_map(
                lambda s, r: alpha_t.astype(s.dtype) * s + (1.0 - alpha_t.astype(s.dtype)) * r,
                updates,
                aux_updates,
            )
        else:
            # Per-channel-group independent alpha_g(t) (T12) on 1D parameter vector
            ds_arr = jnp.asarray(ds, dtype=jnp.float32)
            dr_arr = jnp.asarray(dr, dtype=jnp.float32)
            ms_arr = jnp.asarray(mu_s_next, dtype=jnp.float32)
            mr_arr = jnp.asarray(mu_r_next, dtype=jnp.float32)

            ds_sq_g = jnp.stack([jnp.sum(ds_arr[idx] ** 2) for idx in group_indices])
            dr_sq_g = jnp.stack([jnp.sum(dr_arr[idx] ** 2) for idx in group_indices])
            ds_dr_g = jnp.stack([jnp.sum(ds_arr[idx] * dr_arr[idx]) for idx in group_indices])

            v_s_slow_raw = jnp.where(is_first, 0.0, d_slow * state.v_s_slow_raw + (1.0 - d_slow) * ds_sq_g)
            v_s_fast_raw = jnp.where(is_first, 0.0, d_fast * state.v_s_fast_raw + (1.0 - d_fast) * ds_sq_g)
            v_r_raw = jnp.where(is_first, 0.0, d_slow * state.v_r_raw + (1.0 - d_slow) * dr_sq_g)
            c_sr_raw = jnp.where(is_first, 0.0, d_slow * state.c_sr_raw + (1.0 - d_slow) * ds_dr_g)

            v_s_eff = jnp.where(is_first, 0.0, jnp.maximum(v_s_slow_raw / debias_slow, v_s_fast_raw / debias_fast))
            v_r = jnp.where(is_first, 0.0, v_r_raw / debias_slow)
            c_sr = jnp.where(is_first, 0.0, c_sr_raw / debias_slow)

            bias_sq_g = jnp.stack([jnp.sum((mr_arr[idx] - ms_arr[idx]) ** 2) for idx in group_indices])
            cos_g = jnp.stack([
                jnp.sum(ms_arr[idx] * mr_arr[idx])
                / jnp.maximum(jnp.linalg.norm(ms_arr[idx]) * jnp.linalg.norm(mr_arr[idx]), 1e-12)
                for idx in group_indices
            ])
            a_mse = _alpha_mse_opt_jax(v_s_eff, v_r, bias_sq_g, c_sr)
            neg_cos = jnp.maximum(-cos_g, 0.0)
            alpha_t = jnp.clip(a_mse + (1.0 - a_mse) * neg_cos, 0.0, 1.0)

            alpha_vec = jnp.ones_like(updates, dtype=jnp.float32)
            for g_i, idx in enumerate(group_indices):
                alpha_vec = alpha_vec.at[idx].set(alpha_t[g_i])
            alpha_vec = alpha_vec.astype(updates.dtype)
            mixed_grad = alpha_vec * updates + (1.0 - alpha_vec) * aux_updates

        inner_updates, next_inner = inner.update(mixed_grad, state.inner_state, params)
        next_state = StateDependentAGSDRState(
            step=state.step + 1,
            inner_state=next_inner,
            mu_s=mu_s_next,
            mu_r=mu_r_next,
            v_s_slow_raw=v_s_slow_raw,
            v_s_fast_raw=v_s_fast_raw,
            v_r_raw=v_r_raw,
            c_sr_raw=c_sr_raw,
            cached_alpha=alpha_t,
        )
        return inner_updates, next_state

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def _smoothstep_deadzone(x: jax.Array, c0: float = 0.2, c1: float = 0.6) -> jax.Array:
    """Smooth cubic deadzone in [0, 1]: 0 for x <= c0, 1 for x >= c1."""
    t = jnp.clip((x - c0) / max(c1 - c0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class CurvatureSafeAGSDRState(NamedTuple):
    """Pure-JAX pytree state for curvature-cancelled, rate-limited, EB-group AGSDR (Ranks 1, 3, 4)."""

    step: jax.Array
    inner_state: Any
    mu_s: Any
    mu_r: Any
    s_prev1: Any
    s_prev2: Any
    r_prev1: Any
    r_prev2: Any
    v_s_slow: jax.Array
    v_s_fast: jax.Array
    v_r_slow: jax.Array
    c_sr_slow: jax.Array
    cusum_pos: jax.Array
    cusum_neg: jax.Array
    cached_alpha: jax.Array


def curvature_safe_agsdr_optax_transform(
    inner_optimizer: optax.GradientTransformation | None = None,
    *,
    ema_slow: float = 0.90,
    ema_fast: float = 0.50,
    delta_max: float = 0.03,
    cusum_thresh: float = 3.0,
    cos_c0: float = 0.2,
    cos_c1: float = 0.6,
    group_spec: tuple[tuple[int, ...], ...] | None = None,
    eb_kappa: float = 4.0,
) -> optax.GradientTransformationExtraArgs:
    """Curvature-cancelled, rate-limited, Empirical-Bayes AGSDR (P5e Ranks 1, 3, 4)."""
    inner = optax.adam(1e-3) if inner_optimizer is None else inner_optimizer
    d_slow = float(ema_slow)
    d_fast = float(ema_fast)
    d_max = float(delta_max)
    c_thr = float(cusum_thresh)
    kappa = float(eb_kappa)
    n_groups = 1 if group_spec is None else len(group_spec)
    group_indices = (
        None
        if group_spec is None
        else tuple(jnp.asarray(g, dtype=jnp.int32) for g in group_spec)
    )
    group_dims = (
        None
        if group_spec is None
        else jnp.asarray([float(len(g)) for g in group_spec], dtype=jnp.float32)
    )

    def init_fn(params: Any) -> CurvatureSafeAGSDRState:
        zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
        shape = () if group_indices is None else (n_groups,)
        z_arr = jnp.zeros(shape, dtype=jnp.float32)
        return CurvatureSafeAGSDRState(
            step=jnp.asarray(0, dtype=jnp.int32),
            inner_state=inner.init(params),
            mu_s=zeros,
            mu_r=zeros,
            s_prev1=zeros,
            s_prev2=zeros,
            r_prev1=zeros,
            r_prev2=zeros,
            v_s_slow=z_arr,
            v_s_fast=z_arr,
            v_r_slow=z_arr,
            c_sr_slow=z_arr,
            cusum_pos=z_arr,
            cusum_neg=z_arr,
            cached_alpha=jnp.ones(shape, dtype=jnp.float32),
        )

    def update_fn(
        updates: Any,
        state: CurvatureSafeAGSDRState,
        params: Any = None,
        *,
        aux_updates: Any = None,
        split_diff_s: Any = None,
        **extra_args: Any,
    ) -> tuple[Any, CurvatureSafeAGSDRState]:
        if aux_updates is None:
            inner_updates, next_inner = inner.update(updates, state.inner_state, params)
            shape = () if group_indices is None else (n_groups,)
            return inner_updates, state._replace(
                step=state.step + 1,
                inner_state=next_inner,
                cached_alpha=jnp.ones(shape, dtype=jnp.float32),
            )

        is_first = state.step == 0
        has_diff2 = state.step >= 2
        mu_s_next = jax.tree_util.tree_map(
            lambda s, m: jnp.where(is_first, s, d_slow * m + (1.0 - d_slow) * s),
            updates,
            state.mu_s,
        )
        mu_r_next = jax.tree_util.tree_map(
            lambda r, m: jnp.where(is_first, r, d_slow * m + (1.0 - d_slow) * r),
            aux_updates,
            state.mu_r,
        )
        d2_s = jax.tree_util.tree_map(lambda s, s1, s2: s - 2.0 * s1 + s2, updates, state.s_prev1, state.s_prev2)
        d2_r = jax.tree_util.tree_map(lambda r, r1, r2: r - 2.0 * r1 + r2, aux_updates, state.r_prev1, state.r_prev2)

        if group_indices is None:
            if split_diff_s is not None:
                vs_inst = 0.25 * _tree_dot(split_diff_s, split_diff_s)
            else:
                vs_inst = jnp.where(has_diff2, _tree_dot(d2_s, d2_s) / 6.0, 0.0)
            vr_inst = jnp.where(has_diff2, _tree_dot(d2_r, d2_r) / 6.0, 0.0)
            csr_inst = jnp.where(has_diff2, _tree_dot(d2_s, d2_r) / 6.0, 0.0)

            is_first_d2 = state.step == 2
            cusum_ready = state.step >= 6
            v_fast_n = jnp.where(
                is_first_d2,
                vs_inst,
                jnp.where(has_diff2 | (split_diff_s is not None), d_fast * state.v_s_fast + (1.0 - d_fast) * vs_inst, state.v_s_fast),
            )
            log_ratio = jnp.where(cusum_ready, jnp.log((v_fast_n + 1e-8) / (state.v_s_slow + 1e-8)), 0.0)
            c_pos = jnp.where(cusum_ready, jnp.maximum(0.0, state.cusum_pos + log_ratio - 0.35), 0.0)
            c_neg = jnp.where(cusum_ready, jnp.maximum(0.0, state.cusum_neg - log_ratio - 0.35), 0.0)
            trig = cusum_ready & ((c_pos > c_thr) | (c_neg > c_thr))
            v_slow_base = jnp.where(trig, v_fast_n, state.v_s_slow)
            v_slow_n = jnp.where(
                is_first_d2,
                vs_inst,
                jnp.where(has_diff2 | (split_diff_s is not None), d_slow * v_slow_base + (1.0 - d_slow) * vs_inst, state.v_s_slow),
            )
            v_r_n = jnp.where(is_first_d2, vr_inst, jnp.where(has_diff2, d_slow * state.v_r_slow + (1.0 - d_slow) * vr_inst, state.v_r_slow))
            c_sr_n = jnp.where(is_first_d2, csr_inst, jnp.where(has_diff2, d_slow * state.c_sr_slow + (1.0 - d_slow) * csr_inst, state.c_sr_slow))
            c_pos_out = jnp.where(trig, 0.0, c_pos)
            c_neg_out = jnp.where(trig, 0.0, c_neg)

            bias_vec = jax.tree_util.tree_map(lambda mr, ms: mr - ms, mu_r_next, mu_s_next)
            bias_sq = _tree_dot(bias_vec, bias_vec)
            norm_prod = jnp.maximum(_tree_l2_norm(mu_s_next) * _tree_l2_norm(mu_r_next), 1e-12)
            cos_align = _tree_dot(mu_s_next, mu_r_next) / norm_prod

            a_mse = _alpha_mse_opt_jax(v_slow_n, v_r_n, bias_sq, c_sr_n)
            gate = _smoothstep_deadzone(-cos_align, cos_c0, cos_c1)
            a_target = jnp.clip(a_mse + (1.0 - a_mse) * gate, 0.0, 1.0)
            alpha_t = jnp.clip(
                state.cached_alpha + jnp.clip(a_target - state.cached_alpha, -d_max, d_max),
                0.0,
                1.0,
            )
            mixed_grad = jax.tree_util.tree_map(
                lambda s, r: alpha_t.astype(s.dtype) * s + (1.0 - alpha_t.astype(s.dtype)) * r,
                updates,
                aux_updates,
            )
        else:
            d2s_arr = jnp.asarray(d2_s, dtype=jnp.float32)
            d2r_arr = jnp.asarray(d2_r, dtype=jnp.float32)
            ms_arr = jnp.asarray(mu_s_next, dtype=jnp.float32)
            mr_arr = jnp.asarray(mu_r_next, dtype=jnp.float32)

            if split_diff_s is not None:
                sd_arr = jnp.asarray(split_diff_s, dtype=jnp.float32)
                vs_inst = jnp.stack([0.25 * jnp.sum(sd_arr[idx] ** 2) for idx in group_indices])
            else:
                vs_inst = jnp.where(has_diff2, jnp.stack([jnp.sum(d2s_arr[idx] ** 2) / 6.0 for idx in group_indices]), 0.0)
            vr_inst = jnp.where(has_diff2, jnp.stack([jnp.sum(d2r_arr[idx] ** 2) / 6.0 for idx in group_indices]), 0.0)
            csr_inst = jnp.where(has_diff2, jnp.stack([jnp.sum(d2s_arr[idx] * d2r_arr[idx]) / 6.0 for idx in group_indices]), 0.0)

            is_first_d2 = state.step == 2
            cusum_ready = state.step >= 6
            v_fast_n = jnp.where(
                is_first_d2,
                vs_inst,
                jnp.where(has_diff2 | (split_diff_s is not None), d_fast * state.v_s_fast + (1.0 - d_fast) * vs_inst, state.v_s_fast),
            )
            log_ratio = jnp.where(cusum_ready, jnp.log((v_fast_n + 1e-8) / (state.v_s_slow + 1e-8)), 0.0)
            c_pos = jnp.where(cusum_ready, jnp.maximum(0.0, state.cusum_pos + log_ratio - 0.35), 0.0)
            c_neg = jnp.where(cusum_ready, jnp.maximum(0.0, state.cusum_neg - log_ratio - 0.35), 0.0)
            trig = cusum_ready & ((c_pos > c_thr) | (c_neg > c_thr))
            v_slow_base = jnp.where(trig, v_fast_n, state.v_s_slow)
            v_slow_n = jnp.where(
                is_first_d2,
                vs_inst,
                jnp.where(has_diff2 | (split_diff_s is not None), d_slow * v_slow_base + (1.0 - d_slow) * vs_inst, state.v_s_slow),
            )
            v_r_n = jnp.where(is_first_d2, vr_inst, jnp.where(has_diff2, d_slow * state.v_r_slow + (1.0 - d_slow) * vr_inst, state.v_r_slow))
            c_sr_n = jnp.where(is_first_d2, csr_inst, jnp.where(has_diff2, d_slow * state.c_sr_slow + (1.0 - d_slow) * csr_inst, state.c_sr_slow))
            c_pos_out = jnp.where(trig, 0.0, c_pos)
            c_neg_out = jnp.where(trig, 0.0, c_neg)

            bias_sq_g = jnp.stack([jnp.sum((mr_arr[idx] - ms_arr[idx]) ** 2) for idx in group_indices])
            cos_g = jnp.stack([
                jnp.sum(ms_arr[idx] * mr_arr[idx])
                / jnp.maximum(jnp.linalg.norm(ms_arr[idx]) * jnp.linalg.norm(mr_arr[idx]), 1e-12)
                for idx in group_indices
            ])
            a_global = _alpha_mse_opt_jax(jnp.sum(v_slow_n), jnp.sum(v_r_n), jnp.sum(bias_sq_g), jnp.sum(c_sr_n))
            a_grp = _alpha_mse_opt_jax(v_slow_n, v_r_n, bias_sq_g, c_sr_n)

            log_vs = jnp.log(v_slow_n / jnp.maximum(group_dims, 1.0) + 1e-8)
            sig_between_sq = jnp.var(log_vs)
            sig_within_sq = (2.0 + kappa) / jnp.maximum(group_dims * 19.0, 1.0)
            rho = sig_between_sq / jnp.maximum(sig_between_sq + sig_within_sq, 1e-8)
            a_eb = (1.0 - rho) * a_global + rho * a_grp

            gate = _smoothstep_deadzone(-cos_g, cos_c0, cos_c1)
            a_target = jnp.clip(a_eb + (1.0 - a_eb) * gate, 0.0, 1.0)
            alpha_t = jnp.clip(
                state.cached_alpha + jnp.clip(a_target - state.cached_alpha, -d_max, d_max),
                0.0,
                1.0,
            )
            alpha_vec = jnp.ones_like(updates, dtype=jnp.float32)
            for g_i, idx in enumerate(group_indices):
                alpha_vec = alpha_vec.at[idx].set(alpha_t[g_i])
            alpha_vec = alpha_vec.astype(updates.dtype)
            mixed_grad = alpha_vec * updates + (1.0 - alpha_vec) * aux_updates

        inner_updates, next_inner = inner.update(mixed_grad, state.inner_state, params)
        next_state = CurvatureSafeAGSDRState(
            step=state.step + 1,
            inner_state=next_inner,
            mu_s=mu_s_next,
            mu_r=mu_r_next,
            s_prev1=updates,
            s_prev2=state.s_prev1,
            r_prev1=aux_updates,
            r_prev2=state.r_prev1,
            v_s_slow=v_slow_n,
            v_s_fast=v_fast_n,
            v_r_slow=v_r_n,
            c_sr_slow=c_sr_n,
            cusum_pos=c_pos_out,
            cusum_neg=c_neg_out,
            cached_alpha=alpha_t,
        )
        return inner_updates, next_state

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


class WhitenedAGSDRState(NamedTuple):
    """Pure-JAX pytree state for Dual-Stream Whitened AdamW-AGSDR (Rank 2)."""

    step: jax.Array
    s_opt_state: Any
    r_opt_state: Any
    s_prev1: Any
    s_prev2: Any
    r_prev1: Any
    r_prev2: Any
    v_s_w: jax.Array
    v_r_w: jax.Array
    c_sr_w: jax.Array
    cached_alpha: jax.Array


def whitened_agsdr_optax_transform(
    learning_rate: float = 1e-2,
    *,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    ema_slow: float = 0.90,
    delta_max: float = 0.03,
) -> optax.GradientTransformationExtraArgs:
    """Dual-stream preconditioned (whitened) AdamW-AGSDR (Rank 2)."""
    tx_s = optax.adamw(learning_rate=learning_rate, b1=b1, b2=b2, eps=eps, weight_decay=weight_decay)
    tx_r = optax.adamw(learning_rate=learning_rate, b1=b1, b2=b2, eps=eps, weight_decay=0.0)
    d_slow = float(ema_slow)
    d_max = float(delta_max)

    def init_fn(params: Any) -> WhitenedAGSDRState:
        zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
        f0 = jnp.asarray(0.0, dtype=jnp.float32)
        return WhitenedAGSDRState(
            step=jnp.asarray(0, dtype=jnp.int32),
            s_opt_state=tx_s.init(params),
            r_opt_state=tx_r.init(params),
            s_prev1=zeros,
            s_prev2=zeros,
            r_prev1=zeros,
            r_prev2=zeros,
            v_s_w=f0,
            v_r_w=f0,
            c_sr_w=f0,
            cached_alpha=jnp.asarray(1.0, dtype=jnp.float32),
        )

    def update_fn(
        updates: Any,
        state: WhitenedAGSDRState,
        params: Any = None,
        *,
        aux_updates: Any = None,
        **extra_args: Any,
    ) -> tuple[Any, WhitenedAGSDRState]:
        u_s, next_s_state = tx_s.update(updates, state.s_opt_state, params)
        if aux_updates is None:
            return u_s, state._replace(
                step=state.step + 1,
                s_opt_state=next_s_state,
                cached_alpha=jnp.asarray(1.0, dtype=jnp.float32),
            )

        u_r, next_r_state = tx_r.update(aux_updates, state.r_opt_state, params)
        nu_s = next_s_state[0].nu
        step_f = jnp.maximum(state.step + 1, 1).astype(jnp.float32)
        bc2 = jnp.maximum(1.0 - jnp.power(float(b2), step_f), 1e-12)
        inv_std = jax.tree_util.tree_map(lambda v: 1.0 / (jnp.sqrt(jnp.maximum(v / bc2, 0.0)) + float(eps)), nu_s)

        has_diff2 = state.step >= 2
        d2_s_w = jax.tree_util.tree_map(lambda s, s1, s2, w: (s - 2.0 * s1 + s2) * w, updates, state.s_prev1, state.s_prev2, inv_std)
        d2_r_w = jax.tree_util.tree_map(lambda r, r1, r2, w: (r - 2.0 * r1 + r2) * w, aux_updates, state.r_prev1, state.r_prev2, inv_std)

        vs_inst = jnp.where(has_diff2, _tree_dot(d2_s_w, d2_s_w) / 6.0, 0.0)
        vr_inst = jnp.where(has_diff2, _tree_dot(d2_r_w, d2_r_w) / 6.0, 0.0)
        csr_inst = jnp.where(has_diff2, _tree_dot(d2_s_w, d2_r_w) / 6.0, 0.0)

        v_s_n = jnp.where(has_diff2, d_slow * state.v_s_w + (1.0 - d_slow) * vs_inst, state.v_s_w)
        v_r_n = jnp.where(has_diff2, d_slow * state.v_r_w + (1.0 - d_slow) * vr_inst, state.v_r_w)
        c_sr_n = jnp.where(has_diff2, d_slow * state.c_sr_w + (1.0 - d_slow) * csr_inst, state.c_sr_w)

        mu_s_w = jax.tree_util.tree_map(lambda m, w: m * w, next_s_state[0].mu, inv_std)
        mu_r_w = jax.tree_util.tree_map(lambda m, w: m * w, next_r_state[0].mu, inv_std)
        bias_w = jax.tree_util.tree_map(lambda mr, ms: mr - ms, mu_r_w, mu_s_w)
        bias_sq = _tree_dot(bias_w, bias_w)
        cos_align = _tree_dot(mu_s_w, mu_r_w) / jnp.maximum(_tree_l2_norm(mu_s_w) * _tree_l2_norm(mu_r_w), 1e-12)

        a_mse = _alpha_mse_opt_jax(v_s_n, v_r_n, bias_sq, c_sr_n)
        gate = _smoothstep_deadzone(-cos_align, 0.2, 0.6)
        a_target = jnp.clip(a_mse + (1.0 - a_mse) * gate, 0.0, 1.0)
        alpha_t = jnp.clip(state.cached_alpha + jnp.clip(a_target - state.cached_alpha, -d_max, d_max), 0.0, 1.0)

        mixed_updates = jax.tree_util.tree_map(
            lambda us, ur: alpha_t.astype(us.dtype) * us + (1.0 - alpha_t.astype(us.dtype)) * ur,
            u_s,
            u_r,
        )
        return mixed_updates, WhitenedAGSDRState(
            step=state.step + 1,
            s_opt_state=next_s_state,
            r_opt_state=next_r_state,
            s_prev1=updates,
            s_prev2=state.s_prev1,
            r_prev1=aux_updates,
            r_prev2=state.r_prev1,
            v_s_w=v_s_n,
            v_r_w=v_r_n,
            c_sr_w=c_sr_n,
            cached_alpha=alpha_t,
        )

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


class OrthogonalAGSDRState(NamedTuple):
    """Pure-JAX pytree state for Orthogonal / Null-Space AGSDR (Rank 5)."""

    step: jax.Array
    inner_state: Any
    mu_s: Any
    mu_r: Any
    s_prev1: Any
    s_prev2: Any
    r_prev1: Any
    r_prev2: Any
    v_s_slow: jax.Array
    v_r_slow: jax.Array
    c_sr_slow: jax.Array
    cached_alpha: jax.Array


def orthogonal_agsdr_optax_transform(
    inner_optimizer: optax.GradientTransformation | None = None,
    *,
    ema_slow: float = 0.90,
    delta_max: float = 0.03,
    beta_perp: float = 0.25,
) -> optax.GradientTransformationExtraArgs:
    """Orthogonal / Null-Space AGSDR (Rank 5, PCGrad-AGSDR)."""
    inner = optax.adam(1e-3) if inner_optimizer is None else inner_optimizer
    d_slow = float(ema_slow)
    d_max = float(delta_max)
    b_perp = float(beta_perp)

    def init_fn(params: Any) -> OrthogonalAGSDRState:
        zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
        f0 = jnp.asarray(0.0, dtype=jnp.float32)
        return OrthogonalAGSDRState(
            step=jnp.asarray(0, dtype=jnp.int32),
            inner_state=inner.init(params),
            mu_s=zeros,
            mu_r=zeros,
            s_prev1=zeros,
            s_prev2=zeros,
            r_prev1=zeros,
            r_prev2=zeros,
            v_s_slow=f0,
            v_r_slow=f0,
            c_sr_slow=f0,
            cached_alpha=jnp.asarray(1.0, dtype=jnp.float32),
        )

    def update_fn(
        updates: Any,
        state: OrthogonalAGSDRState,
        params: Any = None,
        *,
        aux_updates: Any = None,
        **extra_args: Any,
    ) -> tuple[Any, OrthogonalAGSDRState]:
        if aux_updates is None:
            inner_updates, next_inner = inner.update(updates, state.inner_state, params)
            return inner_updates, state._replace(
                step=state.step + 1,
                inner_state=next_inner,
                cached_alpha=jnp.asarray(1.0, dtype=jnp.float32),
            )

        is_first = state.step == 0
        has_diff2 = state.step >= 2
        mu_s_next = jax.tree_util.tree_map(
            lambda s, m: jnp.where(is_first, s, d_slow * m + (1.0 - d_slow) * s),
            updates,
            state.mu_s,
        )
        mu_r_next = jax.tree_util.tree_map(
            lambda r, m: jnp.where(is_first, r, d_slow * m + (1.0 - d_slow) * r),
            aux_updates,
            state.mu_r,
        )

        ms_norm_sq = jnp.maximum(_tree_dot(mu_s_next, mu_s_next), 1e-12)
        proj_coeff = _tree_dot(aux_updates, mu_s_next) / ms_norm_sq
        r_par = jax.tree_util.tree_map(lambda m: proj_coeff.astype(m.dtype) * m, mu_s_next)
        r_perp = jax.tree_util.tree_map(lambda r, rp: r - rp, aux_updates, r_par)

        d2_s = jax.tree_util.tree_map(lambda s, s1, s2: s - 2.0 * s1 + s2, updates, state.s_prev1, state.s_prev2)
        d2_r = jax.tree_util.tree_map(lambda r, r1, r2: r - 2.0 * r1 + r2, aux_updates, state.r_prev1, state.r_prev2)
        v_s_n = jnp.where(has_diff2, d_slow * state.v_s_slow + (1.0 - d_slow) * (_tree_dot(d2_s, d2_s) / 6.0), state.v_s_slow)
        v_r_n = jnp.where(has_diff2, d_slow * state.v_r_slow + (1.0 - d_slow) * (_tree_dot(d2_r, d2_r) / 6.0), state.v_r_slow)
        c_sr_n = jnp.where(has_diff2, d_slow * state.c_sr_slow + (1.0 - d_slow) * (_tree_dot(d2_s, d2_r) / 6.0), state.c_sr_slow)

        bias_vec = jax.tree_util.tree_map(lambda mr, ms: mr - ms, mu_r_next, mu_s_next)
        bias_sq = _tree_dot(bias_vec, bias_vec)
        cos_align = _tree_dot(mu_s_next, mu_r_next) / jnp.maximum(_tree_l2_norm(mu_s_next) * _tree_l2_norm(mu_r_next), 1e-12)
        a_mse = _alpha_mse_opt_jax(v_s_n, v_r_n, bias_sq, c_sr_n)
        gate = _smoothstep_deadzone(-cos_align, 0.2, 0.6)
        a_target = jnp.clip(a_mse + (1.0 - a_mse) * gate, 0.0, 1.0)
        alpha_t = jnp.clip(state.cached_alpha + jnp.clip(a_target - state.cached_alpha, -d_max, d_max), 0.0, 1.0)

        mixed_grad = jax.tree_util.tree_map(
            lambda s, rp, ro: alpha_t.astype(s.dtype) * s + (1.0 - alpha_t.astype(s.dtype)) * rp + jnp.asarray(b_perp, dtype=s.dtype) * ro,
            updates,
            r_par,
            r_perp,
        )
        inner_updates, next_inner = inner.update(mixed_grad, state.inner_state, params)
        return inner_updates, OrthogonalAGSDRState(
            step=state.step + 1,
            inner_state=next_inner,
            mu_s=mu_s_next,
            mu_r=mu_r_next,
            s_prev1=updates,
            s_prev2=state.s_prev1,
            r_prev1=aux_updates,
            r_prev2=state.r_prev1,
            v_s_slow=v_s_n,
            v_r_slow=v_r_n,
            c_sr_slow=c_sr_n,
            cached_alpha=alpha_t,
        )

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


class EnvelopeAGSDRState(NamedTuple):
    """Pure-JAX pytree state for E5-AGSDR-Envelope (Ranks 1+2+3+5+6)."""

    step: jax.Array
    s_opt_state: Any
    r_opt_state: Any
    s_prev1: Any
    s_prev2: Any
    r_prev1: Any
    r_prev2: Any
    v_s_w: jax.Array
    v_s_fast: jax.Array
    v_r_w: jax.Array
    c_sr_w: jax.Array
    cusum_pos: jax.Array
    cusum_neg: jax.Array
    cached_alpha: jax.Array


def envelope_agsdr_optax_transform(
    learning_rate: float = 1e-2,
    *,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    ema_slow: float = 0.90,
    ema_fast: float = 0.50,
    delta_max: float = 0.03,
    cusum_thresh: float = 3.0,
    beta_perp: float = 0.20,
    scale_invariant: bool = True,
) -> optax.GradientTransformationExtraArgs:
    """E5-AGSDR-Envelope combining Ranks 1, 2, 3, 5, and 6 for nested dominance.

    - Rank 1: second-difference quadratic variation (or exact ``split_diff_s``) + symmetric CUSUM.
    - Rank 2: dual-stream whitened AdamW metric (bit-for-bit ``optax.adamw`` when ``aux_updates is None``).
    - Rank 3: rate-limited ``|alpha_t - alpha_{t-1}| <= delta_max`` + smoothstep deadzone cosine gate.
    - Rank 5: orthogonal decomposition of whitened auxiliary update ``u_R = u_R_par + u_R_perp``.
    - Rank 6: scale-invariant norm decoupling rescaling ``R`` by ``||mu_S^(D)|| / ||mu_R^(D)||``.
    """
    tx_s = optax.adamw(learning_rate=learning_rate, b1=b1, b2=b2, eps=eps, weight_decay=weight_decay)
    tx_r = optax.adamw(learning_rate=learning_rate, b1=b1, b2=b2, eps=eps, weight_decay=0.0)
    d_slow = float(ema_slow)
    d_fast = float(ema_fast)
    d_max = float(delta_max)
    c_thr = float(cusum_thresh)
    b_perp = float(beta_perp)

    def init_fn(params: Any) -> EnvelopeAGSDRState:
        zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
        f0 = jnp.asarray(0.0, dtype=jnp.float32)
        return EnvelopeAGSDRState(
            step=jnp.asarray(0, dtype=jnp.int32),
            s_opt_state=tx_s.init(params),
            r_opt_state=tx_r.init(params),
            s_prev1=zeros,
            s_prev2=zeros,
            r_prev1=zeros,
            r_prev2=zeros,
            v_s_w=f0,
            v_s_fast=f0,
            v_r_w=f0,
            c_sr_w=f0,
            cusum_pos=f0,
            cusum_neg=f0,
            cached_alpha=jnp.asarray(1.0, dtype=jnp.float32),
        )

    def update_fn(
        updates: Any,
        state: EnvelopeAGSDRState,
        params: Any = None,
        *,
        aux_updates: Any = None,
        split_diff_s: Any = None,
        **extra_args: Any,
    ) -> tuple[Any, EnvelopeAGSDRState]:
        u_s, next_s_state = tx_s.update(updates, state.s_opt_state, params)
        if aux_updates is None:
            return u_s, state._replace(
                step=state.step + 1,
                s_opt_state=next_s_state,
                cached_alpha=jnp.asarray(1.0, dtype=jnp.float32),
            )

        u_r, next_r_state = tx_r.update(aux_updates, state.r_opt_state, params)
        nu_s = next_s_state[0].nu
        step_f = jnp.maximum(state.step + 1, 1).astype(jnp.float32)
        bc2 = jnp.maximum(1.0 - jnp.power(float(b2), step_f), 1e-12)
        inv_std = jax.tree_util.tree_map(lambda v: 1.0 / (jnp.sqrt(jnp.maximum(v / bc2, 0.0)) + float(eps)), nu_s)

        mu_s_w = jax.tree_util.tree_map(lambda m, w: m * w, next_s_state[0].mu, inv_std)
        mu_r_w_raw = jax.tree_util.tree_map(lambda m, w: m * w, next_r_state[0].mu, inv_std)

        if scale_invariant:
            r_scale = _tree_l2_norm(mu_s_w) / jnp.maximum(_tree_l2_norm(mu_r_w_raw), 1e-12)
        else:
            r_scale = jnp.asarray(1.0, dtype=jnp.float32)
        mu_r_w = jax.tree_util.tree_map(lambda m: m * r_scale.astype(m.dtype), mu_r_w_raw)

        has_diff2 = state.step >= 2
        if split_diff_s is not None:
            sd_w = jax.tree_util.tree_map(lambda d, w: d * w, split_diff_s, inv_std)
            vs_inst = 0.25 * _tree_dot(sd_w, sd_w)
        else:
            d2_s_w = jax.tree_util.tree_map(lambda s, s1, s2, w: (s - 2.0 * s1 + s2) * w, updates, state.s_prev1, state.s_prev2, inv_std)
            vs_inst = jnp.where(has_diff2, _tree_dot(d2_s_w, d2_s_w) / 6.0, 0.0)

        d2_r_w = jax.tree_util.tree_map(
            lambda r, r1, r2, w: (r - 2.0 * r1 + r2) * w * r_scale.astype(w.dtype),
            aux_updates,
            state.r_prev1,
            state.r_prev2,
            inv_std,
        )
        d2_s_for_cov = jax.tree_util.tree_map(lambda s, s1, s2, w: (s - 2.0 * s1 + s2) * w, updates, state.s_prev1, state.s_prev2, inv_std)
        vr_inst = jnp.where(has_diff2, _tree_dot(d2_r_w, d2_r_w) / 6.0, 0.0)
        csr_inst = jnp.where(has_diff2, _tree_dot(d2_s_for_cov, d2_r_w) / 6.0, 0.0)

        is_first_d2 = state.step == 2
        cusum_ready = state.step >= 6
        v_fast_n = jnp.where(
            is_first_d2,
            vs_inst,
            jnp.where(has_diff2 | (split_diff_s is not None), d_fast * state.v_s_fast + (1.0 - d_fast) * vs_inst, state.v_s_fast),
        )
        log_ratio = jnp.where(cusum_ready, jnp.log((v_fast_n + 1e-8) / (state.v_s_w + 1e-8)), 0.0)
        c_pos = jnp.where(cusum_ready, jnp.maximum(0.0, state.cusum_pos + log_ratio - 0.35), 0.0)
        c_neg = jnp.where(cusum_ready, jnp.maximum(0.0, state.cusum_neg - log_ratio - 0.35), 0.0)
        trig = cusum_ready & ((c_pos > c_thr) | (c_neg > c_thr))
        v_slow_base = jnp.where(trig, v_fast_n, state.v_s_w)
        v_s_n = jnp.where(
            is_first_d2,
            vs_inst,
            jnp.where(has_diff2 | (split_diff_s is not None), d_slow * v_slow_base + (1.0 - d_slow) * vs_inst, state.v_s_w),
        )
        v_r_n = jnp.where(is_first_d2, vr_inst, jnp.where(has_diff2, d_slow * state.v_r_w + (1.0 - d_slow) * vr_inst, state.v_r_w))
        c_sr_n = jnp.where(is_first_d2, csr_inst, jnp.where(has_diff2, d_slow * state.c_sr_w + (1.0 - d_slow) * csr_inst, state.c_sr_w))
        c_pos_out = jnp.where(trig, 0.0, c_pos)
        c_neg_out = jnp.where(trig, 0.0, c_neg)

        bias_w = jax.tree_util.tree_map(lambda mr, ms: mr - ms, mu_r_w, mu_s_w)
        bias_sq = _tree_dot(bias_w, bias_w)
        cos_align = _tree_dot(mu_s_w, mu_r_w) / jnp.maximum(_tree_l2_norm(mu_s_w) * _tree_l2_norm(mu_r_w), 1e-12)
        a_mse = _alpha_mse_opt_jax(v_s_n, v_r_n, bias_sq, c_sr_n)
        gate = _smoothstep_deadzone(-cos_align, 0.2, 0.6)
        a_target = jnp.clip(a_mse + (1.0 - a_mse) * gate, 0.0, 1.0)
        alpha_t = jnp.clip(state.cached_alpha + jnp.clip(a_target - state.cached_alpha, -d_max, d_max), 0.0, 1.0)

        # Orthogonal decomposition in preconditioned update space (Rank 5)
        us_norm_sq = jnp.maximum(_tree_dot(u_s, u_s), 1e-12)
        proj = _tree_dot(u_r, u_s) / us_norm_sq
        ur_par = jax.tree_util.tree_map(lambda x: proj.astype(x.dtype) * x, u_s)
        ur_perp = jax.tree_util.tree_map(lambda ur, urp: ur - urp, u_r, ur_par)
        eff_beta = jnp.asarray(b_perp, dtype=jnp.float32) * (1.0 - gate)

        mixed_updates = jax.tree_util.tree_map(
            lambda us, urp, uro: alpha_t.astype(us.dtype) * us + (1.0 - alpha_t.astype(us.dtype)) * urp + eff_beta.astype(us.dtype) * uro,
            u_s,
            ur_par,
            ur_perp,
        )
        return mixed_updates, EnvelopeAGSDRState(
            step=state.step + 1,
            s_opt_state=next_s_state,
            r_opt_state=next_r_state,
            s_prev1=updates,
            s_prev2=state.s_prev1,
            r_prev1=aux_updates,
            r_prev2=state.r_prev1,
            v_s_w=v_s_n,
            v_s_fast=v_fast_n,
            v_r_w=v_r_n,
            c_sr_w=c_sr_n,
            cusum_pos=c_pos_out,
            cusum_neg=c_neg_out,
            cached_alpha=alpha_t,
        )

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)
