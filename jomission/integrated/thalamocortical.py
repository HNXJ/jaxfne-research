"""District 4: Pure-JAX Soplata-inspired Thalamocortical (TC-RE) rebound oscillator.

Models reciprocal TC-RE slow-oscillation / spindle rebound dynamics with:
  - T-type Ca2+ inactivation variable ``h_T`` (deinactivates under RE hyperpolarization)
  - Hyperpolarization-activated sag ``h_H`` (pacemaker depolarization)
  - Propofol-sensitive ``RE -> TC`` GABA_A conductance and decay prolongation
  - Exact zero-coupling identity: ``g_tc_ctx == 0.0`` produces zero cortical drive.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from jomission.integrated.pharmacology import ReceptorModulation


@dataclass(frozen=True)
class ThalamocorticalConfig:
    """Parameters for the coupled TC-RE thalamic pacemaker loop."""

    g_tc_ctx: float = 0.0
    g_ctx_tc: float = 0.15
    tau_tc_ms: float = 20.0
    tau_re_ms: float = 15.0
    tau_ht_ms: float = 180.0
    tau_hh_ms: float = 650.0
    tau_gabaa_re_ms: float = 12.0
    g_t_rebound: float = 2.6
    g_h_sag: float = 1.4
    base_tc_drive: float = -0.35
    base_re_drive: float = -0.10


class ThalamocorticalState(NamedTuple):
    """Dynamical state of the TC-RE loop (native JAX PyTree)."""

    v_tc: jax.Array
    v_re: jax.Array
    h_t: jax.Array
    h_h: jax.Array
    s_gabaa_re: jax.Array


def init_tcre_state() -> ThalamocorticalState:
    return ThalamocorticalState(
        v_tc=jnp.float32(-64.0),
        v_re=jnp.float32(-62.0),
        h_t=jnp.float32(0.35),
        h_h=jnp.float32(0.25),
        s_gabaa_re=jnp.float32(0.10),
    )


def step_tcre_oscillator(
    state: ThalamocorticalState,
    ctx_rate_norm: jax.Array,
    dt_ms: float,
    cfg: ThalamocorticalConfig,
    mod: ReceptorModulation,
) -> tuple[ThalamocorticalState, dict[str, jax.Array]]:
    """Advance TC-RE loop by ``dt_ms`` with Propofol-sensitive RE->TC GABA_A prolongation."""
    dt = jnp.float32(dt_ms)
    tau_ga = jnp.float32(max(2.0, cfg.tau_gabaa_re_ms * mod.tau_gabaa_mult))
    g_ga = jnp.float32(mod.g_gabaa_mult)

    # Firing rates via smooth sigmoidal f-I (normalized to [0, 1] -> scaled to Hz)
    r_tc = jax.nn.sigmoid((state.v_tc + 56.0) / 4.0)
    r_re = jax.nn.sigmoid((state.v_re + 56.0) / 4.0)

    # T-type Ca2+ window activation & deinactivation under hyperpolarization
    m_t = jax.nn.sigmoid((state.v_tc + 61.0) / 3.5)
    h_t_inf = jax.nn.sigmoid(-(state.v_tc + 66.0) / 4.0)
    h_h_inf = jax.nn.sigmoid(-(state.v_tc + 68.0) / 5.5)

    i_t = jnp.float32(cfg.g_t_rebound) * (m_t**2) * state.h_t * (4.0)
    i_h = jnp.float32(cfg.g_h_sag) * state.h_h * (2.5)
    i_re_to_tc = -g_ga * state.s_gabaa_re * (5.5)

    v_tc_inf = -64.0 + jnp.float32(cfg.base_tc_drive) * 6.0 + i_t + i_h + i_re_to_tc + jnp.float32(cfg.g_ctx_tc) * ctx_rate_norm * 4.0
    v_re_inf = -62.0 + jnp.float32(cfg.base_re_drive) * 4.0 + 7.5 * r_tc + jnp.float32(cfg.g_ctx_tc) * ctx_rate_norm * 3.0

    dec_tc = jnp.exp(-dt / jnp.float32(cfg.tau_tc_ms))
    dec_re = jnp.exp(-dt / jnp.float32(cfg.tau_re_ms))
    dec_ht = jnp.exp(-dt / jnp.float32(cfg.tau_ht_ms))
    dec_hh = jnp.exp(-dt / jnp.float32(cfg.tau_hh_ms))
    dec_ga = jnp.exp(-dt / tau_ga)

    v_tc_n = jnp.clip(v_tc_inf + (state.v_tc - v_tc_inf) * dec_tc, -90.0, -35.0)
    v_re_n = jnp.clip(v_re_inf + (state.v_re - v_re_inf) * dec_re, -90.0, -35.0)
    h_t_n = jnp.clip(h_t_inf + (state.h_t - h_t_inf) * dec_ht, 0.0, 1.0)
    h_h_n = jnp.clip(h_h_inf + (state.h_h - h_h_inf) * dec_hh, 0.0, 1.0)
    s_ga_n = jnp.clip(state.s_gabaa_re * dec_ga + (1.0 - dec_ga) * r_re * 1.4, 0.0, 2.5)

    tc_rate_hz = r_tc * 35.0
    re_rate_hz = r_re * 40.0
    i_tc_to_ctx = jnp.float32(cfg.g_tc_ctx) * (r_tc - 0.15) * 8.0

    next_state = ThalamocorticalState(
        v_tc=v_tc_n,
        v_re=v_re_n,
        h_t=h_t_n,
        h_h=h_h_n,
        s_gabaa_re=s_ga_n,
    )
    return next_state, {
        "i_tc_to_ctx": i_tc_to_ctx,
        "tc_rate_hz": tc_rate_hz,
        "re_rate_hz": re_rate_hz,
        "s_gabaa_re": s_ga_n,
    }
