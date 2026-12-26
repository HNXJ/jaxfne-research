"""Unified 4-timescale Hebbian/HDP cascade + cortical microcircuit dynamics.

Provides:
1. ``register_jdna_learn_hdp_rule()``: registers a genuine ``HDPRuleDescriptor``
   on ``jaxfne==0.5.19`` (``jaxfne.hdp_rule``) demonstrating native integration
   with vector per-neuron ``H`` and multi-timescale ``aux`` cascade coordinates.
2. Fast JAX-jittable cortical microcircuit step (``run_cortical_step``) sharing
   exact ``state_dim`` across:
   - ``mode="spiking"`` (``N_ctx``): discrete spiking E-PV (gamma ~45 Hz) +
     L5/6-SST (alpha/beta ~16 Hz) loops with strictly causal spike-timing STDP
     traces (``tau_STDP = 18 ms``) — ZERO hand-coded ``lr = lr_0 * gamma_power``.
   - ``mode="rate"`` (``B3``): smooth rate-only multi-timescale PR cortex.
   - ``mode="spiking_scrambled"`` (``N_ctx_no_osc``): phase-scrambled spiking
     control preserving mean firing rate while disrupting gamma phase coincidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .codec import JDNAGenome

HDP_RULE_NAME = "jdna_learn_cascade_v1"


def register_jdna_learn_hdp_rule() -> str:
    """Register ``jdna_learn_cascade_v1`` on native ``jaxfne.hdp_rule`` (idempotent)."""
    from jaxfne.hdp_rule import (
        HDPRuleContext,
        HDPRuleDescriptor,
        HDPRuleUpdate,
        list_registered_hdp_rules,
        register_hdp_rule,
    )

    if HDP_RULE_NAME in list_registered_hdp_rules():
        return HDP_RULE_NAME

    def _step(ctx: HDPRuleContext) -> HDPRuleUpdate:
        p = ctx.rule_params
        dt = ctx.dt
        # H[:, 0]: slow rate EMA, H[:, 1]: ionic gain scale, H[:, 2]: neuromodulator level,
        # H[:, 3]: consolidation anchor (O(N) per-neuron state).
        r_ema = ctx.H[:, 0]
        h_gain = ctx.H[:, 1]
        nm = ctx.H[:, 2]
        z_slow = ctx.H[:, 3]

        tau_h = jnp.asarray(p["tau_homeo_ms"], dtype=ctx.H.dtype)
        tau_nm = jnp.asarray(p["tau_nm_ms"], dtype=ctx.H.dtype)
        tau_slow = jnp.asarray(p["tau_consol_ms"], dtype=ctx.H.dtype)
        r_target = jnp.asarray(p["r_target"], dtype=ctx.H.dtype)
        eta_h = jnp.asarray(p["eta_homeo"], dtype=ctx.H.dtype)

        sp = ctx.spikes.astype(ctx.H.dtype)
        # dt is in ms: sp/(dt*1e-3) is instantaneous Hz; tau_h is in ms.
        d_r = (sp / jnp.maximum(dt * 1e-3, 1e-6) - r_ema) / tau_h
        d_gain = eta_h * (r_target - r_ema) * h_gain / tau_h
        err = jnp.abs(r_ema - r_target)
        d_nm = (jnp.tanh(err / jnp.maximum(r_target, 1.0)) - nm) / tau_nm
        d_slow = (h_gain - z_slow) / tau_slow

        dH = jnp.stack([d_r, d_gain, d_nm, d_slow], axis=-1)
        # aux is per_neuron (n_neurons, 3): [pre_trace, post_trace, elig]
        tau_stdp = jnp.asarray(p["tau_stdp_ms"], dtype=ctx.aux.dtype)
        tau_elig = jnp.asarray(p["tau_elig_ms"], dtype=ctx.aux.dtype)
        pre_tr = ctx.aux[:, 0]
        post_tr = ctx.aux[:, 1]
        elig = ctx.aux[:, 2]
        d_pre = -pre_tr / tau_stdp + sp / jnp.maximum(dt, 1e-6)
        d_post = -post_tr / tau_stdp + sp / jnp.maximum(dt, 1e-6)
        d_elig = -elig / tau_elig + nm * (pre_tr * sp - post_tr * sp) / jnp.maximum(dt, 1e-6)
        d_aux = jnp.stack([d_pre, d_post, d_elig], axis=-1)
        return HDPRuleUpdate(dH=dH, d_aux=d_aux, d_theta={})

    desc = HDPRuleDescriptor(
        name=HDP_RULE_NAME,
        h_coords=("r_ema", "h_gain", "nm", "z_slow"),
        h_shape=(4,),
        theta_targets=(),
        aux_coords=("pre_trace", "post_trace", "elig"),
        aux_layout="per_neuron",
        scope="node",
        h_bounds=(0.0, 100.0),
        default_params={
            "tau_homeo_ms": 20000.0,
            "tau_nm_ms": 200.0,
            "tau_consol_ms": 120000.0,
            "tau_stdp_ms": 18.0,
            "tau_elig_ms": 1500.0,
            "r_target": 12.0,
            "eta_homeo": 0.05,
        },
    )
    register_hdp_rule(desc, _step)
    return HDP_RULE_NAME


@dataclass(frozen=True)
class CorticalRunConfig:
    """Configuration for matched-state_dim cortical microcircuit runs."""

    mode: str = "spiking"           # "spiking" | "rate" | "spiking_scrambled" | "spiking_ctc" | "spiking_ctc_scrambled" | "spiking_ctc_delayed" | "spiking_ctc_delayed_scrambled"
    n_substeps: int = 20            # K substeps (dt = 1 ms each) = exact 1 cycle of period 20 ms
    dt_ms: float = 1.0
    n_pops: int = 8                 # matched latent cortical channels (matches rank_r)
    n_in: int = 8
    n_out: int = 4
    enable_stp: bool = True
    enable_homeostasis: bool = True
    enable_cascade: bool = True
    enable_pr_feedback: bool = True
    # Stage 1B opt-in mechanistic upgrades (defaults preserve exact Stage 1A v1 behavior).
    fast_homeo_alpha: float = 0.15
    pr_silence_thresh: float = 0.04
    pr_silence_slope: float = 10.0
    enable_reinstatement: bool = False
    # Stage 2C causal axonal delay (in ms/substeps, clamped to ring buffer [0, 5]) for scalar-pop CTC.
    ctc_delay_steps: int = 2
    # Learning / plasticity rates (shared across arms for clean comparisons)
    lr_fast: float = 0.08
    lr_consol: float = 0.015
    homeo_rate: float = 0.14
    stp_u: float = 0.18
    stp_tau_rec_ms: float = 150.0
    tau_stdp_ms: float = 18.0
    kappa_12: float = 0.08          # nonnegative cascade coupling (>= 0)
    kappa_23: float = 0.04          # nonnegative cascade coupling (>= 0)
    lambda_fast: float = 0.965
    lambda_slow: float = 0.996


class CorticalState(NamedTuple):
    """Exact O(N) + O(N*r) dynamic state carried across task steps."""

    # Fast membrane/synaptic variables (E-PV gamma & L5/6-SST alpha/beta loops)
    v_e: jnp.ndarray            # (P,)
    v_pv: jnp.ndarray           # (P,)
    v_sst: jnp.ndarray          # (P,)
    g_ampa: jnp.ndarray         # (P,)
    g_gaba: jnp.ndarray         # (P,)
    g_nmda: jnp.ndarray         # (P,)
    g_gabab: jnp.ndarray        # (P,)
    # STDP spike traces (strictly causal, tau = 18 ms)
    tr_pre: jnp.ndarray         # (n_in,)
    tr_post: jnp.ndarray        # (P,)
    # Level 1: STP/STD vesicle resource x in [0.1, 1.0]
    stp_x: jnp.ndarray          # (n_in,)
    # Level 2: fast Hebbian / DeltaNet-like binding matrix
    w_fast: jnp.ndarray         # (n_out, n_in)
    # Level 3: O(N) per-neuron ionic/receptor homeostasis (gain & bias)
    h_gain: jnp.ndarray         # (n_in,)
    h_norm: jnp.ndarray         # scalar running input RMS estimate
    r_ema: jnp.ndarray          # (P,)
    # Level 4: Benna-Fusi coupled consolidation cascade (z1 <-> z2 <-> z3)
    z_mid: jnp.ndarray          # (n_out, n_in)
    z_slow: jnp.ndarray         # (n_out, n_in)
    # Predictive Routing top-down prediction of input (cancels predictable input)
    x_pred: jnp.ndarray         # (n_in,)
    # Stage 1B local alignment-gated reinstatement gain for slow anchor z_slow
    g_slow: jnp.ndarray         # scalar in [0.0, 1.0]
    # Stage 2B strictly causal endogenous CTC trackers
    phi_ema: jnp.ndarray        # (P,) running EMA of (v_e - 1.2 * g_gaba)
    ctc_mult_ema: jnp.ndarray   # scalar running EMA of realized CTC multiplier
    # Stage 2C strictly causal delayed scalar-population axonal CTC trackers
    exc_ring: jnp.ndarray       # (6,) ring buffer of past scalar population excitability
    exc_pop_ema: jnp.ndarray    # scalar running EMA of delayed scalar excitability
    ctc_pop_mult_ema: jnp.ndarray  # scalar running EMA of scalar population CTC multiplier
    # Accumulators / RNG
    rng: jnp.ndarray


def init_cortical_state(
    cfg: CorticalRunConfig,
    seed: int = 12018,
) -> CorticalState:
    p = cfg.n_pops
    return CorticalState(
        v_e=jnp.zeros((p,), dtype=jnp.float32),
        v_pv=jnp.zeros((p,), dtype=jnp.float32),
        v_sst=jnp.zeros((p,), dtype=jnp.float32),
        g_ampa=jnp.zeros((p,), dtype=jnp.float32),
        g_gaba=jnp.zeros((p,), dtype=jnp.float32),
        g_nmda=jnp.zeros((p,), dtype=jnp.float32),
        g_gabab=jnp.zeros((p,), dtype=jnp.float32),
        tr_pre=jnp.zeros((cfg.n_in,), dtype=jnp.float32),
        tr_post=jnp.zeros((p,), dtype=jnp.float32),
        stp_x=jnp.ones((cfg.n_in,), dtype=jnp.float32),
        w_fast=jnp.zeros((cfg.n_out, cfg.n_in), dtype=jnp.float32),
        h_gain=jnp.ones((cfg.n_in,), dtype=jnp.float32),
        h_norm=jnp.asarray(1.0, dtype=jnp.float32),
        r_ema=jnp.full((p,), 0.08, dtype=jnp.float32),
        z_mid=jnp.zeros((cfg.n_out, cfg.n_in), dtype=jnp.float32),
        z_slow=jnp.zeros((cfg.n_out, cfg.n_in), dtype=jnp.float32),
        x_pred=jnp.zeros((cfg.n_in,), dtype=jnp.float32),
        g_slow=jnp.asarray(1.0, dtype=jnp.float32),
        phi_ema=jnp.zeros((p,), dtype=jnp.float32),
        ctc_mult_ema=jnp.asarray(1.0, dtype=jnp.float32),
        exc_ring=jnp.zeros((6,), dtype=jnp.float32),
        exc_pop_ema=jnp.asarray(0.0, dtype=jnp.float32),
        ctc_pop_mult_ema=jnp.asarray(1.0, dtype=jnp.float32),
        rng=jax.random.PRNGKey(int(seed)),
    )


def _step_subcircuit(
    carry: tuple[CorticalState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    sub_idx: jnp.ndarray,
    cfg: CorticalRunConfig,
) -> tuple[tuple[CorticalState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """Advance cortical microcircuit by one 1 ms substep.

    Generates genuine E-PV gamma (~40-60 Hz) and L5/6-SST alpha/beta (~12-20 Hz)
    dynamics without any hand-coded ``lr = lr_0 * gamma_power`` gating.
    """
    st, x_res, err_norm, sp_e_acc, sp_coinc_acc, sp_in_acc = carry
    dt = cfg.dt_ms
    rng, k_in, k_e, k_scr = jax.random.split(st.rng, 4)

    # Map residual input drive to excitatory population drive (L4/L2/3).
    in_mag = jnp.abs(x_res[: cfg.n_pops])
    # Predictive Routing gain: high on unpredicted residual, quiet on predicted input.
    drive_e = 0.24 + 1.45 * err_norm * (0.4 + in_mag)
    # Slow top-down alpha/beta inhibitory cancellation onto superficial E
    fb_inh = 0.65 * st.g_gabab if cfg.enable_pr_feedback else jnp.zeros_like(st.g_gabab)

    # Conductance decays (AMPA 5 ms, GABA_A 6 ms, NMDA 80 ms, GABA_B/SST 35 ms)
    a_ampa = jnp.exp(-dt / 5.0)
    a_gaba = jnp.exp(-dt / 6.0)
    a_nmda = jnp.exp(-dt / 80.0)
    a_gabab = jnp.exp(-dt / 35.0)
    a_stdp = jnp.exp(-dt / cfg.tau_stdp_ms)

    # Fast LIF-like membrane updates (E: tau=10 ms, PV: tau=6 ms, SST: tau=18 ms)
    dv_e = (-st.v_e + drive_e + 0.55 * st.g_ampa - 1.35 * st.g_gaba - fb_inh) * (dt / 10.0)
    dv_pv = (-st.v_pv + 1.35 * st.g_ampa - 0.20 * st.g_gaba) * (dt / 6.0)
    dv_sst = (-st.v_sst + 0.85 * st.g_nmda - 0.15 * st.g_gabab) * (dt / 18.0)

    v_e = st.v_e + dv_e
    v_pv = st.v_pv + dv_pv
    v_sst = st.v_sst + dv_sst

    if cfg.mode == "rate":
        # Continuous smooth rate-only core (no discrete spikes or oscillatory phase locking).
        r_e = jax.nn.sigmoid(4.0 * (v_e - 0.55)) * 0.22
        r_pv = jax.nn.sigmoid(4.0 * (v_pv - 0.45)) * 0.28
        r_sst = jax.nn.sigmoid(3.5 * (v_sst - 0.45)) * 0.18
        sp_e = r_e
        sp_pv = r_pv
        sp_sst = r_sst
        # Continuous rate input activity (no phase coincidence)
        sp_in = jax.nn.sigmoid(3.0 * (in_mag - 0.2)) * 0.18
        v_e = jnp.clip(v_e, -1.0, 2.0)
        v_pv = jnp.clip(v_pv, -1.0, 2.0)
        v_sst = jnp.clip(v_sst, -1.0, 2.0)
    else:
        # Discrete spiking E, PV, SST populations with stochastic threshold noise.
        noise_e = 0.08 * jax.random.normal(k_e, v_e.shape)
        sp_e = (v_e + noise_e >= 0.72).astype(jnp.float32)
        sp_pv = (v_pv >= 0.52).astype(jnp.float32)
        sp_sst = (v_sst >= 0.58).astype(jnp.float32)

        v_e = jnp.where(sp_e > 0.0, 0.0, v_e)
        v_pv = jnp.where(sp_pv > 0.0, 0.0, v_pv)
        v_sst = jnp.where(sp_sst > 0.0, 0.0, v_sst)

        # Input spike train:
        # - spiking_ctc: strictly causal endogenous excitability trough (Fries CTC)
        # - spiking_ctc_scrambled: uniform timing at baseline p_in_base (matched to mean(ctc_norm)=1)
        # - spiking_scrambled: uniform timing at unit multiplier (Stage 1/2 baseline)
        # - spiking: open-loop period-20 cosine (Stage 1/2 baseline)
        p_in_base = jnp.clip(0.06 + 0.26 * in_mag, 0.02, 0.45)
        exc_sig = st.v_e - 1.2 * st.g_gaba
        phi_ema_next = 0.92 * st.phi_ema + 0.08 * exc_sig
        # Zero-mean centered modulation around 1.0 using strictly causal running exc EMA.
        ctc_raw = 1.0 + 0.70 * jnp.tanh(3.0 * (exc_sig - st.phi_ema))
        ctc_mult = jnp.clip(ctc_raw, 0.35, 1.65)
        ctc_mult_ema_next = 0.96 * st.ctc_mult_ema + 0.04 * jnp.mean(ctc_mult)

        # Stage 2C: scalar population excitability pushed through causal delay ring buffer.
        e_pop = jnp.mean(exc_sig)
        exc_ring_next = jnp.roll(st.exc_ring, 1).at[0].set(e_pop)
        delay_idx = int(max(0, min(5, cfg.ctc_delay_steps)))
        e_del = exc_ring_next[delay_idx]
        exc_pop_ema_next = 0.92 * st.exc_pop_ema + 0.08 * e_del
        ctc_pop_raw = 1.0 + 0.70 * jnp.tanh(3.0 * (e_del - st.exc_pop_ema))
        ctc_pop_mult = jnp.clip(ctc_pop_raw, 0.35, 1.65)
        ctc_pop_mult_ema_next = 0.96 * st.ctc_pop_mult_ema + 0.04 * ctc_pop_mult

        if cfg.mode == "spiking_scrambled":
            sp_in = (jax.random.uniform(k_scr, p_in_base.shape) < p_in_base).astype(jnp.float32)
        elif cfg.mode == "spiking_ctc":
            # Re-normalize instantaneous vector mean to 1.0 so realized rate matches p_in_base EXACTLY.
            ctc_norm = ctc_mult / jnp.maximum(jnp.mean(ctc_mult), 0.25)
            p_in = jnp.clip(p_in_base * ctc_norm, 0.0, 0.90)
            sp_in = (jax.random.uniform(k_in, p_in.shape) < p_in).astype(jnp.float32)
        elif cfg.mode == "spiking_ctc_scrambled":
            p_in = jnp.clip(p_in_base, 0.0, 0.90)
            sp_in = (jax.random.uniform(k_scr, p_in.shape) < p_in).astype(jnp.float32)
        elif cfg.mode == "spiking_ctc_delayed":
            # Scalar population multiplier normalized by causal running mean (zero channel covariance).
            ctc_pop_norm = ctc_pop_mult / jnp.maximum(st.ctc_pop_mult_ema, 0.25)
            p_in = jnp.clip(p_in_base * ctc_pop_norm, 0.0, 0.90)
            sp_in = (jax.random.uniform(k_in, p_in.shape) < p_in).astype(jnp.float32)
        elif cfg.mode == "spiking_ctc_delayed_scrambled":
            # Uniform-timing control at baseline p_in_base (matched to time-mean of ctc_pop_norm == 1).
            p_in = jnp.clip(p_in_base, 0.0, 0.90)
            sp_in = (jax.random.uniform(k_scr, p_in.shape) < p_in).astype(jnp.float32)
        else:
            # Coherent input spike arrival aligned to early-cycle E excitability (exact period 20 ms).
            phase_mod = 0.5 + 0.5 * jnp.cos(2.0 * jnp.pi * (sub_idx.astype(jnp.float32) / 20.0))
            p_in = jnp.clip(p_in_base * (0.4 + 1.2 * phase_mod), 0.0, 0.85)
            sp_in = (jax.random.uniform(k_in, p_in.shape) < p_in).astype(jnp.float32)

    if cfg.mode == "rate":
        phi_ema_next = st.phi_ema
        ctc_mult_ema_next = st.ctc_mult_ema
        exc_ring_next = st.exc_ring
        exc_pop_ema_next = st.exc_pop_ema
        ctc_pop_mult_ema_next = st.ctc_pop_mult_ema

    g_ampa = a_ampa * st.g_ampa + sp_e + 0.35 * sp_in
    g_gaba = a_gaba * st.g_gaba + sp_pv
    g_nmda = a_nmda * st.g_nmda + 0.35 * sp_e
    g_gabab = a_gabab * st.g_gabab + sp_sst

    # Strictly causal STDP traces (pre arrives before post inside tau_STDP = 18 ms window).
    tr_pre = a_stdp * st.tr_pre + sp_in
    tr_post = a_stdp * st.tr_post + sp_e
    # Measured coincidence integral (emergent, never multiplied into lr artificially!)
    coinc = jnp.mean(tr_pre * sp_e)

    next_st = st._replace(
        v_e=v_e,
        v_pv=v_pv,
        v_sst=v_sst,
        g_ampa=g_ampa,
        g_gaba=g_gaba,
        g_nmda=g_nmda,
        g_gabab=g_gabab,
        tr_pre=tr_pre,
        tr_post=tr_post,
        phi_ema=phi_ema_next,
        ctc_mult_ema=ctc_mult_ema_next,
        exc_ring=exc_ring_next,
        exc_pop_ema=exc_pop_ema_next,
        ctc_pop_mult_ema=ctc_pop_mult_ema_next,
        rng=rng,
    )
    return (
        next_st,
        x_res,
        err_norm,
        sp_e_acc + jnp.mean(sp_e),
        sp_coinc_acc + coinc,
        sp_in_acc + jnp.mean(sp_in),
    ), jnp.mean(sp_e)


def run_cortical_step(
    state: CorticalState,
    x_t: jnp.ndarray,
    y_err_t: jnp.ndarray,
    cfg: CorticalRunConfig,
) -> tuple[CorticalState, dict[str, jnp.ndarray]]:
    """Run one task step: K cortical substeps + 4-timescale HDP/Hebbian update.

    Parameters
    ----------
    state : CorticalState
    x_t : jnp.ndarray, shape (n_in,)
        Host input activation vector tapped from model M.
    y_err_t : jnp.ndarray, shape (n_out,)
        Self-supervised / task residual error (target - current prediction),
        used locally as the 3rd-factor neuromodulatory teaching signal (zero
        backprop through M).
    cfg : CorticalRunConfig
    """
    # --- Level 3: O(N) Ionic/Receptor Homeostasis (input gain stabilization) ---
    rms_inst = jnp.sqrt(jnp.mean(x_t * x_t) + 1e-8)
    if cfg.enable_homeostasis:
        h_a = cfg.fast_homeo_alpha
        h_norm_next = (1.0 - h_a) * state.h_norm + h_a * rms_inst
        # Adaptive homeostatic scaling keeps effective drive near unit norm even under 4x shock.
        x_scaled = x_t / jnp.maximum(h_norm_next, 0.35)
        target_gain = jnp.clip(1.0 / jnp.maximum(h_norm_next, 0.35), 0.15, 2.5)
        h_gain_next = (1.0 - cfg.homeo_rate) * state.h_gain + cfg.homeo_rate * target_gain
    else:
        h_norm_next = state.h_norm
        x_scaled = x_t
        h_gain_next = state.h_gain

    # --- Predictive Routing residual (top-down prediction cancels predictable input) ---
    x_res = (x_scaled - state.x_pred) if cfg.enable_pr_feedback else x_scaled
    err_norm = jnp.tanh(jnp.sqrt(jnp.mean(y_err_t * y_err_t) + 1e-8))
    x_res_norm = jnp.tanh(jnp.sqrt(jnp.mean(x_res * x_res) + 1e-8))
    # Surprise drives cortical excitability & Area 1 residual routing.
    surprise = jnp.maximum(err_norm, 0.35 * x_res_norm)

    # --- Run K cortical microcircuit substeps (E-PV gamma & L5/6-SST alpha/beta) ---
    init_carry = (
        state,
        x_res,
        surprise,
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
    )
    (st_end, _, _, sp_e_acc, sp_coinc_acc, sp_in_acc), sp_e_trace = jax.lax.scan(
        lambda c, idx: _step_subcircuit(c, idx, cfg),
        init_carry,
        jnp.arange(cfg.n_substeps, dtype=jnp.int32),
    )

    mean_sp_e = sp_e_acc / float(cfg.n_substeps)
    mean_coinc = sp_coinc_acc / float(cfg.n_substeps)
    mean_sp_in = sp_in_acc / float(cfg.n_substeps)
    # Gamma-band synchrony index (variance/mean Fano-like temporal modulation of E spikes)
    sync_idx = jnp.std(sp_e_trace) / (mean_sp_e + 1e-4)

    # --- Level 1: STP/STD vesicle depletion (habituation to predictable inputs) ---
    if cfg.enable_stp:
        rec = (1.0 - st_end.stp_x) * (cfg.n_substeps * cfg.dt_ms / cfg.stp_tau_rec_ms)
        depl = cfg.stp_u * st_end.stp_x * jnp.clip(jnp.abs(x_scaled), 0.0, 2.0)
        stp_x_next = jnp.clip(st_end.stp_x + rec - depl, 0.25, 1.0)
    else:
        stp_x_next = st_end.stp_x

    # --- Level 2: Causal Hebbian/DeltaNet plasticity (gated by natural STDP coincidence) ---
    # Key non-circularity: plasticity magnitude uses actual causal spike-timing trace
    # coincidence (tr_pre * sp_e), NEVER a hand-coded `lr * gamma_power` scalar.
    if cfg.mode == "rate":
        plastic_gate = 0.72
    else:
        # Normalized causal eligibility gain derived purely from realized STDP trace overlap.
        plastic_gate = jnp.clip(0.30 + 2.80 * mean_coinc, 0.20, 1.35)

    # Effective presynaptic trace after STP and homeostatic scaling.
    x_eff = x_scaled * (0.65 + 0.35 * stp_x_next)
    x_norm2 = jnp.sum(x_eff * x_eff) + 0.25

    # y_err_t is already the local residual (y_target - y_hat); no backprop through M.
    delta_pred = y_err_t
    # Surprise-gated Hebbian/delta update (with soft predictive-silence threshold)
    active_write = (
        jax.nn.sigmoid(cfg.pr_silence_slope * (surprise - cfg.pr_silence_thresh))
        if cfg.enable_pr_feedback
        else jnp.asarray(1.0, dtype=jnp.float32)
    )
    dw = (cfg.lr_fast * plastic_gate * active_write / x_norm2) * jnp.outer(delta_pred, x_eff)

    # --- Level 4: Benna-Fusi coupled cascade (kappa >= 0, zero boundary fluxes) ---
    if cfg.enable_cascade:
        w_fast_next = cfg.lambda_fast * (st_end.w_fast + dw) + cfg.kappa_12 * (st_end.z_mid - st_end.w_fast)
        z_mid_next = (
            st_end.z_mid
            + cfg.kappa_12 * (st_end.w_fast - st_end.z_mid)
            + cfg.kappa_23 * (st_end.z_slow - st_end.z_mid)
        )
        if cfg.enable_reinstatement:
            # Stability-gated consolidation: protect slow anchor during sudden high-surprise shifts,
            # consolidate steadily during low-error stretches (purely local surprise signal).
            stab_gate = jnp.clip(1.0 - 1.4 * err_norm, 0.0, 1.0)
            z_slow_next = (
                (1.0 - cfg.lr_consol * stab_gate) * st_end.z_slow
                + cfg.lr_consol * stab_gate * (st_end.w_fast + dw)
                + cfg.kappa_23 * stab_gate * (st_end.z_mid - st_end.z_slow)
            )
            # Local alignment-gated reinstatement: compare incoming Hebbian dw with z_slow
            # (zero condition labels, zero oracle, zero backprop).
            dw_n = jnp.sqrt(jnp.sum(dw * dw) + 1e-8)
            zs_n = jnp.sqrt(jnp.sum(st_end.z_slow * st_end.z_slow) + 1e-8)
            align = jnp.sum(dw * st_end.z_slow) / (dw_n * zs_n)
            target_g = jax.nn.sigmoid(5.0 * (align - 0.02))
            g_slow_next = jnp.where(
                zs_n > 0.05,
                0.70 * st_end.g_slow + 0.30 * target_g,
                st_end.g_slow,
            )
        else:
            # Stage 1A v1 behavior preserved verbatim when enable_reinstatement=False.
            z_slow_next = (
                cfg.lambda_slow * st_end.z_slow
                + cfg.kappa_23 * (st_end.z_mid - st_end.z_slow)
                + cfg.lr_consol * dw
            )
            g_slow_next = st_end.g_slow
    else:
        w_fast_next = cfg.lambda_fast * (st_end.w_fast + dw)
        z_mid_next = st_end.z_mid
        z_slow_next = st_end.z_slow
        g_slow_next = st_end.g_slow

    # Bounded parameter-modulation envelope (protects small-gain stability under shock)
    w_fast_next = jnp.clip(w_fast_next, -3.5, 3.5)
    z_mid_next = jnp.clip(z_mid_next, -3.5, 3.5)
    z_slow_next = jnp.clip(z_slow_next, -3.5, 3.5)

    # Update top-down Predictive Routing input predictor (slow EMA)
    x_pred_next = 0.80 * st_end.x_pred + 0.20 * x_scaled
    r_ema_next = 0.90 * st_end.r_ema + 0.10 * mean_sp_e

    final_st = st_end._replace(
        stp_x=stp_x_next,
        w_fast=w_fast_next,
        h_gain=h_gain_next,
        h_norm=h_norm_next,
        r_ema=r_ema_next,
        z_mid=z_mid_next,
        z_slow=z_slow_next,
        x_pred=x_pred_next,
        g_slow=g_slow_next,
    )
    eff_slow = (g_slow_next * z_slow_next) if (cfg.enable_cascade and cfg.enable_reinstatement) else (z_slow_next if cfg.enable_cascade else 0.0)
    diag = {
        "mean_sp_e": mean_sp_e,
        "mean_sp_in": mean_sp_in,
        "stdp_coinc": mean_coinc,
        "sync_idx": sync_idx,
        "plastic_gate": jnp.asarray(plastic_gate, dtype=jnp.float32),
        "surprise": surprise,
        "active_write": jnp.asarray(active_write, dtype=jnp.float32),
        "h_norm": h_norm_next,
        "g_slow": g_slow_next,
        "w_eff": w_fast_next + eff_slow,
    }
    return final_st, diag
