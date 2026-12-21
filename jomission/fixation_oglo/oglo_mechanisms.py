"""Competing negative-PE gating mechanisms for Fixation-OGLO Stage 0 blind screen.

Four arms sharing the exact frozen B8_A weights, conductances, C3 cascade, and
err_pfc_gain=0.70 (only the negative-PE gate differs):
  - M0_Frozen_B8A:        sensory-gated PE (Sensory-Gating Paradox hypothesis)
  - M1_Ungated_NegPE:     ungated neg-PE whenever sum(pred) > 0.05 (Blank-Delay FA hypothesis)
  - M2_EntrainedOsc_Gate: Theorem-3 entrained 2D damped-oscillator phase gate (no external clock)
  - M3_CascadeRatio_Gate: non-oscillatory (z1, z2) cascade-ratio phase gate

Zero-shortcut invariants across ALL arms:
  - ``use_is_stim_flag = False``: h(z2), pred_ab, and gating run identically on all 9 slots
    (fx, p1, d1, p2, d2, p3, d3, p4, d4).
  - Continuous state across slots and ITI decay (zero trial-boundary resets).
  - ``v4_direct_bypass = 0.0``, ``zero_u_ab_oracle_in_pfc = True``, ``k_v = 0.0``.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from jomission.fixation_boat.glo_cascade import (
    C3_ALPHA,
    C3_BETA,
    C3_GATE,
    C3_SIGMA,
    C3_TAU1_NP,
    C3_TAU2_NP,
    C3_THETA_NP,
)
from jomission.fixation_boat.glo_full288 import HALF_L, N_E, N_L, N_PV, N_TOT, N_TRACE
from jomission.fixation_boat.glo_replication_eval import AREAS, area_group_indices
from jomission.fixation_boat.glo_stats import seed_inference
from jomission.fixation_oglo.oglo_paradigm import (
    OMIT_CODE_INTACT,
    OMIT_CODE_P2,
    OMIT_CODE_P3,
    OMIT_CODE_P4,
    generate_oglo_12cond_block,
    validate_oglo_dev_seeds,
)

OGLO_STAGE0_ARMS: tuple[str, ...] = (
    "M0_Frozen_B8A",
    "M1_Ungated_NegPE",
    "M2_EntrainedOsc_Gate",
    "M3_CascadeRatio_Gate",
)

# Fixed Stage 0 hyperparameters (sealed in SPEC_FIXATION_OGLO_STAGE0_1_BLIND_OMISSION_V1.md).
PRED_SUM_TH: float = 0.05
M2_OMEGA: float = 2.0 * math.pi / 1.0  # 1.0 s SOA (0.50 s slot + 0.50 s delay)
M2_TAU_OSC: float = 1.6
M2_DRIVE_GAIN: float = 1.0
M2_AMP_TH: float = 0.05
M2_COS_TH: float = 0.35
M2_NEG_GAIN: float = 1.0
M3_Z2_TH: float = 0.08
M3_RHO_TH: float = 0.70
M3_NEG_GAIN: float = 1.0

# 9-slot indices: (fx=0, p1=1, d1=2, p2=3, d2=4, p3=5, d3=6, p4=7, d4=8)
SLOT_NAMES: tuple[str, ...] = ("fx", "p1", "d1", "p2", "d2", "p3", "d3", "p4", "d4")
SLOT_FX, SLOT_P1, SLOT_D1, SLOT_P2, SLOT_D2, SLOT_P3, SLOT_D3, SLOT_P4, SLOT_D4 = range(9)


def exact_damped_osc_step_np(
    x: np.ndarray | float,
    y: np.ndarray | float,
    drive: np.ndarray | float,
    dt_s: float,
    omega: float = M2_OMEGA,
    tau_osc: float = M2_TAU_OSC,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form matrix-exponential step for 2D damped linear oscillator.

    Integrates ``dz/dt = (-gamma + i*omega) * z + drive`` with ``gamma = 1/tau_osc``
    and ``z = x + i*y`` under constant ``drive`` over ``[0, dt_s]``.
    """
    z = np.asarray(x, dtype=np.float64) + 1j * np.asarray(y, dtype=np.float64)
    d = np.asarray(drive, dtype=np.float64)
    lam = complex(-1.0 / float(tau_osc), float(omega))
    rot = np.exp(lam * float(dt_s))
    if abs(lam) < 1e-12:
        z_next = z + d * float(dt_s)
    else:
        z_next = rot * z + ((rot - 1.0) / lam) * d
    return np.asarray(np.real(z_next), dtype=np.float64), np.asarray(np.imag(z_next), dtype=np.float64)


def _lamina_indices(area: str, lamina: str) -> np.ndarray:
    """Return global neuron indices for excitatory neurons in ``S``, ``M``, ``D``, or ``XG``."""
    base = {"V1": 0, "V4": 96, "PFC": 192}[area]
    if lamina == "S":
        return np.arange(base, base + N_L, dtype=np.int32)
    if lamina == "M":
        return np.arange(base + N_L, base + 2 * N_L, dtype=np.int32)
    if lamina == "D":
        return np.arange(base + 2 * N_L, base + 3 * N_L, dtype=np.int32)
    if lamina == "XG":
        return np.concatenate([
            np.arange(base, base + N_L, dtype=np.int32),
            np.arange(base + 2 * N_L, base + 3 * N_L, dtype=np.int32),
        ])
    raise ValueError(f"Unknown lamina: {lamina!r}")


def run_oglo_analytical_screen(dt_s: float = 0.002) -> dict[str, Any]:
    """Fast pure-NumPy analytical screen of M0..M3 on synthetic 9-slot AAAX vs AAAB.

    Verifies the Sensory-Gating Paradox (M0), Blank-Delay False-Alarm Trap (M1),
    and phase-gate selectivity of M2 (entrained oscillator) vs M3 (cascade ratio)
    without running any spiking simulation.
    """
    t_p = int(round(0.50 / dt_s))
    n_slots = 9
    n_steps = n_slots * t_p
    gate_th = 0.08

    # Synthetic V4 evoked trajectory: 0 on fx/delays/omission, smooth rise to 0.50 on active p slots.
    def _make_v4_ev(omit_p4: bool) -> np.ndarray:
        ev = np.zeros(n_steps, dtype=np.float64)
        tau_r = 0.040
        active_slots = [SLOT_P1, SLOT_P2, SLOT_P3] + ([] if omit_p4 else [SLOT_P4])
        for sl in active_slots:
            s0 = sl * t_p
            t = np.arange(t_p, dtype=np.float64) * dt_s
            ev[s0 : s0 + t_p] = 0.50 * (1.0 - np.exp(-t / tau_r))
        return ev

    # Synthetic C3 mean (z1, z2) using exact two-stage exponential filter on active drive.
    t1 = float(np.mean(C3_TAU1_NP))
    t2 = float(np.mean(C3_TAU2_NP))
    a1, a2 = 1.0 / t1, 1.0 / t2
    e1, e2 = math.exp(-a1 * dt_s), math.exp(-a2 * dt_s)
    delta = (a2 - a1) * dt_s
    phi = 1.0 - 0.5 * delta if abs(delta) < 1e-6 else -math.expm1(-delta) / delta
    coef = float(C3_BETA) * dt_s * e1 * phi

    out: dict[str, Any] = {}
    for arm in OGLO_STAGE0_ARMS:
        ev = _make_v4_ev(omit_p4=True)
        z1, z2 = 0.0, 0.0
        ox, oy = 0.0, 0.0
        prev_ev = 0.0
        lam = complex(-1.0 / M2_TAU_OSC, M2_OMEGA)
        rot = np.exp(lam * dt_s)
        g_neg_hist = np.zeros(n_steps, dtype=np.float64)
        err_neg_hist = np.zeros(n_steps, dtype=np.float64)
        pred_val = 0.50  # Habituated prediction active on all slots (no is_stim flag)

        for t in range(n_steps):
            ev_t = ev[t]
            rv4_n = ev_t / (0.35 + 0.65 * ev_t) if ev_t > 0 else 0.0
            gate_pos = 1.0 if ev_t > gate_th else 0.0
            drv = rv4_n * gate_pos
            z1_inf = float(C3_ALPHA) * drv * t1
            z2_inf = float(C3_BETA) * t2 * z1_inf
            z1 = float(np.clip(z1_inf + (z1 - z1_inf) * e1, 0.0, 1.0))
            z2 = float(np.clip(z2_inf + (z2 - z2_inf) * e2 + coef * (z1 - z1_inf), 0.0, 1.0))
            # Free damped rotation + exact onset-integral kick
            z_c = rot * (ox + 1j * oy)
            d_on = max(0.0, ev_t - prev_ev)
            ox = float(np.real(z_c)) + M2_DRIVE_GAIN * d_on
            oy = float(np.imag(z_c))
            prev_ev = ev_t

            if arm == "M0_Frozen_B8A":
                g_neg = gate_pos
            elif arm == "M1_Ungated_NegPE":
                g_neg = 1.0 if pred_val > PRED_SUM_TH else 0.0
            elif arm == "M2_EntrainedOsc_Gate":
                amp = math.hypot(ox, oy)
                cos_p = ox / max(amp, 1e-6)
                g_neg = 1.0 if (pred_val > PRED_SUM_TH and amp > M2_AMP_TH and cos_p > M2_COS_TH) else 0.0
            elif arm == "M3_CascadeRatio_Gate":
                g_neg = 1.0 if (pred_val > PRED_SUM_TH and z2 > M3_Z2_TH and z1 < M3_RHO_TH * z2) else 0.0
            else:
                raise ValueError(f"Unknown arm: {arm}")

            g_neg_hist[t] = g_neg
            err_neg_hist[t] = g_neg * max(0.0, pred_val - rv4_n)

        slot_gate = {SLOT_NAMES[s]: float(np.mean(g_neg_hist[s * t_p : (s + 1) * t_p])) for s in range(n_slots)}
        slot_err = {SLOT_NAMES[s]: float(np.mean(err_neg_hist[s * t_p : (s + 1) * t_p])) for s in range(n_slots)}
        delay_gate = float(np.mean([slot_gate["d1"], slot_gate["d2"], slot_gate["d3"]]))
        omit_gate = slot_gate["p4"]
        out[arm] = {
            "slot_gate_neg": slot_gate,
            "slot_err_neg": slot_err,
            "delay_mean_gate_neg": delay_gate,
            "omit_p4_gate_neg": omit_gate,
            "selectivity_p4_minus_delay": float(omit_gate - delay_gate),
        }
    return out


def run_oglo_arm_full288(
    arm: str,
    seeds: list[int],
    w_dict: dict[str, Any],
    *,
    n_hab: int = 120,
    n_main: int = 120,
    n_ctrl_warmup: int = 120,
    n_ctrl: int = 120,
    slot_dur_s: float = 0.50,
    iti_s: float = 2.0,
) -> dict[str, Any]:
    """Run one Stage 0 arm on frozen B8_A across the canonical 12-condition OGLO paradigm."""
    if arm not in OGLO_STAGE0_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {OGLO_STAGE0_ARMS}")
    validate_oglo_dev_seeds(seeds)

    import jax
    import jax.numpy as jnp

    from run_fixation_glo_block5_screen import make_b5_init_state
    from run_fixation_glo_block8_screen import B8_A_R
    from run_fixation_glo_orig_mechanistic_full288_v1 import FROZEN_R

    t0 = time.perf_counter()
    S = len(seeds)
    dt_ms_val = 2.0
    t_p = int(round(slot_dur_s * 1000.0 / dt_ms_val))
    dt_ms = jnp.float32(dt_ms_val)
    dt_s = jnp.float32(dt_ms_val * 1e-3)
    dt_s_f = float(dt_ms_val * 1e-3)
    tau_m = jnp.float32(20.0)
    dec_ampa = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_pv = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_sst = jnp.exp(-dt_ms / jnp.float32(12.0))
    dec_nmda = jnp.exp(-dt_ms / jnp.float32(100.0))
    c_ampa = jnp.float32((1.0 - math.exp(-dt_ms_val / 5.0)) / (1.0 - math.exp(-1.0 / 5.0)))
    c_nmda = jnp.float32((1.0 - math.exp(-dt_ms_val / 100.0)) / (1.0 - math.exp(-1.0 / 100.0)))
    p_bg = jnp.float32(1.0 - math.exp(-dt_ms_val * 0.06))
    t_skip = min(30, max(5, t_p // 8))
    dec_v4_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    v4_rate_gain = jnp.float32(1.0 / (0.008 * float(dt_ms_val) * float(HALF_L)))
    v4_base = jnp.float32(FROZEN_R["v4_spont_base"])
    bg_j = jnp.float32(FROZEN_R["bg_jump"])
    ton_j = jnp.float32(FROZEN_R["tonic_mv"])
    ext_j = jnp.float32(FROZEN_R["ext_v1_m_gain"])
    err_g = jnp.float32(B8_A_R["err_pfc_gain"])  # 0.70
    nmda_g = jnp.float32(FROZEN_R["nmda_v4_gain"])
    pfc_inh_j = jnp.float32(FROZEN_R["pfc_inh_scale"])
    gate_th = jnp.float32(FROZEN_R["v4_gate_thresh"])
    u_ms_j = jnp.float32(FROZEN_R["ms_std_u"])
    tau_std_s = 0.65
    inv_tau_std = jnp.float32(1.0 / tau_std_s)
    iti_decay_std = jnp.float32(math.exp(-float(iti_s) / tau_std_s))

    # C3 cascade exact matrix-exponential coefficients
    c3_t1 = jnp.asarray(C3_TAU1_NP, dtype=jnp.float32)[None, :]
    c3_t2 = jnp.asarray(C3_TAU2_NP, dtype=jnp.float32)[None, :]
    c3_a1, c3_a2 = jnp.float32(1.0) / c3_t1, jnp.float32(1.0) / c3_t2
    c3_alpha, c3_beta = jnp.float32(C3_ALPHA), jnp.float32(C3_BETA)
    c3_theta = jnp.asarray(C3_THETA_NP, dtype=jnp.float32)[None, :]
    c3_sigma, c3_gate = jnp.float32(C3_SIGMA), jnp.float32(C3_GATE)

    def _phi(delta):
        small = jnp.abs(delta) < jnp.float32(1e-6)
        safe = jnp.where(small, jnp.float32(1.0), delta)
        return jnp.where(small, 1.0 - 0.5 * delta + (delta ** 2) / 6.0, -jnp.expm1(-safe) / safe)

    c3_e1_dt, c3_e2_dt = jnp.exp(-c3_a1 * dt_s), jnp.exp(-c3_a2 * dt_s)
    c3_coef_dt = c3_beta * dt_s * c3_e1_dt * _phi((c3_a2 - c3_a1) * dt_s)
    iti_j = jnp.float32(iti_s)
    c3_e1_iti, c3_e2_iti = jnp.exp(-c3_a1 * iti_j), jnp.exp(-c3_a2 * iti_j)
    c3_coef_iti = c3_beta * iti_j * c3_e1_iti * _phi((c3_a2 - c3_a1) * iti_j)

    # M2 entrained 2D damped oscillator exact rotation constants (dt and ITI)
    lam_dt = np.exp(complex(-1.0 / M2_TAU_OSC, M2_OMEGA) * dt_s_f)
    osc_c_dt = jnp.float32(np.real(lam_dt))
    osc_s_dt = jnp.float32(np.imag(lam_dt))
    lam_iti = np.exp(complex(-1.0 / M2_TAU_OSC, M2_OMEGA) * float(iti_s))
    osc_c_iti = jnp.float32(np.real(lam_iti))
    osc_s_iti = jnp.float32(np.imag(lam_iti))

    arm_id = OGLO_STAGE0_ARMS.index(arm)
    pred_sum_th = jnp.float32(PRED_SUM_TH)
    m2_drive_gain = jnp.float32(M2_DRIVE_GAIN)
    m2_amp_th = jnp.float32(M2_AMP_TH)
    m2_cos_th = jnp.float32(M2_COS_TH)
    m2_neg_gain = jnp.float32(M2_NEG_GAIN)
    m3_z2_th = jnp.float32(M3_Z2_TH)
    m3_rho_th = jnp.float32(M3_RHO_TH)
    m3_neg_gain = jnp.float32(M3_NEG_GAIN)

    # 9-slot geometry: fx(0), p1(1), d1(2), p2(3), d2(4), p3(5), d3(6), p4(7), d4(8)
    # NOTE: slot_is_stim only routes external sensory drive u_sl (never visible to gating/plasticity).
    n_slots = 9
    slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
    slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)

    # Token lookup table: 0=A -> [1, 0], 1=B -> [0, 1], 2=X (omission) -> [0, 0]
    drv_lut = jnp.array(
        [
            np.broadcast_to(np.array([1.0, 0.0], np.float32), (t_p, 2)),
            np.broadcast_to(np.array([0.0, 1.0], np.float32), (t_p, 2)),
            np.zeros((t_p, 2), dtype=np.float32),
        ],
        dtype=jnp.float32,
    )
    drv_d_b = jnp.zeros((t_p, S, 2), dtype=jnp.float32)

    def _area_step(v, ref, ga, gpv, gsst, gn, ext_m, ext_sd, nmda_sd, W_ee, W_epv, W_esst, W_pve, W_sste, k_bg, inh_scale, ms_scale_ab=None):
        bg = (jax.random.uniform(k_bg, shape=(S, N_TOT)) < p_bg).astype(jnp.float32)
        ga = ga * dec_ampa + bg_j * bg
        ga = ga.at[:, :N_L].add(ext_m)
        ga = ga.at[:, N_L:N_E].add(ext_sd)
        gn = gn * dec_nmda
        gn = gn.at[:, N_L:N_E].add(nmda_sd)
        gpv = gpv * dec_pv
        gsst = gsst * dec_sst
        act = ref == 0
        g_nmda_full = jnp.zeros_like(v).at[:, :N_E].set(gn)
        g_inh = jnp.zeros_like(v).at[:, :N_E].set(gpv + gsst)
        g_tot = jnp.float32(1.0) + ga + g_nmda_full + g_inh
        v_inf = (jnp.float32(-70.0) + ton_j + g_inh * jnp.float32(-80.0)) / g_tot
        v_next = v_inf + (v - v_inf) * jnp.exp(-g_tot * dt_ms / tau_m)
        v = jnp.where(act, v_next, jnp.float32(-65.0))
        sp = act & (v >= jnp.float32(-50.0))
        v = jnp.where(sp, jnp.float32(-65.0), v)
        ref = jnp.where(sp, 1, jnp.maximum(0, ref - 1))
        sp_e = sp[:, :N_E].astype(jnp.float32)
        sp_pv = sp[:, N_E : N_E + N_PV].astype(jnp.float32)
        sp_sst = sp[:, N_E + N_PV :].astype(jnp.float32)
        if ms_scale_ab is not None:
            sp_e_ms = jnp.concatenate([sp_e[:, :HALF_L] * ms_scale_ab[:, 0:1], sp_e[:, HALF_L:N_L] * ms_scale_ab[:, 1:2]], axis=1)
            ga = ga.at[:, :N_L].add(jnp.einsum("si,sij->sj", sp_e, W_ee[:, :, :N_L]))
            ga = ga.at[:, N_L : 2 * N_L].add(
                jnp.einsum("si,sij->sj", sp_e_ms, W_ee[:, :N_L, N_L : 2 * N_L])
                + jnp.einsum("si,sij->sj", sp_e[:, N_L:], W_ee[:, N_L:, N_L : 2 * N_L])
            )
            ga = ga.at[:, 2 * N_L : N_E].add(jnp.einsum("si,sij->sj", sp_e, W_ee[:, :, 2 * N_L :]))
        else:
            ga = ga.at[:, :N_E].add(jnp.einsum("si,sij->sj", sp_e, W_ee))
        ga = ga.at[:, N_E : N_E + N_PV].add(jnp.einsum("si,sij->sj", sp_e, W_epv))
        ga = ga.at[:, N_E + N_PV :].add(jnp.einsum("si,sij->sj", sp_e, W_esst))
        gpv = gpv + inh_scale * jnp.einsum("si,sij->sj", sp_pv, W_pve)
        gsst = gsst + inh_scale * jnp.einsum("si,sij->sj", sp_sst, W_sste)
        return v, ref, ga, gpv, gsst, gn, sp_e, sp_pv, sp_sst, sp.astype(jnp.float32)

    @jax.jit
    def _run_blk(init_state, W_p_init, osc_init, seq_idx, key_base):
        def _run_slot(state, osc_st, u_ab_slot, pred_ab, key_slot):
            def _step(carry, xs):
                (v1, r1, ga1, gpv1, gsst1, gn1, v4, r4, ga4, gpv4, gsst4, gn4, vp, rp, gap, gpvp, gsstp, gnp,
                 x_std, x_ms, z1, z2, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab, ox, oy, prev_ev) = carry
                u_ab, t_idx = xs
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)
                x_std = jnp.clip(x_std + (jnp.float32(1.0) - x_std) * (dt_s * inv_tau_std) - jnp.float32(0.35) * u_ab * x_std * dt_s * jnp.float32(3.5), 0.20, 1.0)
                eff_ab = u_ab * x_std
                ext_v1_m = jnp.concatenate([jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 0:1], (S, HALF_L)), jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 1:2], (S, HALF_L))], axis=1)
                fb41 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], w_dict["W_fb_v4_v1"])
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst, sp1_all = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb41, jnp.zeros((S, 2 * N_L), jnp.float32),
                    w_dict["W_ee_all"][0], w_dict["W_epv_all"][0], w_dict["W_esst_all"][0], w_dict["W_pve_all"][0], w_dict["W_sste_all"][0],
                    k1, jnp.float32(1.0), ms_scale_ab=x_ms,
                )
                m_rate_ab = jnp.stack([jnp.mean(sp1_e[:, :HALF_L], axis=1), jnp.mean(sp1_e[:, HALF_L:N_L], axis=1)], axis=1)
                x_ms = jnp.clip(x_ms + (jnp.float32(1.0) - x_ms) * (dt_s * inv_tau_std) - u_ms_j * m_rate_ab * x_ms, 0.15, 1.0)
                ff14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], w_dict["W_ff_v1_v4"])
                fbp4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], w_dict["W_fb_pfc_v4"])
                v4, r4, ga4, gpv4, gsst4, gn4, sp4_e, sp4_pv, sp4_sst, sp4_all = _area_step(
                    v4, r4, ga4, gpv4, gsst4, gn4, ff14, fbp4, jnp.zeros((S, 2 * N_L), jnp.float32),
                    w_dict["W_ee_all"][1], w_dict["W_epv_all"][1], w_dict["W_esst_all"][1], w_dict["W_pve_all"][1], w_dict["W_sste_all"][1],
                    k4, jnp.float32(1.0),
                )
                v4_sd = ff4p_buf[:, 0, :]
                v4_ab_inst = jnp.stack([v4_sd[:, :HALF_L].sum(axis=1), v4_sd[:, HALF_L:].sum(axis=1)], axis=1) * v4_rate_gain
                r_v4_ab = dec_v4_read * r_v4_ab + (jnp.float32(1.0) - dec_v4_read) * v4_ab_inst
                v4_ev = jnp.maximum(jnp.float32(0.0), r_v4_ab - v4_base)
                ev_sum = v4_ev[:, 0:1] + v4_ev[:, 1:2]
                rv4_n = v4_ev / (jnp.float32(0.35) + jnp.float32(0.65) * ev_sum)
                gate_pos = (ev_sum > gate_th).astype(jnp.float32)

                # C3 cascade update (identical to frozen B8_A)
                drv_sl = jnp.einsum("si,sij->sj", rv4_n * gate_pos, w_dict["W_v1_trace"])
                z1_inf = c3_alpha * drv_sl * c3_t1
                z2_inf = c3_beta * c3_t2 * z1_inf
                z1_n = jnp.clip(z1_inf + (z1 - z1_inf) * c3_e1_dt, 0.0, 1.0)
                z2_n = jnp.clip(z2_inf + (z2 - z2_inf) * c3_e2_dt + c3_coef_dt * (z1 - z1_inf), 0.0, 1.0)

                # Entrained 2D damped-oscillator update (purely from V4 onset transient; no clock)
                d_on = jnp.maximum(jnp.float32(0.0), ev_sum[:, 0] - prev_ev)
                ox_n = osc_c_dt * ox - osc_s_dt * oy + m2_drive_gain * d_on
                oy_n = osc_s_dt * ox + osc_c_dt * oy
                prev_ev_n = ev_sum[:, 0]

                # Negative-PE gating rule (arm-specific; zero is_stim flag)
                pred_sum = pred_ab[:, 0:1] + pred_ab[:, 1:2]
                pred_active = (pred_sum > pred_sum_th).astype(jnp.float32)
                if arm_id == 0:  # M0_Frozen_B8A
                    gate_neg = gate_pos
                    neg_gain = jnp.float32(1.0)
                elif arm_id == 1:  # M1_Ungated_NegPE
                    gate_neg = pred_active
                    neg_gain = jnp.float32(1.0)
                elif arm_id == 2:  # M2_EntrainedOsc_Gate
                    amp = jnp.sqrt(ox_n * ox_n + oy_n * oy_n)
                    cos_p = ox_n / jnp.maximum(amp, jnp.float32(1e-6))
                    osc_ok = ((amp > m2_amp_th) & (cos_p > m2_cos_th)).astype(jnp.float32)[:, None]
                    gate_neg = pred_active * osc_ok
                    neg_gain = m2_neg_gain
                else:  # M3_CascadeRatio_Gate
                    z1_m = jnp.mean(z1_n, axis=1, keepdims=True)
                    z2_m = jnp.mean(z2_n, axis=1, keepdims=True)
                    cas_ok = ((z2_m > m3_z2_th) & (z1_m < m3_rho_th * z2_m)).astype(jnp.float32)
                    gate_neg = pred_active * cas_ok
                    neg_gain = m3_neg_gain

                err_pos = gate_pos * jnp.maximum(jnp.float32(0.0), rv4_n - pred_ab)
                err_neg = gate_neg * neg_gain * jnp.maximum(jnp.float32(0.0), pred_ab - rv4_n)
                err_ab = err_pos + err_neg

                ff4p = jnp.einsum("si,sij->sj", v4_sd, w_dict["W_ff_v4_pfc"])
                err_pfc = err_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, w_dict["W_err_pfc"])
                nmda_pfc = nmda_g * c_nmda * jnp.einsum("si,sij->sj", rv4_n, w_dict["W_v1_pfc_nmda"])
                vp, rp, gap, gpvp, gsstp, gnp, spp_e, spp_pv, spp_sst, spp_all = _area_step(
                    vp, rp, gap, gpvp, gsstp, gnp, ff4p, err_pfc, nmda_pfc,
                    w_dict["W_ee_all"][2], w_dict["W_epv_all"][2], w_dict["W_esst_all"][2], w_dict["W_pve_all"][2], w_dict["W_sste_all"][2],
                    kp, pfc_inh_j,
                )
                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, N_L : 2 * N_L]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, N_L : 2 * N_L]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                next_carry = (
                    v1, r1, ga1, gpv1, gsst1, gn1, v4, r4, ga4, gpv4, gsst4, gn4, vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, x_ms, z1_n, z2_n, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab, ox_n, oy_n, prev_ev_n,
                )
                obs = (
                    jnp.concatenate([sp1_all, sp4_all, spp_all], axis=1),
                    rv4_n,
                    gate_pos[:, 0],
                    gate_neg[:, 0],
                    jnp.sum(err_neg, axis=1),
                )
                return next_carry, obs

            carry_in = (*state, *osc_st)
            carry_out, obs_out = jax.lax.scan(_step, carry_in, (u_ab_slot, jnp.arange(t_p, dtype=jnp.int32)))
            return carry_out[:27], carry_out[27:], obs_out

        def _trial(tcarry, xs):
            st_i, W_i, osc_i = tcarry
            seq_s, ti = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), n_slots)

            def _slot(scarry, sxs):
                st, W_p, osc = scarry
                is_sf, spos, sk = sxs
                u_s = drv_lut[seq_s[:, spos]].transpose(1, 0, 2)
                u_sl = jnp.where(is_sf > 0.5, u_s, drv_d_b)
                # Identical h(z2) and pred_ab evaluation across ALL 9 slots (zero is_stim flag).
                h = jnp.exp(-0.5 * ((st[21] - c3_theta) / c3_sigma) ** 2) * (st[21] > c3_gate)
                pred = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h), 0.0, 1.5)
                st_o, osc_o, (sp_t, rv4_h, gp_h, gn_h, en_h) = _run_slot(st, osc, u_sl, pred, sk)
                r_sl = jnp.mean(rv4_h[t_skip:], axis=0)
                do_u = jnp.mean(gp_h[t_skip:]) > 0.25
                dw = jnp.float32(0.30) * jnp.einsum("sc,sr->scr", r_sl - pred, h) - jnp.float32(0.01) * (W_p * h[:, None, :])
                W_n = jnp.where(do_u, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
                r_mean = jnp.mean(sp_t, axis=0) * jnp.float32(500.0)
                gn_mean = jnp.mean(gn_h, axis=0)
                en_mean = jnp.mean(en_h, axis=0)
                return (st_o, W_n, osc_o), (r_mean, gn_mean, en_mean)

            (st, W_p, osc), (rm_s, gn_s, en_s) = jax.lax.scan(_slot, (st_i, W_i, osc_i), (slot_is_stim, slot_stim_pos, ks))
            # Continuous ITI evolution (no trial-boundary reset).
            x_n = jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_decay_std
            xm_n = jnp.float32(1.0) - (jnp.float32(1.0) - st[19]) * iti_decay_std
            z1_n = st[20] * c3_e1_iti
            z2_n = jnp.clip(st[21] * c3_e2_iti + c3_coef_iti * st[20], 0.0, 1.0)
            st = (*st[:18], x_n, xm_n, z1_n, z2_n, *st[22:])
            ox_i, oy_i, prev_ev_i = osc
            ox_n = osc_c_iti * ox_i - osc_s_iti * oy_i
            oy_n = osc_s_iti * ox_i + osc_c_iti * oy_i
            osc_n = (ox_n, oy_n, prev_ev_i * jnp.float32(0.0))
            return (st, W_p, osc_n), (rm_s, gn_s, en_s)

        (st_e, W_e, osc_e), (rm_all, gn_all, en_all) = jax.lax.scan(
            _trial,
            (init_state, W_p_init, osc_init),
            (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32)),
        )
        return st_e, W_e, osc_e, rm_all, gn_all, en_all

    hab_tok, _ = generate_oglo_12cond_block(seeds, "habituation", n_hab, 71000)
    main_tok, main_om = generate_oglo_12cond_block(seeds, "main", n_main, 72000)
    cw_tok, _ = generate_oglo_12cond_block(seeds, "ctrl_warmup", n_ctrl_warmup, 73100)
    ctrl_tok, ctrl_om = generate_oglo_12cond_block(seeds, "ctrl", n_ctrl, 73200)

    st0 = make_b5_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    osc0 = (jnp.zeros((S,), dtype=jnp.float32), jnp.zeros((S,), dtype=jnp.float32), jnp.zeros((S,), dtype=jnp.float32))

    st1, W1, osc1, *_ = _run_blk(st0, W0, osc0, jnp.asarray(hab_tok), jax.random.PRNGKey(401))
    _, _, _, m_rm, m_gn, m_en = _run_blk(st1, W1, osc1, jnp.asarray(main_tok), jax.random.PRNGKey(402))
    stc1, Wc1, oscc1, *_ = _run_blk(st0, W0, osc0, jnp.asarray(cw_tok), jax.random.PRNGKey(501))
    _, _, _, c_rm, c_gn, c_en = _run_blk(stc1, Wc1, oscc1, jnp.asarray(ctrl_tok), jax.random.PRNGKey(502))

    # Shape -> (S, n_tr, n_slots, N_tot_all) and (S, n_tr, n_slots)
    m_rm_n = np.asarray(m_rm).transpose(2, 0, 1, 3)
    c_rm_n = np.asarray(c_rm).transpose(2, 0, 1, 3)
    m_gn_n = np.asarray(m_gn).transpose(2, 0, 1)
    c_gn_n = np.asarray(c_gn).transpose(2, 0, 1)
    m_en_n = np.asarray(m_en).transpose(2, 0, 1)
    c_en_n = np.asarray(c_en).transpose(2, 0, 1)

    m_om = main_om.transpose(1, 0)  # (S, n_main)
    c_om = ctrl_om.transpose(1, 0)  # (S, n_ctrl)

    # Identify targeted PFC extragranular neurons (for admissibility cap < 30 Hz)
    w_err_np = np.asarray(w_dict["W_err_pfc"])  # (S, 2, 2*N_L)
    tgt_masks = [np.sum(np.abs(w_err_np[si]), axis=0) > 1e-6 for si in range(S)]
    pfc_sd_start = 2 * 96 + N_L

    def _seed_stat(vals: list[float]) -> dict[str, Any]:
        return seed_inference(vals, null_value=0.0, metric_kind="contrast")

    # 1. Blank-delay false-alarm diagnostic on intact trials (d1, d2, d3 vs fx)
    fa_delay_gate = []
    fa_delay_err = []
    fa_delay_pfc_hz = []
    omit_gate_all = []
    omit_err_all = []
    pfc_e_idx = area_group_indices("PFC", "E")

    for si in range(S):
        m_int = m_om[si] == OMIT_CODE_INTACT
        fa_delay_gate.append(float(np.mean(m_gn_n[si, m_int][:, [SLOT_D1, SLOT_D2, SLOT_D3]])))
        fa_delay_err.append(float(np.mean(m_en_n[si, m_int][:, [SLOT_D1, SLOT_D2, SLOT_D3]])))
        d_hz = float(np.mean(m_rm_n[si, m_int][:, [SLOT_D1, SLOT_D2, SLOT_D3]][:, :, pfc_e_idx]))
        fx_hz = float(np.mean(m_rm_n[si, m_int][:, SLOT_FX][:, pfc_e_idx]))
        fa_delay_pfc_hz.append(d_hz - fx_hz)

        g_list, e_list = [], []
        for oc, sl in ((OMIT_CODE_P2, SLOT_P2), (OMIT_CODE_P3, SLOT_P3), (OMIT_CODE_P4, SLOT_P4)):
            mk = m_om[si] == oc
            g_list.append(float(np.mean(m_gn_n[si, mk, sl])))
            e_list.append(float(np.mean(m_en_n[si, mk, sl])))
        omit_gate_all.append(float(np.mean(g_list)))
        omit_err_all.append(float(np.mean(e_list)))

    gate_selectivity = [omit_gate_all[si] - fa_delay_gate[si] for si in range(S)]

    # 2. Temporal omission (O_temp: X - fx and X - prev_delay), Identity (O_ident: main X - ctrl X), Position-resolved
    o_temp_vs_fx: dict[str, Any] = {}
    o_temp_vs_delay: dict[str, Any] = {}
    o_ident_pooled: dict[str, Any] = {}
    o_ident_by_pos: dict[str, dict[str, Any]] = {"p2": {}, "p3": {}, "p4": {}}
    o_temp_by_pos: dict[str, dict[str, Any]] = {"p2": {}, "p3": {}, "p4": {}}
    laminar_xg_minus_m_temp: dict[str, Any] = {}
    laminar_xg_minus_m_ident: dict[str, Any] = {}
    intact_lo: dict[str, Any] = {}
    mean_rates_intact_p4: dict[str, dict[str, float]] = {}

    for a in AREAS:
        idx_e = area_group_indices(a, "E")
        idx_m = _lamina_indices(a, "M")
        idx_xg = _lamina_indices(a, "XG")

        mean_rates_intact_p4[a] = {
            g: float(np.mean([
                np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT][:, SLOT_P4][:, area_group_indices(a, g)])
                for si in range(S)
            ]))
            for g in ("E", "PV", "SST")
        }

        v_tfx, v_tdel, v_id = [], [], []
        v_lam_t, v_lam_i = [], []
        v_lo = []
        pos_id: dict[str, list[float]] = {"p2": [], "p3": [], "p4": []}
        pos_tfx: dict[str, list[float]] = {"p2": [], "p3": [], "p4": []}

        for si in range(S):
            fx_e = float(np.mean(m_rm_n[si, :, SLOT_FX][:, idx_e]))
            fx_m = float(np.mean(m_rm_n[si, :, SLOT_FX][:, idx_m]))
            fx_xg = float(np.mean(m_rm_n[si, :, SLOT_FX][:, idx_xg]))
            tfx_s, tdel_s, id_s, lamt_s, lami_s = [], [], [], [], []
            for p_name, oc, sl, dsl in (
                ("p2", OMIT_CODE_P2, SLOT_P2, SLOT_D1),
                ("p3", OMIT_CODE_P3, SLOT_P3, SLOT_D2),
                ("p4", OMIT_CODE_P4, SLOT_P4, SLOT_D3),
            ):
                mm = m_om[si] == oc
                cm = c_om[si] == oc
                m_x_e = float(np.mean(m_rm_n[si, mm, sl][:, idx_e]))
                c_x_e = float(np.mean(c_rm_n[si, cm, sl][:, idx_e]))
                m_d_e = float(np.mean(m_rm_n[si, mm, dsl][:, idx_e]))
                tfx_s.append(m_x_e - fx_e)
                tdel_s.append(m_x_e - m_d_e)
                id_s.append(m_x_e - c_x_e)
                pos_tfx[p_name].append(m_x_e - fx_e)
                pos_id[p_name].append(m_x_e - c_x_e)

                m_x_m = float(np.mean(m_rm_n[si, mm, sl][:, idx_m]))
                m_x_xg = float(np.mean(m_rm_n[si, mm, sl][:, idx_xg]))
                c_x_m = float(np.mean(c_rm_n[si, cm, sl][:, idx_m]))
                c_x_xg = float(np.mean(c_rm_n[si, cm, sl][:, idx_xg]))
                lamt_s.append((m_x_xg - fx_xg) - (m_x_m - fx_m))
                lami_s.append((m_x_xg - c_x_xg) - (m_x_m - c_x_m))

            v_tfx.append(float(np.mean(tfx_s)))
            v_tdel.append(float(np.mean(tdel_s)))
            v_id.append(float(np.mean(id_s)))
            v_lam_t.append(float(np.mean(lamt_s)))
            v_lam_i.append(float(np.mean(lami_s)))

            # Intact LO preservation: main intact (P4 - P3) - ctrl intact (P4 - P3)
            m_int = m_om[si] == OMIT_CODE_INTACT
            c_int = c_om[si] == OMIT_CODE_INTACT
            md = float(np.mean(m_rm_n[si, m_int, SLOT_P4][:, idx_e]) - np.mean(m_rm_n[si, m_int, SLOT_P3][:, idx_e]))
            cd = float(np.mean(c_rm_n[si, c_int, SLOT_P4][:, idx_e]) - np.mean(c_rm_n[si, c_int, SLOT_P3][:, idx_e]))
            v_lo.append(md - cd)

        o_temp_vs_fx[a] = _seed_stat(v_tfx)
        o_temp_vs_delay[a] = _seed_stat(v_tdel)
        o_ident_pooled[a] = _seed_stat(v_id)
        laminar_xg_minus_m_temp[a] = _seed_stat(v_lam_t)
        laminar_xg_minus_m_ident[a] = _seed_stat(v_lam_i)
        intact_lo[a] = _seed_stat(v_lo)
        for p_name in ("p2", "p3", "p4"):
            o_temp_by_pos[p_name][a] = _seed_stat(pos_tfx[p_name])
            o_ident_by_pos[p_name][a] = _seed_stat(pos_id[p_name])

    # Targeted PFC dP4 on intact trials (admissibility cap < 30 Hz)
    tgt_dp4_intact = []
    for si in range(S):
        t_idx = pfc_sd_start + np.where(tgt_masks[si])[0]
        m_int = m_om[si] == OMIT_CODE_INTACT
        c_int = c_om[si] == OMIT_CODE_INTACT
        if t_idx.size > 0:
            val = float(np.mean(m_rm_n[si, m_int, SLOT_P4][:, t_idx]) - np.mean(c_rm_n[si, c_int, SLOT_P4][:, t_idx]))
        else:
            val = 0.0
        tgt_dp4_intact.append(val)
    tgt_inf = _seed_stat(tgt_dp4_intact)

    e_rates = [mean_rates_intact_p4[a]["E"] for a in AREAS]
    finite_ok = all(np.isfinite(r) for r in e_rates) and np.isfinite(o_ident_pooled["PFC"]["mean"])
    admissibility = {
        "finite_all_seeds": bool(finite_ok),
        "rates_E_in_2_20_hz": all(2.0 <= r <= 20.0 for r in e_rates),
        "PFC_tgt_dP4_intact_lt_30_hz": bool(tgt_inf["mean"] < 30.0),
    }
    admissibility["all_pass"] = bool(all(admissibility.values()))

    wall = float(time.perf_counter() - t0)
    fa_g_inf = _seed_stat(fa_delay_gate)
    om_g_inf = _seed_stat(omit_gate_all)
    sel_inf = _seed_stat(gate_selectivity)
    print(
        f"[{arm:22s}] {wall:.1f}s | E={e_rates[0]:.1f}/{e_rates[1]:.1f}/{e_rates[2]:.1f} | "
        f"gate(D/O/sel)={fa_g_inf['mean']:.3f}/{om_g_inf['mean']:.3f}/{sel_inf['mean']:+.3f} | "
        f"O_temp_PFC={o_temp_vs_delay['PFC']['mean']:+.2f} | "
        f"O_ident_PFC={o_ident_pooled['PFC']['mean']:+.2f} (p={o_ident_pooled['PFC']['exact_sign_flip_p_two_sided']:.4f}) | "
        f"LO_V1={intact_lo['V1']['mean']:+.2f}",
        flush=True,
    )

    return {
        "arm": arm,
        "wall_clock_s": wall,
        "mean_rates_intact_p4_hz": mean_rates_intact_p4,
        "admissibility": admissibility,
        "PFC_tgt_dP4_intact_hz": tgt_inf,
        "blank_delay_diagnostics": {
            "delay_mean_gate_neg": fa_g_inf,
            "omit_mean_gate_neg": om_g_inf,
            "gate_selectivity_omit_minus_delay": sel_inf,
            "delay_mean_err_neg": _seed_stat(fa_delay_err),
            "omit_mean_err_neg": _seed_stat(omit_err_all),
            "delay_minus_fx_pfc_hz": _seed_stat(fa_delay_pfc_hz),
        },
        "O_temp_vs_fx_hz": o_temp_vs_fx,
        "O_temp_vs_delay_hz": o_temp_vs_delay,
        "O_ident_pooled_hz": o_ident_pooled,
        "O_temp_by_pos_vs_fx_hz": o_temp_by_pos,
        "O_ident_by_pos_hz": o_ident_by_pos,
        "laminar_XG_minus_M_temp_hz": laminar_xg_minus_m_temp,
        "laminar_XG_minus_M_ident_hz": laminar_xg_minus_m_ident,
        "intact_LO_hz": intact_lo,
    }
