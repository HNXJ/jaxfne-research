"""Fixation-OGLO Stage 4 — Final Blind Developmental Qualification.

Spec: docs/programme/SPEC_FIXATION_OGLO_STAGE4_DEV_QUAL_V1.md
Baseline Stages 0–3 modules and receipts are untouched.

Seven bounded arms (OGLO_DEV_SEEDS_8 = [3018..3025] ONLY):
  1. S4_A_Ref_S3C              (500/500 ms, 1.00 Hz, dynamic STD; measures exact matched STD)
  2. S4_B_MatchedStaticSTD     (500/500 ms, 1.00 Hz, static STD matched to S4_A p1..p4 active mean)
  3. S4_C_Freq_0p75Hz          (500/500 ms, 0.75 Hz, -25% slow detune)
  4. S4_D_Freq_1p25Hz          (500/500 ms, 1.25 Hz, +25% fast detune)
  5. S4_E_Freq_1p50Hz          (500/500 ms, 1.50 Hz, +50% fast detune anchor)
  6. S4_F_AmpMatched_NoPhase   (500/500 ms, 1.00 Hz, constant duty g_duty=0.3876, no phase gate)
  7. S4_G_Grid531ms            (532/500 ms = 266/250 steps, 1.00 Hz frozen, canonical spec.py grid)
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
from jomission.fixation_boat.glo_stats import paired_contrast, seed_inference
from jomission.fixation_oglo.oglo_mechanisms import (
    M2_COS_TH,
    M2_DRIVE_GAIN,
    M2_NEG_GAIN,
    PRED_SUM_TH,
    SLOT_D1,
    SLOT_D2,
    SLOT_D3,
    SLOT_FX,
    SLOT_NAMES,
    SLOT_P1,
    SLOT_P2,
    SLOT_P3,
    SLOT_P4,
    _lamina_indices,
)
from jomission.fixation_oglo.oglo_paradigm import (
    OMIT_CODE_INTACT,
    OMIT_CODE_P2,
    OMIT_CODE_P3,
    OMIT_CODE_P4,
    generate_oglo_12cond_block,
    validate_oglo_dev_seeds,
)
from jomission.fixation_oglo.oglo_stage1 import PREV_EV_TAU_S, QUAD_GAIN
from jomission.fixation_oglo.oglo_stage3 import (
    DIVNORM_EPS,
    ENV_FLOOR_TH,
    ENV_REL_TH,
    ENV_TAU_S,
)

# Constant duty-cycle factor matching Stage 3 S3_C average gate_neg across (p, d): (0.6580 + 0.1173)/2.
MATCHED_DUTY_NOPHASE: float = 0.3876

OGLO_STAGE4_ARMS: dict[str, dict[str, Any]] = {
    "S4_A_Ref_S3C": {
        "freq_hz": 1.00,
        "phase_gate_mode": "cos",
        "static_std": False,
        "stim_ms": 500.0,
        "delay_ms": 500.0,
    },
    "S4_B_MatchedStaticSTD": {
        "freq_hz": 1.00,
        "phase_gate_mode": "cos",
        "static_std": True,
        "stim_ms": 500.0,
        "delay_ms": 500.0,
    },
    "S4_C_Freq_0p75Hz": {
        "freq_hz": 0.75,
        "phase_gate_mode": "cos",
        "static_std": False,
        "stim_ms": 500.0,
        "delay_ms": 500.0,
    },
    "S4_D_Freq_1p25Hz": {
        "freq_hz": 1.25,
        "phase_gate_mode": "cos",
        "static_std": False,
        "stim_ms": 500.0,
        "delay_ms": 500.0,
    },
    "S4_E_Freq_1p50Hz": {
        "freq_hz": 1.50,
        "phase_gate_mode": "cos",
        "static_std": False,
        "stim_ms": 500.0,
        "delay_ms": 500.0,
    },
    "S4_F_AmpMatched_NoPhase": {
        "freq_hz": 1.00,
        "phase_gate_mode": "amp_only_duty",
        "static_std": False,
        "stim_ms": 500.0,
        "delay_ms": 500.0,
    },
    "S4_G_Grid531ms": {
        "freq_hz": 1.00,
        "phase_gate_mode": "cos",
        "static_std": False,
        "stim_ms": 532.0,  # 266 x 2 ms (closest 2 ms grid to canonical 531 ms in spec.py)
        "delay_ms": 500.0,
    },
}

OGLO_STAGE4_ARM_NAMES: tuple[str, ...] = tuple(OGLO_STAGE4_ARMS.keys())


def _safe_cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity across last axis for arrays of shape (..., D)."""
    num = np.sum(a * b, axis=-1)
    den = np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    return num / den


def run_oglo_stage4_arm_full288(
    arm: str,
    seeds: list[int],
    w_dict: dict[str, Any],
    *,
    static_x_std: float | None = None,
    static_x_ms: float | None = None,
    n_hab: int = 120,
    n_main: int = 120,
    n_ctrl_warmup: int = 120,
    n_ctrl: int = 120,
    iti_s: float = 2.0,
) -> dict[str, Any]:
    """Run one Stage 4 arm on frozen B8_A across the canonical 12-condition OGLO paradigm."""
    if arm not in OGLO_STAGE4_ARMS:
        raise ValueError(f"Unknown Stage 4 arm {arm!r}; expected one of {OGLO_STAGE4_ARM_NAMES}")
    validate_oglo_dev_seeds(seeds)
    cfg = OGLO_STAGE4_ARMS[arm]
    static_std = bool(cfg["static_std"])
    if static_std and (static_x_std is None or static_x_ms is None):
        raise ValueError(f"{arm} requires explicit (static_x_std, static_x_ms) measured from S4_A_Ref_S3C.")

    import jax
    import jax.numpy as jnp

    from run_fixation_glo_block5_screen import make_b5_init_state
    from run_fixation_glo_block8_screen import B8_A_R
    from run_fixation_glo_orig_mechanistic_full288_v1 import FROZEN_R

    t0 = time.perf_counter()
    S = len(seeds)
    dt_ms_val = 2.0
    t_p_stim = int(round(float(cfg["stim_ms"]) / dt_ms_val))
    t_p_delay = int(round(float(cfg["delay_ms"]) / dt_ms_val))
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
    t_skip = min(30, max(5, t_p_delay // 8))
    dec_v4_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    v4_rate_gain = jnp.float32(1.0 / (0.008 * float(dt_ms_val) * float(HALF_L)))
    v4_base = jnp.float32(FROZEN_R["v4_spont_base"])
    bg_j = jnp.float32(FROZEN_R["bg_jump"])
    ton_j = jnp.float32(FROZEN_R["tonic_mv"])
    ext_j = jnp.float32(FROZEN_R["ext_v1_m_gain"])
    err_g = jnp.float32(B8_A_R["err_pfc_gain"])
    nmda_g = jnp.float32(FROZEN_R["nmda_v4_gain"])
    pfc_inh_j = jnp.float32(FROZEN_R["pfc_inh_scale"])
    gate_th = jnp.float32(FROZEN_R["v4_gate_thresh"])
    u_ms_j = jnp.float32(FROZEN_R["ms_std_u"])
    tau_std_s = 0.65
    inv_tau_std = jnp.float32(1.0 / tau_std_s)
    iti_decay_std = jnp.float32(math.exp(-float(iti_s) / tau_std_s))
    sym_v4_iti_dec = jnp.float32(math.exp(-float(iti_s) / PREV_EV_TAU_S))
    dec_env_dt = jnp.float32(math.exp(-dt_s_f / ENV_TAU_S))
    dec_env_iti = jnp.float32(math.exp(-float(iti_s) / ENV_TAU_S))
    env_rel_th = jnp.float32(ENV_REL_TH)
    divnorm_eps = jnp.float32(DIVNORM_EPS)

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

    omega = 2.0 * math.pi * float(cfg["freq_hz"])
    tau_osc = 0.85
    lam_dt = np.exp(complex(-1.0 / tau_osc, omega) * dt_s_f)
    osc_c_dt = jnp.float32(np.real(lam_dt))
    osc_s_dt = jnp.float32(np.imag(lam_dt))
    lam_iti = np.exp(complex(-1.0 / tau_osc, omega) * float(iti_s))
    osc_c_iti = jnp.float32(np.real(lam_iti))
    osc_s_iti = jnp.float32(np.imag(lam_iti))

    use_phase_cos = cfg["phase_gate_mode"] == "cos"
    duty_nophase = jnp.float32(MATCHED_DUTY_NOPHASE)
    pred_sum_th = jnp.float32(PRED_SUM_TH)
    drive_gain = jnp.float32(M2_DRIVE_GAIN)
    amp_th = jnp.float32(ENV_FLOOR_TH)
    cos_th = jnp.float32(M2_COS_TH)
    neg_gain = jnp.float32(M2_NEG_GAIN)
    quad_gain = jnp.float32(QUAD_GAIN)
    static_x_std_j = jnp.float32(static_x_std if static_x_std is not None else 1.0)
    static_x_ms_j = jnp.float32(static_x_ms if static_x_ms is not None else 1.0)

    drv_lut = jnp.array(
        [
            np.broadcast_to(np.array([1.0, 0.0], np.float32), (t_p_stim, 2)),
            np.broadcast_to(np.array([0.0, 1.0], np.float32), (t_p_stim, 2)),
            np.zeros((t_p_stim, 2), dtype=np.float32),
        ],
        dtype=jnp.float32,
    )
    drv_d_b = jnp.zeros((t_p_delay, S, 2), dtype=jnp.float32)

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
        def _run_slot(state, osc_st, u_ab_slot, pred_ab, key_slot, n_steps_slot: int):
            def _step(carry, xs):
                (v1, r1, ga1, gpv1, gsst1, gn1, v4, r4, ga4, gpv4, gsst4, gn4, vp, rp, gap, gpvp, gsstp, gnp,
                 x_std, x_ms, z1, z2, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab, ox, oy, prev_ev, amp_env) = carry
                u_ab, t_idx = xs
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)
                if static_std:
                    x_std_eff = jnp.full_like(x_std, static_x_std_j)
                    x_ms_eff = jnp.full_like(x_ms, static_x_ms_j)
                    eff_ab = u_ab * static_x_std_j
                else:
                    x_std = jnp.clip(x_std + (jnp.float32(1.0) - x_std) * (dt_s * inv_tau_std) - jnp.float32(0.35) * u_ab * x_std * dt_s * jnp.float32(3.5), 0.20, 1.0)
                    x_std_eff = x_std
                    x_ms_eff = x_ms
                    eff_ab = u_ab * x_std
                ext_v1_m = jnp.concatenate([jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 0:1], (S, HALF_L)), jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 1:2], (S, HALF_L))], axis=1)
                fb41 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], w_dict["W_fb_v4_v1"])
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst, sp1_all = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb41, jnp.zeros((S, 2 * N_L), jnp.float32),
                    w_dict["W_ee_all"][0], w_dict["W_epv_all"][0], w_dict["W_esst_all"][0], w_dict["W_pve_all"][0], w_dict["W_sste_all"][0],
                    k1, jnp.float32(1.0), ms_scale_ab=x_ms_eff,
                )
                if not static_std:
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

                drv_sl = jnp.einsum("si,sij->sj", rv4_n * gate_pos, w_dict["W_v1_trace"])
                z1_inf = c3_alpha * drv_sl * c3_t1
                z2_inf = c3_beta * c3_t2 * z1_inf
                z1_n = jnp.clip(z1_inf + (z1 - z1_inf) * c3_e1_dt, 0.0, 1.0)
                z2_n = jnp.clip(z2_inf + (z2 - z2_inf) * c3_e2_dt + c3_coef_dt * (z1 - z1_inf), 0.0, 1.0)

                d_on = gate_pos[:, 0] * jnp.maximum(jnp.float32(0.0), ev_sum[:, 0] - prev_ev)
                ox_n = osc_c_dt * ox - osc_s_dt * oy + drive_gain * d_on
                oy_n = osc_s_dt * ox + osc_c_dt * oy
                prev_ev_n = ev_sum[:, 0]

                amp = jnp.sqrt(ox_n * ox_n + oy_n * oy_n)
                amp_env_n = dec_env_dt * amp_env + (jnp.float32(1.0) - dec_env_dt) * amp
                eff_amp_th = jnp.maximum(amp_th, env_rel_th * amp_env_n)
                env_ok = (amp > eff_amp_th).astype(jnp.float32)[:, None]
                pred_sum = pred_ab[:, 0:1] + pred_ab[:, 1:2]
                pred_active = (pred_sum > pred_sum_th).astype(jnp.float32)
                if use_phase_cos:
                    cos_p = ox_n / jnp.maximum(amp, jnp.float32(1e-6))
                    phase_ok = (cos_p > cos_th).astype(jnp.float32)[:, None]
                else:
                    phase_ok = duty_nophase
                gate_neg = pred_active * env_ok * phase_ok

                err_pos = gate_pos * jnp.maximum(jnp.float32(0.0), rv4_n - pred_ab)
                err_neg_raw = jnp.maximum(jnp.float32(0.0), pred_ab - rv4_n)
                err_neg = gate_neg * neg_gain * quad_gain * (err_neg_raw * err_neg_raw)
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

                u_sum = jnp.sum(u_ab, axis=1)
                u_on = (u_sum > 0.5).astype(jnp.float32)
                xs_act = jnp.sum(x_std_eff * u_ab, axis=1) / jnp.maximum(u_sum, jnp.float32(1.0))
                xm_act = jnp.sum(x_ms_eff * u_ab, axis=1) / jnp.maximum(u_sum, jnp.float32(1.0))

                next_carry = (
                    v1, r1, ga1, gpv1, gsst1, gn1, v4, r4, ga4, gpv4, gsst4, gn4, vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, x_ms, z1_n, z2_n, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab, ox_n, oy_n, prev_ev_n, amp_env_n,
                )
                obs = (
                    jnp.concatenate([sp1_all, sp4_all, spp_all], axis=1),
                    rv4_n,
                    gate_pos[:, 0],
                    gate_neg[:, 0],
                    jnp.sum(err_neg, axis=1),
                    amp,
                    amp_env_n,
                    xs_act,
                    xm_act,
                    u_on,
                )
                return next_carry, obs

            carry_in = (*state, *osc_st)
            carry_out, obs_out = jax.lax.scan(_step, carry_in, (u_ab_slot, jnp.arange(n_steps_slot, dtype=jnp.int32)))
            return carry_out[:27], carry_out[27:], obs_out

        def _do_one_slot(st, W_p, osc, u_sl, sk, n_steps_slot: int):
            z2_pre = st[21]
            h_raw = jnp.exp(-0.5 * ((z2_pre - c3_theta) / c3_sigma) ** 2) * (z2_pre > c3_gate)
            h_use = h_raw / (jnp.linalg.norm(h_raw, axis=1, keepdims=True) + divnorm_eps)
            pred = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_use), 0.0, 1.5)
            w_frob = jnp.sqrt(jnp.sum(W_p * W_p, axis=(1, 2)))
            st_o, osc_o, (sp_t, rv4_h, gp_h, gn_h, en_h, amp_h, env_h, xsa_h, xma_h, uon_h) = _run_slot(
                st, osc, u_sl, pred, sk, n_steps_slot
            )
            r_sl = jnp.mean(rv4_h[t_skip:], axis=0)
            do_u = jnp.mean(gp_h[t_skip:]) > 0.25
            dw = jnp.float32(0.30) * jnp.einsum("sc,sr->scr", r_sl - pred, h_use) - jnp.float32(0.01) * (W_p * h_use[:, None, :])
            W_n = jnp.where(do_u, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
            r_mean = jnp.mean(sp_t, axis=0) * jnp.float32(500.0)
            uon_post = uon_h[t_skip:]
            uon_sum = jnp.maximum(jnp.sum(uon_post, axis=0), jnp.float32(1.0))
            xs_slot = jnp.sum(xsa_h[t_skip:] * uon_post, axis=0) / uon_sum
            xm_slot = jnp.sum(xma_h[t_skip:] * uon_post, axis=0) / uon_sum
            has_stim = (jnp.sum(uon_post, axis=0) > 0.5).astype(jnp.float32)
            out_s = (
                r_mean,
                jnp.mean(gn_h, axis=0),
                jnp.mean(en_h, axis=0),
                jnp.mean(amp_h, axis=0),
                jnp.mean(env_h, axis=0),
                pred,
                h_use,
                w_frob,
                xs_slot,
                xm_slot,
                has_stim,
            )
            return st_o, W_n, osc_o, out_s

        def _trial(tcarry, xs):
            st, W_p, osc = tcarry
            seq_s, ti = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), 9)
            outs = []
            slot_specs = (
                (False, 0), (True, 0), (False, 0),
                (True, 1), (False, 0), (True, 2),
                (False, 0), (True, 3), (False, 0),
            )
            for sl_i, (is_stim, spos) in enumerate(slot_specs):
                if is_stim:
                    u_sl = drv_lut[seq_s[:, spos]].transpose(1, 0, 2)
                    n_st = t_p_stim
                else:
                    u_sl = drv_d_b
                    n_st = t_p_delay
                st, W_p, osc, o_sl = _do_one_slot(st, W_p, osc, u_sl, ks[sl_i], n_st)
                outs.append(o_sl)

            # Continuous ITI decay across all dynamical variables.
            x_n = st[18] if static_std else jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_decay_std
            xm_n = st[19] if static_std else jnp.float32(1.0) - (jnp.float32(1.0) - st[19]) * iti_decay_std
            z1_n = st[20] * c3_e1_iti
            z2_n = jnp.clip(st[21] * c3_e2_iti + c3_coef_iti * st[20], 0.0, 1.0)
            r_v4_n = st[26] * sym_v4_iti_dec
            st = (*st[:18], x_n, xm_n, z1_n, z2_n, *st[22:26], r_v4_n)
            ox_i, oy_i, prev_ev_i, env_i = osc
            ox_n = osc_c_iti * ox_i - osc_s_iti * oy_i
            oy_n = osc_s_iti * ox_i + osc_c_iti * oy_i
            prev_ev_n = prev_ev_i * sym_v4_iti_dec
            env_n = env_i * dec_env_iti
            stacked = tuple(jnp.stack([outs[i][k] for i in range(9)], axis=0) for k in range(len(outs[0])))
            return (st, W_p, (ox_n, oy_n, prev_ev_n, env_n)), stacked

        (st_e, W_e, osc_e), obs_all = jax.lax.scan(
            _trial,
            (init_state, W_p_init, osc_init),
            (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32)),
        )
        return st_e, W_e, osc_e, obs_all

    hab_tok, _ = generate_oglo_12cond_block(seeds, "habituation", n_hab, 71000)
    main_tok, main_om = generate_oglo_12cond_block(seeds, "main", n_main, 72000)
    cw_tok, _ = generate_oglo_12cond_block(seeds, "ctrl_warmup", n_ctrl_warmup, 73100)
    ctrl_tok, ctrl_om = generate_oglo_12cond_block(seeds, "ctrl", n_ctrl, 73200)

    st0 = make_b5_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    z_s = jnp.zeros((S,), dtype=jnp.float32)
    osc0 = (z_s, z_s, z_s, z_s)

    st1, W1, osc1, *_ = _run_blk(st0, W0, osc0, jnp.asarray(hab_tok), jax.random.PRNGKey(401))
    _, _, _, m_obs = _run_blk(st1, W1, osc1, jnp.asarray(main_tok), jax.random.PRNGKey(402))
    stc1, Wc1, oscc1, *_ = _run_blk(st0, W0, osc0, jnp.asarray(cw_tok), jax.random.PRNGKey(501))
    _, _, _, c_obs = _run_blk(stc1, Wc1, oscc1, jnp.asarray(ctrl_tok), jax.random.PRNGKey(502))

    def _tr(arr, is_4d: bool = False):
        return np.asarray(arr).transpose(2, 0, 1, 3) if is_4d else np.asarray(arr).transpose(2, 0, 1)

    m_rm_n, c_rm_n = _tr(m_obs[0], True), _tr(c_obs[0], True)
    m_gn_n, c_gn_n = _tr(m_obs[1]), _tr(c_obs[1])
    m_en_n, c_en_n = _tr(m_obs[2]), _tr(c_obs[2])
    m_ampm_n = _tr(m_obs[3])
    m_envm_n = _tr(m_obs[4])
    m_pred_n, c_pred_n = _tr(m_obs[5], True), _tr(c_obs[5], True)  # (S, n_tr, 9, 2)
    m_h_n, c_h_n = _tr(m_obs[6], True), _tr(c_obs[6], True)        # (S, n_tr, 9, N_TRACE)
    m_wf_n, c_wf_n = _tr(m_obs[7]), _tr(c_obs[7])
    m_xs_n, c_xs_n = _tr(m_obs[8]), _tr(c_obs[8])
    m_xm_n, c_xm_n = _tr(m_obs[9]), _tr(c_obs[9])
    m_hs_n, c_hs_n = _tr(m_obs[10]), _tr(c_obs[10])

    m_om = main_om.transpose(1, 0)
    c_om = ctrl_om.transpose(1, 0)
    w_err_np = np.asarray(w_dict["W_err_pfc"])
    tgt_masks = [np.sum(np.abs(w_err_np[si]), axis=0) > 1e-6 for si in range(S)]
    pfc_sd_start = 2 * 96 + N_L
    pfc_e_idx = area_group_indices("PFC", "E")

    def _seed_stat(vals: list[float]) -> dict[str, Any]:
        return seed_inference(vals, null_value=0.0, metric_kind="contrast")

    # Realized active-channel STD across all active non-omitted p1..p4 slots (for S4_B matching).
    p_slots = [SLOT_P1, SLOT_P2, SLOT_P3, SLOT_P4]
    xs_act_vals = []
    xm_act_vals = []
    for si in range(S):
        hm = m_hs_n[si][:, p_slots] > 0.5
        xs_act_vals.append(float(np.mean(m_xs_n[si][:, p_slots][hm])))
        xm_act_vals.append(float(np.mean(m_xm_n[si][:, p_slots][hm])))
    realized_std = {
        "x_std_act_mean": float(np.mean(xs_act_vals)),
        "x_ms_act_mean": float(np.mean(xm_act_vals)),
        "x_std_act_per_seed": xs_act_vals,
        "x_ms_act_per_seed": xm_act_vals,
    }

    # Operating-point rates across ALL active intact p1..p4 slots (alongside p4).
    mean_rates_active_p1p4: dict[str, Any] = {}
    mean_rates_intact_p4: dict[str, dict[str, float]] = {}
    for a in AREAS:
        idx_e = area_group_indices(a, "E")
        mean_rates_active_p1p4[a] = _seed_stat([
            float(np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT][:, p_slots][:, :, idx_e]))
            for si in range(S)
        ])
        mean_rates_intact_p4[a] = {
            g: float(np.mean([
                np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT][:, SLOT_P4][:, area_group_indices(a, g)])
                for si in range(S)
            ]))
            for g in ("E", "PV", "SST")
        }

    # 4-layer p3 diagnostic decomposition (basis geometry, prediction mag/sharpness, adaptation, readout).
    pos_std_per_seed: dict[str, Any] = {}
    for nm, sl in (("p1", SLOT_P1), ("p2", SLOT_P2), ("p3", SLOT_P3), ("p4", SLOT_P4)):
        pos_std_per_seed[nm] = {
            "main_x_std": float(np.mean([np.mean(m_xs_n[si, m_om[si] == OMIT_CODE_INTACT, sl]) for si in range(S)])),
            "ctrl_x_std": float(np.mean([np.mean(c_xs_n[si, c_om[si] == OMIT_CODE_INTACT, sl]) for si in range(S)])),
            "main_x_ms": float(np.mean([np.mean(m_xm_n[si, m_om[si] == OMIT_CODE_INTACT, sl]) for si in range(S)])),
            "ctrl_x_ms": float(np.mean([np.mean(c_xm_n[si, c_om[si] == OMIT_CODE_INTACT, sl]) for si in range(S)])),
        }

    pred_by_pos: dict[str, Any] = {}
    cos_h_p2_p3_m, cos_h_p2_p3_c, cos_h_p3_p4_m, cos_h_p3_p4_c = [], [], [], []
    for si in range(S):
        mi, ci = m_om[si] == OMIT_CODE_INTACT, c_om[si] == OMIT_CODE_INTACT
        cos_h_p2_p3_m.append(float(np.mean(_safe_cos_rows(m_h_n[si, mi, SLOT_P2], m_h_n[si, mi, SLOT_P3]))))
        cos_h_p2_p3_c.append(float(np.mean(_safe_cos_rows(c_h_n[si, ci, SLOT_P2], c_h_n[si, ci, SLOT_P3]))))
        cos_h_p3_p4_m.append(float(np.mean(_safe_cos_rows(m_h_n[si, mi, SLOT_P3], m_h_n[si, mi, SLOT_P4]))))
        cos_h_p3_p4_c.append(float(np.mean(_safe_cos_rows(c_h_n[si, ci, SLOT_P3], c_h_n[si, ci, SLOT_P4]))))

    for p_name, oc, sl in (("p2", OMIT_CODE_P2, SLOT_P2), ("p3", OMIT_CODE_P3, SLOT_P3), ("p4", OMIT_CODE_P4, SLOT_P4)):
        vals = {k: [] for k in (
            "m_hnm", "c_hnm", "m_sum", "c_sum", "m_l2", "c_l2", "m_sh", "c_sh",
            "m_std_ch", "m_dev_ch", "c_std_ch", "c_dev_ch", "m_wf", "c_wf",
            "m_err", "c_err", "m_pfc", "c_pfc", "log_l2_rat", "log_mag_term", "log_sharp_term",
        )}
        for si in range(S):
            std_ch = 0 if si % 2 == 0 else 1
            dev_ch = 1 - std_ch
            mm, cm = m_om[si] == oc, c_om[si] == oc
            mp, cp = m_pred_n[si, mm, sl], c_pred_n[si, cm, sl]
            ms = float(np.mean(np.sum(mp, axis=1)))
            cs = float(np.mean(np.sum(cp, axis=1)))
            ml2 = float(np.mean(np.sum(mp * mp, axis=1)))
            cl2 = float(np.mean(np.sum(cp * cp, axis=1)))
            msh = ml2 / max(ms * ms, 1e-9)
            csh = cl2 / max(cs * cs, 1e-9)
            vals["m_hnm"].append(float(np.mean(np.linalg.norm(m_h_n[si, mm, sl], axis=1))))
            vals["c_hnm"].append(float(np.mean(np.linalg.norm(c_h_n[si, cm, sl], axis=1))))
            vals["m_sum"].append(ms)
            vals["c_sum"].append(cs)
            vals["m_l2"].append(ml2)
            vals["c_l2"].append(cl2)
            vals["m_sh"].append(msh)
            vals["c_sh"].append(csh)
            vals["m_std_ch"].append(float(np.mean(mp[:, std_ch])))
            vals["m_dev_ch"].append(float(np.mean(mp[:, dev_ch])))
            vals["c_std_ch"].append(float(np.mean(cp[:, std_ch])))
            vals["c_dev_ch"].append(float(np.mean(cp[:, dev_ch])))
            vals["m_wf"].append(float(np.mean(m_wf_n[si, mm, sl])))
            vals["c_wf"].append(float(np.mean(c_wf_n[si, cm, sl])))
            vals["m_err"].append(float(np.mean(m_en_n[si, mm, sl])))
            vals["c_err"].append(float(np.mean(c_en_n[si, cm, sl])))
            vals["m_pfc"].append(float(np.mean(m_rm_n[si, mm, sl][:, pfc_e_idx])))
            vals["c_pfc"].append(float(np.mean(c_rm_n[si, cm, sl][:, pfc_e_idx])))
            mag_t = 2.0 * math.log(max(ms, 1e-9) / max(cs, 1e-9))
            sh_t = math.log(max(msh, 1e-9) / max(csh, 1e-9))
            vals["log_mag_term"].append(mag_t)
            vals["log_sharp_term"].append(sh_t)
            vals["log_l2_rat"].append(mag_t + sh_t)
        pred_by_pos[p_name] = {k: float(np.mean(v)) for k, v in vals.items()}

    p3_diagnostic_decomp = {
        "basis_cos_geometry": {
            "main_cos_h_p2_p3": float(np.mean(cos_h_p2_p3_m)),
            "ctrl_cos_h_p2_p3": float(np.mean(cos_h_p2_p3_c)),
            "main_cos_h_p3_p4": float(np.mean(cos_h_p3_p4_m)),
            "ctrl_cos_h_p3_p4": float(np.mean(cos_h_p3_p4_c)),
        },
        "adaptation_by_slot_intact": pos_std_per_seed,
        "by_position": pred_by_pos,
    }

    slot_9_gate_neg, slot_9_err_neg, slot_9_pfc_e_hz, slot_9_amp, slot_9_env = {}, {}, {}, {}, {}
    for sl_i, sl_nm in enumerate(SLOT_NAMES):
        slot_9_gate_neg[sl_nm] = float(np.mean([np.mean(m_gn_n[si, m_om[si] == OMIT_CODE_INTACT, sl_i]) for si in range(S)]))
        slot_9_err_neg[sl_nm] = float(np.mean([np.mean(m_en_n[si, m_om[si] == OMIT_CODE_INTACT, sl_i]) for si in range(S)]))
        slot_9_pfc_e_hz[sl_nm] = float(np.mean([np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT, sl_i][:, pfc_e_idx]) for si in range(S)]))
        slot_9_amp[sl_nm] = float(np.mean([np.mean(m_ampm_n[si, m_om[si] == OMIT_CODE_INTACT, sl_i]) for si in range(S)]))
        slot_9_env[sl_nm] = float(np.mean([np.mean(m_envm_n[si, m_om[si] == OMIT_CODE_INTACT, sl_i]) for si in range(S)]))

    fx_gate, fx_err, fa_delay_gate, fa_delay_err, omit_gate_all, omit_err_all = [], [], [], [], [], []
    for si in range(S):
        m_int = m_om[si] == OMIT_CODE_INTACT
        fx_gate.append(float(np.mean(m_gn_n[si, m_int, SLOT_FX])))
        fx_err.append(float(np.mean(m_en_n[si, m_int, SLOT_FX])))
        fa_delay_gate.append(float(np.mean(m_gn_n[si, m_int][:, [SLOT_D1, SLOT_D2, SLOT_D3]])))
        fa_delay_err.append(float(np.mean(m_en_n[si, m_int][:, [SLOT_D1, SLOT_D2, SLOT_D3]])))
        g_list, e_list = [], []
        for oc, sl in ((OMIT_CODE_P2, SLOT_P2), (OMIT_CODE_P3, SLOT_P3), (OMIT_CODE_P4, SLOT_P4)):
            mk = m_om[si] == oc
            g_list.append(float(np.mean(m_gn_n[si, mk, sl])))
            e_list.append(float(np.mean(m_en_n[si, mk, sl])))
        omit_gate_all.append(float(np.mean(g_list)))
        omit_err_all.append(float(np.mean(e_list)))
    gate_selectivity = [omit_gate_all[si] - fa_delay_gate[si] for si in range(S)]

    o_temp_vs_fx, o_temp_vs_delay, o_ident_pooled = {}, {}, {}
    o_ident_by_pos: dict[str, dict[str, Any]] = {"p2": {}, "p3": {}, "p4": {}}
    o_temp_by_pos: dict[str, dict[str, Any]] = {"p2": {}, "p3": {}, "p4": {}}
    laminar_xg_minus_m_temp, laminar_xg_minus_m_ident, intact_lo = {}, {}, {}

    for a in AREAS:
        idx_e = area_group_indices(a, "E")
        idx_m = _lamina_indices(a, "M")
        idx_xg = _lamina_indices(a, "XG")
        v_tfx, v_tdel, v_id, v_lam_t, v_lam_i, v_lo = [], [], [], [], [], []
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
                mm, cm = m_om[si] == oc, c_om[si] == oc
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
            m_int, c_int = m_om[si] == OMIT_CODE_INTACT, c_om[si] == OMIT_CODE_INTACT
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

    tgt_dp4_intact = []
    for si in range(S):
        t_idx = pfc_sd_start + np.where(tgt_masks[si])[0]
        m_int, c_int = m_om[si] == OMIT_CODE_INTACT, c_om[si] == OMIT_CODE_INTACT
        val = float(np.mean(m_rm_n[si, m_int, SLOT_P4][:, t_idx]) - np.mean(c_rm_n[si, c_int, SLOT_P4][:, t_idx])) if t_idx.size > 0 else 0.0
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
    fx_g_inf = _seed_stat(fx_gate)
    fa_g_inf = _seed_stat(fa_delay_gate)
    om_g_inf = _seed_stat(omit_gate_all)
    sel_inf = _seed_stat(gate_selectivity)
    print(
        f"[{arm:25s}] {wall:.1f}s | E(p1-4)={mean_rates_active_p1p4['V1']['mean']:.1f}/{mean_rates_active_p1p4['V4']['mean']:.1f}/{mean_rates_active_p1p4['PFC']['mean']:.1f} | "
        f"gate(fx/D/O/sel)={fx_g_inf['mean']:.3f}/{fa_g_inf['mean']:.3f}/{om_g_inf['mean']:.3f}/{sel_inf['mean']:+.3f} | "
        f"O_fx/O_del={o_temp_vs_fx['PFC']['mean']:+.2f}/{o_temp_vs_delay['PFC']['mean']:+.2f} | "
        f"O_id(p2/p3/p4/all)={o_ident_by_pos['p2']['PFC']['mean']:+.2f}/{o_ident_by_pos['p3']['PFC']['mean']:+.2f}/"
        f"{o_ident_by_pos['p4']['PFC']['mean']:+.2f}/{o_ident_pooled['PFC']['mean']:+.2f} | LO_V1={intact_lo['V1']['mean']:+.2f}",
        flush=True,
    )

    return {
        "arm": arm,
        "config": dict(cfg),
        "static_std_used": {"x_std": static_x_std, "x_ms": static_x_ms} if static_std else None,
        "wall_clock_s": wall,
        "realized_std_active_slots": realized_std,
        "mean_rates_active_p1p4_hz": mean_rates_active_p1p4,
        "mean_rates_intact_p4_hz": mean_rates_intact_p4,
        "admissibility": admissibility,
        "PFC_tgt_dP4_intact_hz": tgt_inf,
        "p3_diagnostic_decomp": p3_diagnostic_decomp,
        "slot_9_diagnostics_intact": {
            "gate_neg": slot_9_gate_neg,
            "err_neg": slot_9_err_neg,
            "pfc_e_hz": slot_9_pfc_e_hz,
            "amp": slot_9_amp,
            "amp_env": slot_9_env,
        },
        "blank_delay_diagnostics": {
            "fx_mean_gate_neg": fx_g_inf,
            "fx_mean_err_neg": _seed_stat(fx_err),
            "delay_mean_gate_neg": fa_g_inf,
            "omit_mean_gate_neg": om_g_inf,
            "gate_selectivity_omit_minus_delay": sel_inf,
            "delay_mean_err_neg": _seed_stat(fa_delay_err),
            "omit_mean_err_neg": _seed_stat(omit_err_all),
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


def compute_stage4_contrasts(arms_out: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute pre-registered Stage 4 paired seed-level contrasts."""
    def _pc(a: str, b: str, getter, label: str) -> dict[str, Any]:
        return paired_contrast(getter(arms_out[a]), getter(arms_out[b]), label=label)

    g_fx_gate = lambda d: d["blank_delay_diagnostics"]["fx_mean_gate_neg"]["per_seed"]
    g_sel = lambda d: d["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["per_seed"]
    g_ot_fx = lambda d: d["O_temp_vs_fx_hz"]["PFC"]["per_seed"]
    g_ot_del = lambda d: d["O_temp_vs_delay_hz"]["PFC"]["per_seed"]
    g_oid = lambda d: d["O_ident_pooled_hz"]["PFC"]["per_seed"]
    g_lo_v1 = lambda d: d["intact_LO_hz"]["V1"]["per_seed"]

    return {
        # Matched static STD suppression (S4_B - S4_A)
        "matched_std_O_ident_p2_PFC": _pc("S4_B_MatchedStaticSTD", "S4_A_Ref_S3C", lambda d: d["O_ident_by_pos_hz"]["p2"]["PFC"]["per_seed"], "S4B_minus_S4A_O_ident_p2_PFC"),
        "matched_std_O_ident_p3_PFC": _pc("S4_B_MatchedStaticSTD", "S4_A_Ref_S3C", lambda d: d["O_ident_by_pos_hz"]["p3"]["PFC"]["per_seed"], "S4B_minus_S4A_O_ident_p3_PFC"),
        "matched_std_O_ident_p4_PFC": _pc("S4_B_MatchedStaticSTD", "S4_A_Ref_S3C", lambda d: d["O_ident_by_pos_hz"]["p4"]["PFC"]["per_seed"], "S4B_minus_S4A_O_ident_p4_PFC"),
        "matched_std_O_ident_pooled_PFC": _pc("S4_B_MatchedStaticSTD", "S4_A_Ref_S3C", g_oid, "S4B_minus_S4A_O_ident_pooled_PFC"),
        "matched_std_O_temp_fx_PFC": _pc("S4_B_MatchedStaticSTD", "S4_A_Ref_S3C", g_ot_fx, "S4B_minus_S4A_O_temp_fx_PFC"),
        "matched_std_O_temp_delay_PFC": _pc("S4_B_MatchedStaticSTD", "S4_A_Ref_S3C", g_ot_del, "S4B_minus_S4A_O_temp_delay_PFC"),
        "matched_std_LO_V1": _pc("S4_B_MatchedStaticSTD", "S4_A_Ref_S3C", g_lo_v1, "S4B_minus_S4A_LO_V1"),
        "matched_std_E_p1p4_V1": _pc("S4_B_MatchedStaticSTD", "S4_A_Ref_S3C", lambda d: d["mean_rates_active_p1p4_hz"]["V1"]["per_seed"], "S4B_minus_S4A_E_p1p4_V1"),
        "matched_std_E_p1p4_V4": _pc("S4_B_MatchedStaticSTD", "S4_A_Ref_S3C", lambda d: d["mean_rates_active_p1p4_hz"]["V4"]["per_seed"], "S4B_minus_S4A_E_p1p4_V4"),
        "matched_std_E_p1p4_PFC": _pc("S4_B_MatchedStaticSTD", "S4_A_Ref_S3C", lambda d: d["mean_rates_active_p1p4_hz"]["PFC"]["per_seed"], "S4B_minus_S4A_E_p1p4_PFC"),
        # Symmetric entrainment sweep & amplitude-matched no-phase control
        "freq_0p75_selectivity": _pc("S4_A_Ref_S3C", "S4_C_Freq_0p75Hz", g_sel, "S4A_minus_S4C_selectivity"),
        "freq_0p75_O_temp_delay_PFC": _pc("S4_A_Ref_S3C", "S4_C_Freq_0p75Hz", g_ot_del, "S4A_minus_S4C_O_temp_delay_PFC"),
        "freq_1p25_selectivity": _pc("S4_A_Ref_S3C", "S4_D_Freq_1p25Hz", g_sel, "S4A_minus_S4D_selectivity"),
        "freq_1p25_O_temp_delay_PFC": _pc("S4_A_Ref_S3C", "S4_D_Freq_1p25Hz", g_ot_del, "S4A_minus_S4D_O_temp_delay_PFC"),
        "freq_1p50_selectivity": _pc("S4_A_Ref_S3C", "S4_E_Freq_1p50Hz", g_sel, "S4A_minus_S4E_selectivity"),
        "freq_1p50_O_temp_delay_PFC": _pc("S4_A_Ref_S3C", "S4_E_Freq_1p50Hz", g_ot_del, "S4A_minus_S4E_O_temp_delay_PFC"),
        "nophase_selectivity": _pc("S4_A_Ref_S3C", "S4_F_AmpMatched_NoPhase", g_sel, "S4A_minus_S4F_selectivity"),
        "nophase_O_temp_delay_PFC": _pc("S4_A_Ref_S3C", "S4_F_AmpMatched_NoPhase", g_ot_del, "S4A_minus_S4F_O_temp_delay_PFC"),
        "nophase_O_temp_fx_PFC": _pc("S4_A_Ref_S3C", "S4_F_AmpMatched_NoPhase", g_ot_fx, "S4A_minus_S4F_O_temp_fx_PFC"),
        # Canonical 531 ms (532 ms @ 2 ms) grid robustness
        "grid531_fx_gate": _pc("S4_G_Grid531ms", "S4_A_Ref_S3C", g_fx_gate, "S4G_minus_S4A_fx_gate"),
        "grid531_selectivity": _pc("S4_G_Grid531ms", "S4_A_Ref_S3C", g_sel, "S4G_minus_S4A_selectivity"),
        "grid531_O_temp_fx_PFC": _pc("S4_G_Grid531ms", "S4_A_Ref_S3C", g_ot_fx, "S4G_minus_S4A_O_temp_fx_PFC"),
        "grid531_O_temp_delay_PFC": _pc("S4_G_Grid531ms", "S4_A_Ref_S3C", g_ot_del, "S4G_minus_S4A_O_temp_delay_PFC"),
        "grid531_O_ident_pooled_PFC": _pc("S4_G_Grid531ms", "S4_A_Ref_S3C", g_oid, "S4G_minus_S4A_O_ident_pooled_PFC"),
        "grid531_LO_V1": _pc("S4_G_Grid531ms", "S4_A_Ref_S3C", g_lo_v1, "S4G_minus_S4A_LO_V1"),
    }
