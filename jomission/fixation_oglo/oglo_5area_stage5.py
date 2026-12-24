"""Fixation-OGLO 5-Area Stage 5 — Stage 4 IOI/Headroom Diagnostics & Mechanistic Repair.

Leaves Stage 0–4 modules and receipts completely untouched for exact reproducibility.
Disjoint seeds: OGLO5_DEV_SEEDS_8 = [4018..4025] ONLY (OGLO5_CONF_SEEDS_8 locked).
Empirical omission firewall: empirical_omission_data_accessed = False.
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
from jomission.fixation_boat.glo_stats import seed_inference
from jomission.fixation_oglo.oglo_5area import (
    AREAS_5,
    ERR_FEF_GAIN_5,
    ERR_PFC_GAIN_5,
    INH_SCALES_5,
    NMDA_FEF_FACTOR_5,
    area5_group_indices,
    validate_oglo5_dev_seeds,
)
from jomission.fixation_oglo.oglo_5area_stage3 import (
    OGLO5_STAGE3_ARMS,
    SCHMITT_ETA_T,
    SCHMITT_IOI_MAX_S,
    SCHMITT_IOI_MIN_S,
    SCHMITT_OFF_TH,
    SCHMITT_ON_TH,
    SCHMITT_REFR_S,
    SCHMITT_SUSTAIN_S,
    SCHMITT_T_INIT_S,
)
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
)
from jomission.fixation_oglo.oglo_paradigm import (
    OMIT_CODE_INTACT,
    OMIT_CODE_P2,
    OMIT_CODE_P3,
    OMIT_CODE_P4,
    generate_oglo_12cond_block,
)
from jomission.fixation_oglo.oglo_stage1 import PREV_EV_TAU_S, QUAD_GAIN
from jomission.fixation_oglo.oglo_stage3 import (
    DIVNORM_EPS,
    ENV_FLOOR_TH,
    ENV_REL_TH,
    ENV_TAU_S,
)


def diagnose_stage4_ioi_and_headroom(
    arm: str,
    seeds: list[int],
    w_dict: dict[str, Any],
    *,
    n_hab: int = 120,
    n_main: int = 120,
    n_ctrl_warmup: int = 120,
    n_ctrl: int = 120,
    iti_s: float = 2.0,
) -> dict[str, Any]:
    """Read-only instrumented replay of a Stage 4 strict-Schmitt arm.

    Records:
      - Per-slot (FX, P1, D1, P2, D2, P3, D3, P4, D4) counts of ``is_edge`` and
        ``valid_ioi`` events during the ``main`` block.
      - Exact accepted ``elapsed_n`` IOI distribution (quantiles, short-IOI share
        ``< 0.85 * true_soa``, true-SOA bin ``[0.85, 1.15] * true_soa``,
        long-IOI bin ``> 1.15 * true_soa``).
      - Decomposition of excitatory drive entering ``PFC`` at intact ``p4``
        (``FF(FEF->PFC)``, ``err_pos``, ``err_neg``, ``nmda_pfc`` mean per neuron).
      - Per-seed ``p4 PFC E`` firing rate min/mean/max/SD.
    """
    if arm not in OGLO5_STAGE3_ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    validate_oglo5_dev_seeds(seeds)
    cfg = OGLO5_STAGE3_ARMS[arm]

    import jax
    import jax.numpy as jnp

    from run_fixation_glo_orig_mechanistic_full288_v1 import FROZEN_R

    t0 = time.perf_counter()
    S = len(seeds)
    n_areas = len(AREAS_5)
    dt_ms_val = 2.0
    slot_dur_s = float(cfg["slot_dur_s"])
    true_soa_s = 2.0 * slot_dur_s
    t_p = int(round(slot_dur_s * 1000.0 / dt_ms_val))
    delay_steps = max(1, int(round(10.0 / dt_ms_val)))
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
    dec_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    rate_gain = jnp.float32(1.0 / (0.008 * float(dt_ms_val) * float(HALF_L)))
    teo_base = jnp.float32(FROZEN_R["v4_spont_base"])
    bg_j = jnp.float32(FROZEN_R["bg_jump"])
    ton_j = jnp.float32(FROZEN_R["tonic_mv"])
    ext_j = jnp.float32(FROZEN_R["ext_v1_m_gain"])
    err_pfc_g = jnp.float32(ERR_PFC_GAIN_5)
    err_fef_g = jnp.float32(ERR_FEF_GAIN_5)
    nmda_pfc_g = jnp.float32(FROZEN_R["nmda_v4_gain"])
    nmda_fef_g = jnp.float32(FROZEN_R["nmda_v4_gain"] * NMDA_FEF_FACTOR_5)
    gate_th = jnp.float32(FROZEN_R["v4_gate_thresh"])
    u_ms_j = jnp.float32(FROZEN_R["ms_std_u"])
    tau_std_s = 0.65
    inv_tau_std = jnp.float32(1.0 / tau_std_s)
    iti_decay_std = jnp.float32(math.exp(-float(iti_s) / tau_std_s))
    sym_iti_dec = jnp.float32(math.exp(-float(iti_s) / PREV_EV_TAU_S))
    dec_env_dt = jnp.float32(math.exp(-dt_s_f / ENV_TAU_S))
    dec_env_iti = jnp.float32(math.exp(-float(iti_s) / ENV_TAU_S))
    env_rel_th = jnp.float32(ENV_REL_TH)
    divnorm_eps = jnp.float32(DIVNORM_EPS)
    inh_scales = jnp.asarray(INH_SCALES_5, dtype=jnp.float32)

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

    tau_osc = 0.85
    osc_dec_dt = jnp.float32(math.exp(-dt_s_f / tau_osc))
    osc_dec_iti = jnp.float32(math.exp(-float(iti_s) / tau_osc))
    two_pi = jnp.float32(2.0 * math.pi)
    adaptive_ioi = bool(cfg["adaptive_ioi"])
    use_sin_gate = bool(cfg["use_sin_gate"])
    t_init_j = jnp.float32(cfg["t_init_s"])

    on_th = jnp.float32(SCHMITT_ON_TH)
    off_th = jnp.float32(SCHMITT_OFF_TH)
    sustain_s = jnp.float32(SCHMITT_SUSTAIN_S)
    refr_s = jnp.float32(SCHMITT_REFR_S)
    ioi_min = jnp.float32(SCHMITT_IOI_MIN_S)
    ioi_max = jnp.float32(SCHMITT_IOI_MAX_S)
    eta_t = jnp.float32(SCHMITT_ETA_T)

    pred_sum_th = jnp.float32(PRED_SUM_TH)
    drive_gain = jnp.float32(M2_DRIVE_GAIN)
    amp_th = jnp.float32(ENV_FLOOR_TH)
    cos_th = jnp.float32(M2_COS_TH)
    neg_gain = jnp.float32(M2_NEG_GAIN)
    quad_gain = jnp.float32(QUAD_GAIN)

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
        return v, ref, ga, gpv, gsst, gn, sp_e, sp.astype(jnp.float32)

    @jax.jit
    def _run_blk(init_state, W_p_init, osc_init, seq_idx, key_base):
        def _run_slot(state, osc_st, u_ab_slot, pred_ab, key_slot):
            def _step(carry, xs):
                (
                    vs, refs, gas, gpvs, gssts, gns, x_std, x_ms, z1, z2, ff_bufs, fb_bufs, r_teo_ab,
                    ox, oy, prev_ev, amp_env, t_hat, elapsed, on_dur, schmitt_hi,
                ) = carry
                u_ab, t_idx = xs
                ks = jax.random.split(jax.random.fold_in(key_slot, t_idx), n_areas)

                x_std_n = jnp.clip(x_std + (jnp.float32(1.0) - x_std) * (dt_s * inv_tau_std) - jnp.float32(0.35) * u_ab * x_std * dt_s * jnp.float32(3.5), 0.20, 1.0)
                eff_ab = u_ab * x_std_n
                ext_v1_m = jnp.concatenate([jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 0:1], (S, HALF_L)), jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 1:2], (S, HALF_L))], axis=1)

                teo_sd = ff_bufs[2, :, 0, :]
                teo_ab_inst = jnp.stack([teo_sd[:, :HALF_L].sum(axis=1), teo_sd[:, HALF_L:].sum(axis=1)], axis=1) * rate_gain
                r_teo_ab_n = dec_read * r_teo_ab + (jnp.float32(1.0) - dec_read) * teo_ab_inst
                teo_ev = jnp.maximum(jnp.float32(0.0), r_teo_ab_n - teo_base)
                ev_sum = teo_ev[:, 0:1] + teo_ev[:, 1:2]
                rteo_n = teo_ev / (jnp.float32(0.35) + jnp.float32(0.65) * ev_sum)
                gate_pos = (ev_sum > gate_th).astype(jnp.float32)

                drv_sl = jnp.einsum("si,sij->sj", rteo_n * gate_pos, w_dict["W_teo_trace"])
                z1_inf = c3_alpha * drv_sl * c3_t1
                z2_inf = c3_beta * c3_t2 * z1_inf
                z1_n = jnp.clip(z1_inf + (z1 - z1_inf) * c3_e1_dt, 0.0, 1.0)
                z2_n = jnp.clip(z2_inf + (z2 - z2_inf) * c3_e2_dt + c3_coef_dt * (z1 - z1_inf), 0.0, 1.0)

                elapsed_n = elapsed + dt_s
                ev0 = ev_sum[:, 0]
                is_low = ev0 < off_th
                is_high = ev0 > on_th
                # Stage 4 strict_on_dur_reset = True
                on_dur_n = jnp.where(is_high, on_dur + dt_s, jnp.float32(0.0))
                schmitt_base = jnp.where(is_low, jnp.float32(0.0), schmitt_hi)
                is_edge = (schmitt_base <= 0.5) & (on_dur_n >= sustain_s) & (elapsed_n >= refr_s)
                schmitt_hi_n = jnp.where(is_edge, jnp.float32(1.0), schmitt_base)
                ioi_pre_reset = elapsed_n
                valid_ioi = is_edge & (elapsed_n >= ioi_min) & (elapsed_n <= ioi_max)
                if adaptive_ioi:
                    t_hat_n = jnp.where(valid_ioi, (jnp.float32(1.0) - eta_t) * t_hat + eta_t * elapsed_n, t_hat)
                else:
                    t_hat_n = t_hat
                elapsed_n = jnp.where(is_edge, jnp.float32(0.0), elapsed_n)

                d_on = gate_pos[:, 0] * jnp.maximum(jnp.float32(0.0), ev0 - prev_ev)
                omega_n = two_pi / jnp.maximum(t_hat_n, jnp.float32(0.25))
                ang_dt = omega_n * dt_s
                osc_c_dt = osc_dec_dt * jnp.cos(ang_dt)
                osc_s_dt = osc_dec_dt * jnp.sin(ang_dt)
                if adaptive_ioi:
                    ox_rot = osc_c_dt * ox - osc_s_dt * oy
                    oy_rot = osc_s_dt * ox + osc_c_dt * oy
                    phi0 = omega_n * sustain_s
                    ox_reset = drive_gain * jnp.cos(phi0)
                    oy_reset = drive_gain * jnp.sin(phi0)
                    ox_n = jnp.where(is_edge, ox_reset, ox_rot)
                    oy_n = jnp.where(is_edge, oy_reset, oy_rot)
                else:
                    ox_n = osc_c_dt * ox - osc_s_dt * oy + drive_gain * d_on
                    oy_n = osc_s_dt * ox + osc_c_dt * oy
                prev_ev_n = ev0

                amp = jnp.sqrt(ox_n * ox_n + oy_n * oy_n)
                amp_env_n = dec_env_dt * amp_env + (jnp.float32(1.0) - dec_env_dt) * amp
                eff_amp_th = jnp.maximum(amp_th, env_rel_th * amp_env_n)
                env_ok = (amp > eff_amp_th).astype(jnp.float32)[:, None]
                pred_sum = pred_ab[:, 0:1] + pred_ab[:, 1:2]
                pred_active = (pred_sum > pred_sum_th).astype(jnp.float32)
                proj = (oy_n if use_sin_gate else ox_n) / jnp.maximum(amp, jnp.float32(1e-6))
                phase_ok = (proj > cos_th).astype(jnp.float32)[:, None]
                gate_neg = pred_active * env_ok * phase_ok

                err_pos = gate_pos * jnp.maximum(jnp.float32(0.0), rteo_n - pred_ab)
                err_neg_raw = jnp.maximum(jnp.float32(0.0), pred_ab - rteo_n)
                err_neg = gate_neg * neg_gain * quad_gain * (err_neg_raw * err_neg_raw)
                err_ab = err_pos + err_neg

                err_pos_pfc = err_pfc_g * c_ampa * jnp.einsum("si,sij->sj", err_pos, w_dict["W_err_pfc"])
                err_neg_pfc = err_pfc_g * c_ampa * jnp.einsum("si,sij->sj", err_neg, w_dict["W_err_pfc"])
                err_pfc = err_pos_pfc + err_neg_pfc
                err_fef = err_fef_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, w_dict["W_err_fef"])
                nmda_pfc = nmda_pfc_g * c_nmda * jnp.einsum("si,sij->sj", rteo_n, w_dict["W_teo_pfc_nmda"])
                nmda_fef = nmda_fef_g * c_nmda * jnp.einsum("si,sij->sj", rteo_n, w_dict["W_teo_fef_nmda"])
                ff_pfc = jnp.einsum("si,sij->sj", ff_bufs[3, :, 0, :], w_dict["W_ff"][3])
                z_nmda = jnp.zeros((S, 2 * N_L), jnp.float32)

                sp_e_list, sp_all_list = [], []
                v_list, r_list, ga_list, gpv_list, gsst_list, gn_list = [], [], [], [], [], []
                for ai in range(n_areas):
                    if ai == 0:
                        ext_m = ext_v1_m
                        ext_sd = jnp.einsum("si,sij->sj", fb_bufs[0, :, 0, :], w_dict["W_fb"][0])
                        nmda_sd = z_nmda
                        ms_arg = x_ms
                    elif ai < 3:
                        ext_m = jnp.einsum("si,sij->sj", ff_bufs[ai - 1, :, 0, :], w_dict["W_ff"][ai - 1])
                        ext_sd = jnp.einsum("si,sij->sj", fb_bufs[ai, :, 0, :], w_dict["W_fb"][ai])
                        nmda_sd = z_nmda
                        ms_arg = None
                    elif ai == 3:
                        ext_m = jnp.einsum("si,sij->sj", ff_bufs[2, :, 0, :], w_dict["W_ff"][2])
                        ext_sd = jnp.einsum("si,sij->sj", fb_bufs[3, :, 0, :], w_dict["W_fb"][3]) + err_fef
                        nmda_sd = nmda_fef
                        ms_arg = None
                    else:
                        ext_m = ff_pfc
                        ext_sd = err_pfc
                        nmda_sd = nmda_pfc
                        ms_arg = None

                    v_i, r_i, ga_i, gpv_i, gsst_i, gn_i, sp_e_i, sp_all_i = _area_step(
                        vs[ai], refs[ai], gas[ai], gpvs[ai], gssts[ai], gns[ai],
                        ext_m, ext_sd, nmda_sd,
                        w_dict["W_ee_all"][ai], w_dict["W_epv_all"][ai], w_dict["W_esst_all"][ai],
                        w_dict["W_pve_all"][ai], w_dict["W_sste_all"][ai],
                        ks[ai], inh_scales[ai], ms_scale_ab=ms_arg,
                    )
                    v_list.append(v_i)
                    r_list.append(r_i)
                    ga_list.append(ga_i)
                    gpv_list.append(gpv_i)
                    gsst_list.append(gsst_i)
                    gn_list.append(gn_i)
                    sp_e_list.append(sp_e_i)
                    sp_all_list.append(sp_all_i)

                m_rate_ab = jnp.stack([jnp.mean(sp_e_list[0][:, :HALF_L], axis=1), jnp.mean(sp_e_list[0][:, HALF_L:N_L], axis=1)], axis=1)
                x_ms_n = jnp.clip(x_ms + (jnp.float32(1.0) - x_ms) * (dt_s * inv_tau_std) - u_ms_j * m_rate_ab * x_ms, 0.15, 1.0)
                new_ff = jnp.stack([sp_e_list[ai][:, N_L : 2 * N_L] for ai in range(n_areas - 1)], axis=0)[:, :, None, :]
                new_fb = jnp.stack([sp_e_list[ai + 1][:, 2 * N_L : 3 * N_L] for ai in range(n_areas - 1)], axis=0)[:, :, None, :]
                ff_bufs_n = jnp.concatenate([ff_bufs[:, :, 1:, :], new_ff], axis=2)
                fb_bufs_n = jnp.concatenate([fb_bufs[:, :, 1:, :], new_fb], axis=2)

                next_carry = (
                    jnp.stack(v_list, axis=0), jnp.stack(r_list, axis=0), jnp.stack(ga_list, axis=0),
                    jnp.stack(gpv_list, axis=0), jnp.stack(gsst_list, axis=0), jnp.stack(gn_list, axis=0),
                    x_std_n, x_ms_n, z1_n, z2_n, ff_bufs_n, fb_bufs_n, r_teo_ab_n,
                    ox_n, oy_n, prev_ev_n, amp_env_n, t_hat_n, elapsed_n, on_dur_n, schmitt_hi_n,
                )
                obs = (
                    jnp.concatenate(sp_all_list, axis=1),
                    rteo_n,
                    gate_pos[:, 0],
                    is_edge.astype(jnp.float32),
                    valid_ioi.astype(jnp.float32),
                    ioi_pre_reset,
                    t_hat_n,
                    jnp.mean(ff_pfc, axis=1),
                    jnp.mean(err_pos_pfc, axis=1),
                    jnp.mean(err_neg_pfc, axis=1),
                    jnp.mean(nmda_pfc, axis=1),
                    ev0,
                )
                return next_carry, obs

            carry_in = (*state, *osc_st)
            carry_out, obs_out = jax.lax.scan(_step, carry_in, (u_ab_slot, jnp.arange(t_p, dtype=jnp.int32)))
            return carry_out[:13], carry_out[13:], obs_out

        def _do_one_slot(st, W_p, osc, u_sl, sk):
            z2_pre = st[9]
            h_raw = jnp.exp(-0.5 * ((z2_pre - c3_theta) / c3_sigma) ** 2) * (z2_pre > c3_gate)
            h_use = h_raw / (jnp.linalg.norm(h_raw, axis=1, keepdims=True) + divnorm_eps)
            pred = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_use), 0.0, 1.5)
            st_o, osc_o, (sp_t, rteo_h, gp_h, edge_h, vioi_h, ioi_h, th_h, ffp_h, epp_h, enp_h, nmp_h, ev0_h) = _run_slot(st, osc, u_sl, pred, sk)
            r_sl = jnp.mean(rteo_h[t_skip:], axis=0)
            do_u = jnp.mean(gp_h[t_skip:]) > 0.25
            dw = jnp.float32(0.30) * jnp.einsum("sc,sr->scr", r_sl - pred, h_use) - jnp.float32(0.01) * (W_p * h_use[:, None, :])
            W_n = jnp.where(do_u, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
            r_mean = jnp.mean(sp_t, axis=0) * jnp.float32(500.0)
            # Record first valid IOI per slot (mean over valid steps) and counts
            n_edge_sl = jnp.sum(edge_h, axis=0)
            n_vioi_sl = jnp.sum(vioi_h, axis=0)
            ioi_sum_sl = jnp.sum(ioi_h * vioi_h, axis=0)
            return (
                st_o,
                W_n,
                osc_o,
                (
                    r_mean,
                    n_edge_sl,
                    n_vioi_sl,
                    ioi_sum_sl,
                    jnp.mean(th_h, axis=0),
                    jnp.mean(ffp_h, axis=0),
                    jnp.mean(epp_h, axis=0),
                    jnp.mean(enp_h, axis=0),
                    jnp.mean(nmp_h, axis=0),
                    jnp.min(ev0_h, axis=0),
                    jnp.max(ev0_h, axis=0),
                ),
            )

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
                u_sl = drv_lut[seq_s[:, spos]].transpose(1, 0, 2) if is_stim else drv_d_b
                st, W_p, osc, o_sl = _do_one_slot(st, W_p, osc, u_sl, ks[sl_i])
                outs.append(o_sl)

            x_n = jnp.float32(1.0) - (jnp.float32(1.0) - st[6]) * iti_decay_std
            xm_n = jnp.float32(1.0) - (jnp.float32(1.0) - st[7]) * iti_decay_std
            z1_n = st[8] * c3_e1_iti
            z2_n = jnp.clip(st[9] * c3_e2_iti + c3_coef_iti * st[8], 0.0, 1.0)
            r_teo_n = st[12] * sym_iti_dec
            st = (*st[:6], x_n, xm_n, z1_n, z2_n, st[10], st[11], r_teo_n)

            ox_i, oy_i, prev_ev_i, env_i, th_i, el_i, od_i, sh_i = osc
            ang_iti = (two_pi / jnp.maximum(th_i, jnp.float32(0.25))) * iti_j
            osc_c_iti = osc_dec_iti * jnp.cos(ang_iti)
            osc_s_iti = osc_dec_iti * jnp.sin(ang_iti)
            ox_n = osc_c_iti * ox_i - osc_s_iti * oy_i
            oy_n = osc_s_iti * ox_i + osc_c_iti * oy_i
            prev_ev_n = prev_ev_i * sym_iti_dec
            env_n = env_i * dec_env_iti
            el_n = el_i + iti_j
            stacked = tuple(jnp.stack([outs[i][k] for i in range(9)], axis=0) for k in range(len(outs[0])))
            return (st, W_p, (ox_n, oy_n, prev_ev_n, env_n, th_i, el_n, jnp.float32(0.0) * od_i, jnp.float32(0.0) * sh_i)), stacked

        (st_e, W_e, osc_e), obs_all = jax.lax.scan(
            _trial,
            (init_state, W_p_init, osc_init),
            (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32)),
        )
        return st_e, W_e, osc_e, obs_all

    hab_tok, _ = generate_oglo_12cond_block(seeds, "habituation", n_hab, 101000)
    main_tok, main_om = generate_oglo_12cond_block(seeds, "main", n_main, 102000)

    z_area = jnp.zeros((n_areas, S, N_TOT), dtype=jnp.float32)
    z_g = jnp.zeros((n_areas, S, N_E), dtype=jnp.float32)
    st0 = (
        jnp.full((n_areas, S, N_TOT), -65.0, dtype=jnp.float32),
        jnp.zeros((n_areas, S, N_TOT), dtype=jnp.int32),
        z_area, z_g, z_g, z_g,
        jnp.ones((S, 2), dtype=jnp.float32),
        jnp.ones((S, 2), dtype=jnp.float32),
        jnp.zeros((S, N_TRACE), dtype=jnp.float32),
        jnp.zeros((S, N_TRACE), dtype=jnp.float32),
        jnp.zeros((n_areas - 1, S, delay_steps, N_L), dtype=jnp.float32),
        jnp.zeros((n_areas - 1, S, delay_steps, N_L), dtype=jnp.float32),
        jnp.zeros((S, 2), dtype=jnp.float32),
    )
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    z_s = jnp.zeros((S,), dtype=jnp.float32)
    osc0 = (z_s, z_s, z_s, z_s, jnp.full((S,), t_init_j, dtype=jnp.float32), jnp.full((S,), 10.0, dtype=jnp.float32), z_s, z_s)

    st1, W1, osc1, *_ = _run_blk(st0, W0, osc0, jnp.asarray(hab_tok), jax.random.PRNGKey(1001))
    _, _, _, m_obs = _run_blk(st1, W1, osc1, jnp.asarray(main_tok), jax.random.PRNGKey(1002))

    def _tr(arr, is_4d: bool = False):
        return np.asarray(arr).transpose(2, 0, 1, 3) if is_4d else np.asarray(arr).transpose(2, 0, 1)

    m_rm_n = _tr(m_obs[0], True)
    m_edge = _tr(m_obs[1])   # (S, n_main, 9)
    m_vioi = _tr(m_obs[2])
    m_ioi_sum = _tr(m_obs[3])
    m_th_n = _tr(m_obs[4])
    m_ffp = _tr(m_obs[5])
    m_epp = _tr(m_obs[6])
    m_enp = _tr(m_obs[7])
    m_nmp = _tr(m_obs[8])
    m_ev_min = _tr(m_obs[9])
    m_ev_max = _tr(m_obs[10])
    m_om = main_om.transpose(1, 0)

    slot_names = list(SLOT_NAMES)
    per_slot_diag: dict[str, Any] = {}
    for sl_i, sl_nm in enumerate(slot_names):
        edge_tot = float(np.sum(m_edge[:, :, sl_i]))
        vioi_tot = float(np.sum(m_vioi[:, :, sl_i]))
        ioi_vals = m_ioi_sum[:, :, sl_i][m_vioi[:, :, sl_i] > 0.5] / m_vioi[:, :, sl_i][m_vioi[:, :, sl_i] > 0.5]
        short_mask = ioi_vals < (0.85 * true_soa_s)
        true_mask = (ioi_vals >= 0.85 * true_soa_s) & (ioi_vals <= 1.15 * true_soa_s)
        long_mask = ioi_vals > (1.15 * true_soa_s)
        per_slot_diag[sl_nm] = {
            "total_is_edge": edge_tot,
            "total_valid_ioi": vioi_tot,
            "edge_per_seed_trial": float(edge_tot / (S * n_main)),
            "valid_ioi_mean_s": float(np.mean(ioi_vals)) if ioi_vals.size > 0 else None,
            "valid_ioi_std_s": float(np.std(ioi_vals)) if ioi_vals.size > 0 else None,
            "frac_short_lt_85pct_soa": float(np.mean(short_mask)) if ioi_vals.size > 0 else None,
            "frac_true_85_to_115pct_soa": float(np.mean(true_mask)) if ioi_vals.size > 0 else None,
            "frac_long_gt_115pct_soa": float(np.mean(long_mask)) if ioi_vals.size > 0 else None,
            "ev0_min_mean": float(np.mean(m_ev_min[:, :, sl_i])),
            "ev0_max_mean": float(np.mean(m_ev_max[:, :, sl_i])),
            "frac_ev0_max_gt_on_th": float(np.mean(m_ev_max[:, :, sl_i] > SCHMITT_ON_TH)),
            "frac_ev0_min_lt_off_th": float(np.mean(m_ev_min[:, :, sl_i] < SCHMITT_OFF_TH)),
        }

    # Global accepted IOI distribution across all slots and seeds
    all_vioi = m_vioi > 0.5
    all_ioi_vals = m_ioi_sum[all_vioi] / m_vioi[all_vioi]
    quantiles = (
        {q: float(np.quantile(all_ioi_vals, q_v)) for q, q_v in (("p05", 0.05), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p95", 0.95))}
        if all_ioi_vals.size > 0
        else {}
    )
    hist_edges = [0.35, 0.50, 0.65, 0.80, 0.95, 1.10, 1.25, 1.40, 1.55, 1.80]
    hist_counts, _ = np.histogram(all_ioi_vals, bins=hist_edges) if all_ioi_vals.size > 0 else (np.zeros(len(hist_edges) - 1, dtype=int), None)

    pfc_e_idx = area5_group_indices("PFC", "E")
    p4_pfc_e_per_seed = [
        float(np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT][:, SLOT_P4][:, pfc_e_idx]))
        for si in range(S)
    ]
    p4_currents = {
        "ff_pfc_mean": float(np.mean([np.mean(m_ffp[si, m_om[si] == OMIT_CODE_INTACT, SLOT_P4]) for si in range(S)])),
        "err_pos_pfc_mean": float(np.mean([np.mean(m_epp[si, m_om[si] == OMIT_CODE_INTACT, SLOT_P4]) for si in range(S)])),
        "err_neg_pfc_mean": float(np.mean([np.mean(m_enp[si, m_om[si] == OMIT_CODE_INTACT, SLOT_P4]) for si in range(S)])),
        "nmda_pfc_mean": float(np.mean([np.mean(m_nmp[si, m_om[si] == OMIT_CODE_INTACT, SLOT_P4]) for si in range(S)])),
    }
    t_hat_final = seed_inference([float(np.mean(m_th_n[si, -20:, SLOT_P4])) for si in range(S)], null_value=0.0, metric_kind="contrast")
    p4_pfc_e_stat = seed_inference(p4_pfc_e_per_seed, null_value=0.0, metric_kind="contrast")

    wall = float(time.perf_counter() - t0)
    print(
        f"[DIAG {arm}] {wall:.1f}s | T_hat={t_hat_final['mean']:.3f}s vs true={true_soa_s:.2f}s | "
        f"n_vioi={int(all_ioi_vals.size)} mean_ioi={float(np.mean(all_ioi_vals)):.3f}s | "
        f"short(<0.85*SOA)={float(np.mean(all_ioi_vals < 0.85 * true_soa_s)):.3f} | "
        f"p4_PFC_E={p4_pfc_e_stat['mean']:.2f} (min={min(p4_pfc_e_per_seed):.2f}, max={max(p4_pfc_e_per_seed):.2f})",
        flush=True,
    )
    return {
        "arm": arm,
        "true_soa_s": true_soa_s,
        "wall_clock_s": wall,
        "t_hat_final_s": t_hat_final,
        "t_hat_bias_s": float(t_hat_final["mean"] - true_soa_s),
        "t_hat_rel_bias": float((t_hat_final["mean"] - true_soa_s) / true_soa_s),
        "accepted_ioi_summary": {
            "count": int(all_ioi_vals.size),
            "mean_s": float(np.mean(all_ioi_vals)) if all_ioi_vals.size > 0 else None,
            "std_s": float(np.std(all_ioi_vals)) if all_ioi_vals.size > 0 else None,
            "frac_short_lt_85pct_soa": float(np.mean(all_ioi_vals < 0.85 * true_soa_s)) if all_ioi_vals.size > 0 else None,
            "frac_true_85_to_115pct_soa": float(np.mean((all_ioi_vals >= 0.85 * true_soa_s) & (all_ioi_vals <= 1.15 * true_soa_s))) if all_ioi_vals.size > 0 else None,
            "frac_long_gt_115pct_soa": float(np.mean(all_ioi_vals > 1.15 * true_soa_s)) if all_ioi_vals.size > 0 else None,
            "quantiles_s": quantiles,
            "hist_edges_s": hist_edges,
            "hist_counts": [int(c) for c in hist_counts],
        },
        "per_slot": per_slot_diag,
        "p4_pfc_e_hz": {
            **p4_pfc_e_stat,
            "min": float(min(p4_pfc_e_per_seed)),
            "max": float(max(p4_pfc_e_per_seed)),
        },
        "p4_pfc_excitatory_drive_mean_per_neuron": p4_currents,
    }


STAGE5_ON_TH: float = 0.80
STAGE5_REFR_FRAC: float = 0.55
STAGE5_FF_FEF_PFC: float = 2.35


def run_oglo_5area_stage5_arm(
    arm: str,
    seeds: list[int],
    w_dict: dict[str, Any],
    *,
    n_hab: int = 120,
    n_main: int = 120,
    n_ctrl_warmup: int = 120,
    n_ctrl: int = 120,
    iti_s: float = 2.0,
    on_th_val: float = STAGE5_ON_TH,
    refr_frac_val: float = STAGE5_REFR_FRAC,
    arm_label_override: str | None = None,
) -> dict[str, Any]:
    """Run one 5-area Stage 5 arm with calibrated Schmitt ON_TH & adaptive refractory."""
    if arm not in OGLO5_STAGE3_ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    validate_oglo5_dev_seeds(seeds)
    cfg = OGLO5_STAGE3_ARMS[arm]
    display_arm = arm_label_override if arm_label_override is not None else arm

    import jax
    import jax.numpy as jnp

    from run_fixation_glo_orig_mechanistic_full288_v1 import FROZEN_R

    t0 = time.perf_counter()
    S = len(seeds)
    n_areas = len(AREAS_5)
    dt_ms_val = 2.0
    slot_dur_s = float(cfg["slot_dur_s"])
    true_soa_s = 2.0 * slot_dur_s
    t_p = int(round(slot_dur_s * 1000.0 / dt_ms_val))
    delay_steps = max(1, int(round(10.0 / dt_ms_val)))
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
    dec_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    rate_gain = jnp.float32(1.0 / (0.008 * float(dt_ms_val) * float(HALF_L)))
    teo_base = jnp.float32(FROZEN_R["v4_spont_base"])
    bg_j = jnp.float32(FROZEN_R["bg_jump"])
    ton_j = jnp.float32(FROZEN_R["tonic_mv"])
    ext_j = jnp.float32(FROZEN_R["ext_v1_m_gain"])
    err_pfc_g = jnp.float32(ERR_PFC_GAIN_5)
    err_fef_g = jnp.float32(ERR_FEF_GAIN_5)
    nmda_pfc_g = jnp.float32(FROZEN_R["nmda_v4_gain"])
    nmda_fef_g = jnp.float32(FROZEN_R["nmda_v4_gain"] * NMDA_FEF_FACTOR_5)
    gate_th = jnp.float32(FROZEN_R["v4_gate_thresh"])
    u_ms_j = jnp.float32(FROZEN_R["ms_std_u"])
    tau_std_s = 0.65
    inv_tau_std = jnp.float32(1.0 / tau_std_s)
    iti_decay_std = jnp.float32(math.exp(-float(iti_s) / tau_std_s))
    sym_iti_dec = jnp.float32(math.exp(-float(iti_s) / PREV_EV_TAU_S))
    dec_env_dt = jnp.float32(math.exp(-dt_s_f / ENV_TAU_S))
    dec_env_iti = jnp.float32(math.exp(-float(iti_s) / ENV_TAU_S))
    env_rel_th = jnp.float32(ENV_REL_TH)
    divnorm_eps = jnp.float32(DIVNORM_EPS)
    inh_scales = jnp.asarray(INH_SCALES_5, dtype=jnp.float32)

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

    tau_osc = 0.85
    osc_dec_dt = jnp.float32(math.exp(-dt_s_f / tau_osc))
    osc_dec_iti = jnp.float32(math.exp(-float(iti_s) / tau_osc))
    two_pi = jnp.float32(2.0 * math.pi)
    adaptive_ioi = bool(cfg["adaptive_ioi"])
    use_sin_gate = bool(cfg["use_sin_gate"])
    t_init_j = jnp.float32(cfg["t_init_s"])

    on_th = jnp.float32(on_th_val)
    off_th = jnp.float32(SCHMITT_OFF_TH)
    sustain_s = jnp.float32(SCHMITT_SUSTAIN_S)
    refr_s = jnp.float32(SCHMITT_REFR_S)
    refr_frac = jnp.float32(refr_frac_val)
    ioi_min = jnp.float32(SCHMITT_IOI_MIN_S)
    ioi_max = jnp.float32(SCHMITT_IOI_MAX_S)
    eta_t = jnp.float32(SCHMITT_ETA_T)

    pred_sum_th = jnp.float32(PRED_SUM_TH)
    drive_gain = jnp.float32(M2_DRIVE_GAIN)
    amp_th = jnp.float32(ENV_FLOOR_TH)
    cos_th = jnp.float32(M2_COS_TH)
    neg_gain = jnp.float32(M2_NEG_GAIN)
    quad_gain = jnp.float32(QUAD_GAIN)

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
        return v, ref, ga, gpv, gsst, gn, sp_e, sp.astype(jnp.float32)

    @jax.jit
    def _run_blk(init_state, W_p_init, osc_init, seq_idx, key_base):
        def _run_slot(state, osc_st, u_ab_slot, pred_ab, key_slot):
            def _step(carry, xs):
                (
                    vs, refs, gas, gpvs, gssts, gns, x_std, x_ms, z1, z2, ff_bufs, fb_bufs, r_teo_ab,
                    ox, oy, prev_ev, amp_env, t_hat, elapsed, on_dur, schmitt_hi,
                ) = carry
                u_ab, t_idx = xs
                ks = jax.random.split(jax.random.fold_in(key_slot, t_idx), n_areas)

                x_std_n = jnp.clip(x_std + (jnp.float32(1.0) - x_std) * (dt_s * inv_tau_std) - jnp.float32(0.35) * u_ab * x_std * dt_s * jnp.float32(3.5), 0.20, 1.0)
                eff_ab = u_ab * x_std_n
                ext_v1_m = jnp.concatenate([jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 0:1], (S, HALF_L)), jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 1:2], (S, HALF_L))], axis=1)

                teo_sd = ff_bufs[2, :, 0, :]
                teo_ab_inst = jnp.stack([teo_sd[:, :HALF_L].sum(axis=1), teo_sd[:, HALF_L:].sum(axis=1)], axis=1) * rate_gain
                r_teo_ab_n = dec_read * r_teo_ab + (jnp.float32(1.0) - dec_read) * teo_ab_inst
                teo_ev = jnp.maximum(jnp.float32(0.0), r_teo_ab_n - teo_base)
                ev_sum = teo_ev[:, 0:1] + teo_ev[:, 1:2]
                rteo_n = teo_ev / (jnp.float32(0.35) + jnp.float32(0.65) * ev_sum)
                gate_pos = (ev_sum > gate_th).astype(jnp.float32)

                drv_sl = jnp.einsum("si,sij->sj", rteo_n * gate_pos, w_dict["W_teo_trace"])
                z1_inf = c3_alpha * drv_sl * c3_t1
                z2_inf = c3_beta * c3_t2 * z1_inf
                z1_n = jnp.clip(z1_inf + (z1 - z1_inf) * c3_e1_dt, 0.0, 1.0)
                z2_n = jnp.clip(z2_inf + (z2 - z2_inf) * c3_e2_dt + c3_coef_dt * (z1 - z1_inf), 0.0, 1.0)

                elapsed_n = elapsed + dt_s
                ev0 = ev_sum[:, 0]
                is_low = ev0 < off_th
                is_high = ev0 > on_th
                on_dur_n = jnp.where(is_high, on_dur + dt_s, jnp.float32(0.0))
                schmitt_base = jnp.where(is_low, jnp.float32(0.0), schmitt_hi)
                refr_eff = jnp.maximum(refr_s, refr_frac * t_hat) if adaptive_ioi else refr_s
                is_edge = (schmitt_base <= 0.5) & (on_dur_n >= sustain_s) & (elapsed_n >= refr_eff)
                schmitt_hi_n = jnp.where(is_edge, jnp.float32(1.0), schmitt_base)
                ioi_pre_reset = elapsed_n
                valid_ioi = is_edge & (elapsed_n >= ioi_min) & (elapsed_n <= ioi_max)
                if adaptive_ioi:
                    t_hat_n = jnp.where(valid_ioi, (jnp.float32(1.0) - eta_t) * t_hat + eta_t * elapsed_n, t_hat)
                else:
                    t_hat_n = t_hat
                elapsed_n = jnp.where(is_edge, jnp.float32(0.0), elapsed_n)

                d_on = gate_pos[:, 0] * jnp.maximum(jnp.float32(0.0), ev0 - prev_ev)
                omega_n = two_pi / jnp.maximum(t_hat_n, jnp.float32(0.25))
                ang_dt = omega_n * dt_s
                osc_c_dt = osc_dec_dt * jnp.cos(ang_dt)
                osc_s_dt = osc_dec_dt * jnp.sin(ang_dt)
                if adaptive_ioi:
                    ox_rot = osc_c_dt * ox - osc_s_dt * oy
                    oy_rot = osc_s_dt * ox + osc_c_dt * oy
                    phi0 = omega_n * sustain_s
                    ox_reset = drive_gain * jnp.cos(phi0)
                    oy_reset = drive_gain * jnp.sin(phi0)
                    ox_n = jnp.where(is_edge, ox_reset, ox_rot)
                    oy_n = jnp.where(is_edge, oy_reset, oy_rot)
                else:
                    ox_n = osc_c_dt * ox - osc_s_dt * oy + drive_gain * d_on
                    oy_n = osc_s_dt * ox + osc_c_dt * oy
                prev_ev_n = ev0

                amp = jnp.sqrt(ox_n * ox_n + oy_n * oy_n)
                amp_env_n = dec_env_dt * amp_env + (jnp.float32(1.0) - dec_env_dt) * amp
                eff_amp_th = jnp.maximum(amp_th, env_rel_th * amp_env_n)
                env_ok = (amp > eff_amp_th).astype(jnp.float32)[:, None]
                pred_sum = pred_ab[:, 0:1] + pred_ab[:, 1:2]
                pred_active = (pred_sum > pred_sum_th).astype(jnp.float32)
                proj = (oy_n if use_sin_gate else ox_n) / jnp.maximum(amp, jnp.float32(1e-6))
                phase_ok = (proj > cos_th).astype(jnp.float32)[:, None]
                gate_neg = pred_active * env_ok * phase_ok

                err_pos = gate_pos * jnp.maximum(jnp.float32(0.0), rteo_n - pred_ab)
                err_neg_raw = jnp.maximum(jnp.float32(0.0), pred_ab - rteo_n)
                err_neg = gate_neg * neg_gain * quad_gain * (err_neg_raw * err_neg_raw)
                err_ab = err_pos + err_neg

                err_pfc = err_pfc_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, w_dict["W_err_pfc"])
                err_fef = err_fef_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, w_dict["W_err_fef"])
                nmda_pfc = nmda_pfc_g * c_nmda * jnp.einsum("si,sij->sj", rteo_n, w_dict["W_teo_pfc_nmda"])
                nmda_fef = nmda_fef_g * c_nmda * jnp.einsum("si,sij->sj", rteo_n, w_dict["W_teo_fef_nmda"])
                z_nmda = jnp.zeros((S, 2 * N_L), jnp.float32)

                sp_e_list, sp_all_list = [], []
                v_list, r_list, ga_list, gpv_list, gsst_list, gn_list = [], [], [], [], [], []
                for ai in range(n_areas):
                    if ai == 0:
                        ext_m = ext_v1_m
                        ext_sd = jnp.einsum("si,sij->sj", fb_bufs[0, :, 0, :], w_dict["W_fb"][0])
                        nmda_sd = z_nmda
                        ms_arg = x_ms
                    elif ai < 3:
                        ext_m = jnp.einsum("si,sij->sj", ff_bufs[ai - 1, :, 0, :], w_dict["W_ff"][ai - 1])
                        ext_sd = jnp.einsum("si,sij->sj", fb_bufs[ai, :, 0, :], w_dict["W_fb"][ai])
                        nmda_sd = z_nmda
                        ms_arg = None
                    elif ai == 3:
                        ext_m = jnp.einsum("si,sij->sj", ff_bufs[2, :, 0, :], w_dict["W_ff"][2])
                        ext_sd = jnp.einsum("si,sij->sj", fb_bufs[3, :, 0, :], w_dict["W_fb"][3]) + err_fef
                        nmda_sd = nmda_fef
                        ms_arg = None
                    else:
                        ext_m = jnp.einsum("si,sij->sj", ff_bufs[3, :, 0, :], w_dict["W_ff"][3])
                        ext_sd = err_pfc
                        nmda_sd = nmda_pfc
                        ms_arg = None

                    v_i, r_i, ga_i, gpv_i, gsst_i, gn_i, sp_e_i, sp_all_i = _area_step(
                        vs[ai], refs[ai], gas[ai], gpvs[ai], gssts[ai], gns[ai],
                        ext_m, ext_sd, nmda_sd,
                        w_dict["W_ee_all"][ai], w_dict["W_epv_all"][ai], w_dict["W_esst_all"][ai],
                        w_dict["W_pve_all"][ai], w_dict["W_sste_all"][ai],
                        ks[ai], inh_scales[ai], ms_scale_ab=ms_arg,
                    )
                    v_list.append(v_i)
                    r_list.append(r_i)
                    ga_list.append(ga_i)
                    gpv_list.append(gpv_i)
                    gsst_list.append(gsst_i)
                    gn_list.append(gn_i)
                    sp_e_list.append(sp_e_i)
                    sp_all_list.append(sp_all_i)

                m_rate_ab = jnp.stack([jnp.mean(sp_e_list[0][:, :HALF_L], axis=1), jnp.mean(sp_e_list[0][:, HALF_L:N_L], axis=1)], axis=1)
                x_ms_n = jnp.clip(x_ms + (jnp.float32(1.0) - x_ms) * (dt_s * inv_tau_std) - u_ms_j * m_rate_ab * x_ms, 0.15, 1.0)
                new_ff = jnp.stack([sp_e_list[ai][:, N_L : 2 * N_L] for ai in range(n_areas - 1)], axis=0)[:, :, None, :]
                new_fb = jnp.stack([sp_e_list[ai + 1][:, 2 * N_L : 3 * N_L] for ai in range(n_areas - 1)], axis=0)[:, :, None, :]
                ff_bufs_n = jnp.concatenate([ff_bufs[:, :, 1:, :], new_ff], axis=2)
                fb_bufs_n = jnp.concatenate([fb_bufs[:, :, 1:, :], new_fb], axis=2)

                next_carry = (
                    jnp.stack(v_list, axis=0), jnp.stack(r_list, axis=0), jnp.stack(ga_list, axis=0),
                    jnp.stack(gpv_list, axis=0), jnp.stack(gsst_list, axis=0), jnp.stack(gn_list, axis=0),
                    x_std_n, x_ms_n, z1_n, z2_n, ff_bufs_n, fb_bufs_n, r_teo_ab_n,
                    ox_n, oy_n, prev_ev_n, amp_env_n, t_hat_n, elapsed_n, on_dur_n, schmitt_hi_n,
                )
                obs = (
                    jnp.concatenate(sp_all_list, axis=1),
                    rteo_n,
                    gate_pos[:, 0],
                    gate_neg[:, 0],
                    t_hat_n,
                    valid_ioi.astype(jnp.float32),
                    ioi_pre_reset,
                )
                return next_carry, obs

            carry_in = (*state, *osc_st)
            carry_out, obs_out = jax.lax.scan(_step, carry_in, (u_ab_slot, jnp.arange(t_p, dtype=jnp.int32)))
            return carry_out[:13], carry_out[13:], obs_out

        def _do_one_slot(st, W_p, osc, u_sl, sk):
            z2_pre = st[9]
            h_raw = jnp.exp(-0.5 * ((z2_pre - c3_theta) / c3_sigma) ** 2) * (z2_pre > c3_gate)
            h_use = h_raw / (jnp.linalg.norm(h_raw, axis=1, keepdims=True) + divnorm_eps)
            pred = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_use), 0.0, 1.5)
            st_o, osc_o, (sp_t, rteo_h, gp_h, gn_h, th_h, vioi_h, ioi_h) = _run_slot(st, osc, u_sl, pred, sk)
            r_sl = jnp.mean(rteo_h[t_skip:], axis=0)
            do_u = jnp.mean(gp_h[t_skip:]) > 0.25
            dw = jnp.float32(0.30) * jnp.einsum("sc,sr->scr", r_sl - pred, h_use) - jnp.float32(0.01) * (W_p * h_use[:, None, :])
            W_n = jnp.where(do_u, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
            r_mean = jnp.mean(sp_t, axis=0) * jnp.float32(500.0)
            return st_o, W_n, osc_o, (r_mean, jnp.mean(gn_h, axis=0), jnp.mean(th_h, axis=0), jnp.sum(vioi_h, axis=0), jnp.sum(ioi_h * vioi_h, axis=0))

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
                u_sl = drv_lut[seq_s[:, spos]].transpose(1, 0, 2) if is_stim else drv_d_b
                st, W_p, osc, o_sl = _do_one_slot(st, W_p, osc, u_sl, ks[sl_i])
                outs.append(o_sl)

            x_n = jnp.float32(1.0) - (jnp.float32(1.0) - st[6]) * iti_decay_std
            xm_n = jnp.float32(1.0) - (jnp.float32(1.0) - st[7]) * iti_decay_std
            z1_n = st[8] * c3_e1_iti
            z2_n = jnp.clip(st[9] * c3_e2_iti + c3_coef_iti * st[8], 0.0, 1.0)
            r_teo_n = st[12] * sym_iti_dec
            st = (*st[:6], x_n, xm_n, z1_n, z2_n, st[10], st[11], r_teo_n)

            ox_i, oy_i, prev_ev_i, env_i, th_i, el_i, od_i, sh_i = osc
            ang_iti = (two_pi / jnp.maximum(th_i, jnp.float32(0.25))) * iti_j
            osc_c_iti = osc_dec_iti * jnp.cos(ang_iti)
            osc_s_iti = osc_dec_iti * jnp.sin(ang_iti)
            ox_n = osc_c_iti * ox_i - osc_s_iti * oy_i
            oy_n = osc_s_iti * ox_i + osc_c_iti * oy_i
            prev_ev_n = prev_ev_i * sym_iti_dec
            env_n = env_i * dec_env_iti
            el_n = el_i + iti_j
            stacked = tuple(jnp.stack([outs[i][k] for i in range(9)], axis=0) for k in range(len(outs[0])))
            return (st, W_p, (ox_n, oy_n, prev_ev_n, env_n, th_i, el_n, jnp.float32(0.0) * od_i, jnp.float32(0.0) * sh_i)), stacked

        (st_e, W_e, osc_e), obs_all = jax.lax.scan(
            _trial,
            (init_state, W_p_init, osc_init),
            (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32)),
        )
        return st_e, W_e, osc_e, obs_all

    hab_tok, _ = generate_oglo_12cond_block(seeds, "habituation", n_hab, 101000)
    main_tok, main_om = generate_oglo_12cond_block(seeds, "main", n_main, 102000)
    cw_tok, _ = generate_oglo_12cond_block(seeds, "ctrl_warmup", n_ctrl_warmup, 103100)
    ctrl_tok, ctrl_om = generate_oglo_12cond_block(seeds, "ctrl", n_ctrl, 103200)

    z_area = jnp.zeros((n_areas, S, N_TOT), dtype=jnp.float32)
    z_g = jnp.zeros((n_areas, S, N_E), dtype=jnp.float32)
    st0 = (
        jnp.full((n_areas, S, N_TOT), -65.0, dtype=jnp.float32),
        jnp.zeros((n_areas, S, N_TOT), dtype=jnp.int32),
        z_area, z_g, z_g, z_g,
        jnp.ones((S, 2), dtype=jnp.float32),
        jnp.ones((S, 2), dtype=jnp.float32),
        jnp.zeros((S, N_TRACE), dtype=jnp.float32),
        jnp.zeros((S, N_TRACE), dtype=jnp.float32),
        jnp.zeros((n_areas - 1, S, delay_steps, N_L), dtype=jnp.float32),
        jnp.zeros((n_areas - 1, S, delay_steps, N_L), dtype=jnp.float32),
        jnp.zeros((S, 2), dtype=jnp.float32),
    )
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    z_s = jnp.zeros((S,), dtype=jnp.float32)
    osc0 = (z_s, z_s, z_s, z_s, jnp.full((S,), t_init_j, dtype=jnp.float32), jnp.full((S,), 10.0, dtype=jnp.float32), z_s, z_s)

    st1, W1, osc1, *_ = _run_blk(st0, W0, osc0, jnp.asarray(hab_tok), jax.random.PRNGKey(1001))
    _, _, _, m_obs = _run_blk(st1, W1, osc1, jnp.asarray(main_tok), jax.random.PRNGKey(1002))
    stc1, Wc1, oscc1, *_ = _run_blk(st0, W0, osc0, jnp.asarray(cw_tok), jax.random.PRNGKey(1101))
    _, _, _, c_obs = _run_blk(stc1, Wc1, oscc1, jnp.asarray(ctrl_tok), jax.random.PRNGKey(1102))

    def _tr(arr, is_4d: bool = False):
        return np.asarray(arr).transpose(2, 0, 1, 3) if is_4d else np.asarray(arr).transpose(2, 0, 1)

    m_rm_n, c_rm_n = _tr(m_obs[0], True), _tr(c_obs[0], True)
    m_gn_n = _tr(m_obs[1])
    m_th_n = _tr(m_obs[2])
    m_vioi = _tr(m_obs[3])
    m_ioi_sum = _tr(m_obs[4])
    m_om = main_om.transpose(1, 0)
    c_om = ctrl_om.transpose(1, 0)
    w_err_pfc_np = np.asarray(w_dict["W_err_pfc"])
    tgt_masks = [np.sum(np.abs(w_err_pfc_np[si]), axis=0) > 1e-6 for si in range(S)]
    pfc_sd_start = 4 * N_TOT + N_L

    def _seed_stat(vals: list[float]) -> dict[str, Any]:
        return seed_inference(vals, null_value=0.0, metric_kind="contrast")

    p_slots = [SLOT_P1, SLOT_P2, SLOT_P3, SLOT_P4]
    mean_rates_active_p1p4, mean_rates_intact_p4, mean_rates_by_pos_intact_hz = {}, {}, {}
    p4_intact_e_per_seed: dict[str, dict[str, Any]] = {}
    for a in AREAS_5:
        idx_e = area5_group_indices(a, "E")
        mean_rates_active_p1p4[a] = _seed_stat([
            float(np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT][:, p_slots][:, :, idx_e]))
            for si in range(S)
        ])
        mean_rates_by_pos_intact_hz[a] = {
            p_nm: float(np.mean([
                np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT][:, sl_i][:, idx_e])
                for si in range(S)
            ]))
            for p_nm, sl_i in zip(("p1", "p2", "p3", "p4"), p_slots)
        }
        p4_e_vals = [
            float(np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT][:, SLOT_P4][:, idx_e]))
            for si in range(S)
        ]
        p4_intact_e_per_seed[a] = {
            "per_seed": p4_e_vals,
            "min": float(min(p4_e_vals)),
            "mean": float(np.mean(p4_e_vals)),
            "max": float(max(p4_e_vals)),
            "n_gt_20_hz": int(sum(1 for v in p4_e_vals if v > 20.0)),
        }
        mean_rates_intact_p4[a] = {
            g: float(np.mean([
                np.mean(m_rm_n[si, m_om[si] == OMIT_CODE_INTACT][:, SLOT_P4][:, area5_group_indices(a, g)])
                for si in range(S)
            ]))
            for g in ("E", "PV", "SST")
        }

    t_hat_final = _seed_stat([float(np.mean(m_th_n[si, -20:, SLOT_P4])) for si in range(S)])
    all_vioi = m_vioi > 0.5
    all_ioi_vals = m_ioi_sum[all_vioi] / m_vioi[all_vioi] if np.any(all_vioi) else np.array([], dtype=np.float64)
    short_ioi_frac = float(np.mean(all_ioi_vals < 0.85 * true_soa_s)) if all_ioi_vals.size > 0 else 0.0

    fx_gate, fa_delay_gate, omit_gate_all = [], [], []
    for si in range(S):
        m_int = m_om[si] == OMIT_CODE_INTACT
        fx_gate.append(float(np.mean(m_gn_n[si, m_int, SLOT_FX])))
        fa_delay_gate.append(float(np.mean(m_gn_n[si, m_int][:, [SLOT_D1, SLOT_D2, SLOT_D3]])))
        omit_gate_all.append(float(np.mean([
            float(np.mean(m_gn_n[si, m_om[si] == oc, sl]))
            for oc, sl in ((OMIT_CODE_P2, SLOT_P2), (OMIT_CODE_P3, SLOT_P3), (OMIT_CODE_P4, SLOT_P4))
        ])))
    gate_selectivity = [omit_gate_all[si] - fa_delay_gate[si] for si in range(S)]

    o_temp_vs_fx, o_temp_vs_delay, o_ident_pooled, intact_lo = {}, {}, {}, {}
    o_ident_by_pos: dict[str, dict[str, Any]] = {"p2": {}, "p3": {}, "p4": {}}
    for a in AREAS_5:
        idx_e = area5_group_indices(a, "E")
        v_tfx, v_tdel, v_id, v_lo = [], [], [], []
        pos_id: dict[str, list[float]] = {"p2": [], "p3": [], "p4": []}
        for si in range(S):
            fx_e = float(np.mean(m_rm_n[si, :, SLOT_FX][:, idx_e]))
            tfx_s, tdel_s, id_s = [], [], []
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
                pos_id[p_name].append(m_x_e - c_x_e)
            v_tfx.append(float(np.mean(tfx_s)))
            v_tdel.append(float(np.mean(tdel_s)))
            v_id.append(float(np.mean(id_s)))
            m_int, c_int = m_om[si] == OMIT_CODE_INTACT, c_om[si] == OMIT_CODE_INTACT
            md = float(np.mean(m_rm_n[si, m_int, SLOT_P4][:, idx_e]) - np.mean(m_rm_n[si, m_int, SLOT_P3][:, idx_e]))
            cd = float(np.mean(c_rm_n[si, c_int, SLOT_P4][:, idx_e]) - np.mean(c_rm_n[si, c_int, SLOT_P3][:, idx_e]))
            v_lo.append(md - cd)
        o_temp_vs_fx[a] = _seed_stat(v_tfx)
        o_temp_vs_delay[a] = _seed_stat(v_tdel)
        o_ident_pooled[a] = _seed_stat(v_id)
        intact_lo[a] = _seed_stat(v_lo)
        for p_name in ("p2", "p3", "p4"):
            o_ident_by_pos[p_name][a] = _seed_stat(pos_id[p_name])

    tgt_dp4_intact = []
    for si in range(S):
        t_idx = pfc_sd_start + np.where(tgt_masks[si])[0]
        m_int, c_int = m_om[si] == OMIT_CODE_INTACT, c_om[si] == OMIT_CODE_INTACT
        tgt_dp4_intact.append(float(np.mean(m_rm_n[si, m_int, SLOT_P4][:, t_idx]) - np.mean(c_rm_n[si, c_int, SLOT_P4][:, t_idx])) if t_idx.size > 0 else 0.0)
    tgt_inf = _seed_stat(tgt_dp4_intact)

    e_rates = [mean_rates_intact_p4[a]["E"] for a in AREAS_5]
    admissibility = {
        "finite_all_seeds": bool(all(np.isfinite(r) for r in e_rates) and np.isfinite(o_ident_pooled["PFC"]["mean"])),
        "rates_E_in_2_20_hz": all(2.0 <= r <= 20.0 for r in e_rates),
        "PFC_tgt_dP4_intact_lt_30_hz": bool(tgt_inf["mean"] < 30.0),
    }
    admissibility["all_pass"] = bool(all(admissibility.values()))

    wall = float(time.perf_counter() - t0)
    fx_g, fa_g, om_g, sel_g = _seed_stat(fx_gate), _seed_stat(fa_delay_gate), _seed_stat(omit_gate_all), _seed_stat(gate_selectivity)
    print(
        f"[{display_arm:32s}] {wall:.1f}s | T_hat={t_hat_final['mean']:.3f}s (true={true_soa_s:.2f}s, short={short_ioi_frac:.3f}) | "
        f"p4_PFC={mean_rates_intact_p4['PFC']['E']:.2f} | "
        f"gate(fx/D/O/sel)={fx_g['mean']:.3f}/{fa_g['mean']:.3f}/{om_g['mean']:.3f}/{sel_g['mean']:+.3f} | "
        f"PFC(O_fx/O_del/O_id)={o_temp_vs_fx['PFC']['mean']:+.2f}/{o_temp_vs_delay['PFC']['mean']:+.2f}/{o_ident_pooled['PFC']['mean']:+.2f} | "
        f"FEF(O_del/O_id)={o_temp_vs_delay['FEF']['mean']:+.2f}/{o_ident_pooled['FEF']['mean']:+.2f} | LO_V1={intact_lo['V1']['mean']:+.2f}",
        flush=True,
    )
    return {
        "arm": display_arm,
        "strict_on_dur_reset": True,
        "on_th": float(on_th_val),
        "refr_frac": float(refr_frac_val),
        "ff_fef_pfc_scale": float(STAGE5_FF_FEF_PFC),
        "config": dict(cfg),
        "wall_clock_s": wall,
        "true_soa_s": true_soa_s,
        "t_hat_final_s": t_hat_final,
        "t_hat_rel_bias": float((t_hat_final["mean"] - true_soa_s) / true_soa_s),
        "accepted_ioi_count": int(all_ioi_vals.size),
        "accepted_ioi_mean_s": float(np.mean(all_ioi_vals)) if all_ioi_vals.size > 0 else None,
        "short_ioi_frac_lt_85pct_soa": short_ioi_frac,
        "mean_rates_active_p1p4_hz": mean_rates_active_p1p4,
        "mean_rates_by_pos_intact_hz": mean_rates_by_pos_intact_hz,
        "mean_rates_intact_p4_hz": mean_rates_intact_p4,
        "p4_intact_E_per_seed_hz": p4_intact_e_per_seed,
        "admissibility": admissibility,
        "PFC_tgt_dP4_intact_hz": tgt_inf,
        "blank_delay_diagnostics": {
            "fx_mean_gate_neg": fx_g,
            "delay_mean_gate_neg": fa_g,
            "omit_mean_gate_neg": om_g,
            "gate_selectivity_omit_minus_delay": sel_g,
        },
        "O_temp_vs_fx_hz": o_temp_vs_fx,
        "O_temp_vs_delay_hz": o_temp_vs_delay,
        "O_ident_pooled_hz": o_ident_pooled,
        "O_ident_by_pos_hz": o_ident_by_pos,
        "intact_LO_hz": intact_lo,
    }
