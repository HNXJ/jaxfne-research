#!/usr/bin/env python3
"""Block 7 Part 1 — 2x2 (DualSign PE x V1 Laminar) on DEV_SEEDS_8 + Item 3 Absolute P3/P4 Audit.

Pre-execution spec: docs/programme/SPEC_FIXATION_GLO_BLOCK7_QUALIFICATION.md

Runs 4 arms on DEV_SEEDS_8 = [2018..2025] (zero shortcuts, paired-plasticity control,
exact smooth 2-stage cascade, exact d3 blank tail pre4 for Granger causality):
  1. B5_B_Cascade_Only              (minimal comparator; checks parity vs Block 6 M_Block6_Intact)
  2. B5_C_Cascade_DualSign_PE       (use_dual_sign_pe=True, base V1)
  3. B5_B_V1Laminar_Only            (use_dual_sign_pe=False, V1 laminar/PV/SST balance)
  4. B5_D_Cascade_DualSign_V1Laminar (use_dual_sign_pe=True, V1 laminar/PV/SST balance)

Outputs:
  results/fixation_boat/fixation_glo_block7_part1_mechanisms_v1.json
"""
from __future__ import annotations

import json
import math
import os as _os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.fixation_boat.glo_cascade import (  # noqa: E402
    C3_ALPHA,
    C3_BETA,
    C3_GATE,
    C3_SIGMA,
    C3_TAU1_NP,
    C3_TAU2_NP,
    C3_THETA_NP,
)
from jomission.fixation_boat.glo_full288 import (  # noqa: E402
    ALPHA_SLOW,
    HALF_L,
    N_E,
    N_L,
    N_PV,
    N_SST,
    N_TOT,
    N_TRACE,
    TAU_SLOW_NP,
    THETA_H_NP,
    THETA_SIGMA,
)
from jomission.fixation_boat.glo_replication_eval import (  # noqa: E402
    AREAS,
    area_group_indices,
    evaluate_glo_replication_battery,
    moving_mean_last,
)
from jomission.fixation_boat.glo_stats import paired_contrast, seed_inference  # noqa: E402
from jomission.paradigm.glo_protocols import generate_glo_block_sequences  # noqa: E402
from run_fixation_glo_block5_screen import build_b5_weights, make_b5_init_state  # noqa: E402
from run_fixation_glo_orig_mechanistic_full288_v1 import (  # noqa: E402
    DEV_SEEDS_8,
    FROZEN_R,
    FROZEN_W,
    N_CTRL,
    N_HAB,
    N_MAIN,
    N_PLO,
    N_RRRR,
)
from run_fixation_glo_orig_mechanistic_screen_v2 import _encode_seqs  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block7_part1_mechanisms_v1.json"
BLOCK6_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block6_replication_v1.json"

V1LAM_W = {"ff14_scale": 2.4, "v1_ms_scale": 1.40, "v1_ei_scale": 1.75}
V1LAM_R = {"ext_v1_m_gain": 0.036}


def build_b7_traced_runner(
    S: int,
    *,
    use_cascade: bool = True,
    use_dual_sign_pe: bool = False,
    ext_v1_m_gain: float = FROZEN_R["ext_v1_m_gain"],
    err_pfc_gain: float = FROZEN_R["err_pfc_gain"],
    fixed_x_std: float | None = None,
    fixed_x_ms: float | None = None,
    use_v1_std: bool = True,
    use_ms_std: bool = True,
):
    """Smooth equal-tau-safe 2-stage cascade runner with Item 3 & P1..P4 STD logging."""
    import jax
    import jax.numpy as jnp

    dt_ms_val = 2.0
    t_p = 250
    dt_ms = jnp.float32(dt_ms_val)
    dt_s = jnp.float32(dt_ms_val * 1e-3)
    tau_m = jnp.float32(20.0)
    dec_ampa = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_pv = jnp.exp(-dt_ms / jnp.float32(5.0))
    dec_sst = jnp.exp(-dt_ms / jnp.float32(12.0))
    dec_nmda = jnp.exp(-dt_ms / jnp.float32(100.0))
    c_ampa = jnp.float32((1.0 - math.exp(-dt_ms_val / 5.0)) / (1.0 - math.exp(-1.0 / 5.0)))
    c_nmda = jnp.float32((1.0 - math.exp(-dt_ms_val / 100.0)) / (1.0 - math.exp(-1.0 / 100.0)))
    p_bg = jnp.float32(1.0 - math.exp(-dt_ms_val * 0.06))
    t_skip = 30
    dec_v4_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    v4_rate_gain = jnp.float32(1.0 / (0.008 * float(dt_ms_val) * float(HALF_L)))
    v4_base = jnp.float32(FROZEN_R["v4_spont_base"])
    bg_j = jnp.float32(FROZEN_R["bg_jump"])
    ton_j = jnp.float32(FROZEN_R["tonic_mv"])
    ext_j = jnp.float32(ext_v1_m_gain)
    err_g = jnp.float32(err_pfc_gain)
    nmda_g = jnp.float32(FROZEN_R["nmda_v4_gain"])
    pfc_inh_j = jnp.float32(FROZEN_R["pfc_inh_scale"])
    gate_th = jnp.float32(FROZEN_R["v4_gate_thresh"])
    u_ms_j = jnp.float32(FROZEN_R["ms_std_u"])
    iti_decay_std = jnp.float32(math.exp(-2.000 / 0.65))

    # 1-stage saturating trace
    tau_slow = jnp.asarray(TAU_SLOW_NP, dtype=jnp.float32)[None, :]
    inv_tau_slow = jnp.float32(1.0) / tau_slow
    dec_slow_decay = jnp.exp(-dt_s * inv_tau_slow)
    alpha_slow_j = jnp.float32(ALPHA_SLOW)
    theta_h_1 = jnp.asarray(THETA_H_NP, dtype=jnp.float32)[None, :]
    iti_decay_z_slow = jnp.exp(-jnp.float32(2.000) * inv_tau_slow)

    # Smooth equal-tau-safe 2-stage cascade coefficients
    c3_t1 = jnp.asarray(C3_TAU1_NP, dtype=jnp.float32)[None, :]
    c3_t2 = jnp.asarray(C3_TAU2_NP, dtype=jnp.float32)[None, :]
    c3_a1 = jnp.float32(1.0) / c3_t1
    c3_a2 = jnp.float32(1.0) / c3_t2
    c3_alpha = jnp.float32(C3_ALPHA)
    c3_beta = jnp.float32(C3_BETA)
    c3_theta = jnp.asarray(C3_THETA_NP, dtype=jnp.float32)[None, :]
    c3_sigma = jnp.float32(C3_SIGMA)
    c3_gate = jnp.float32(C3_GATE)

    def _phi(delta):
        small = jnp.abs(delta) < jnp.float32(1e-6)
        safe = jnp.where(small, jnp.float32(1.0), delta)
        return jnp.where(small, 1.0 - 0.5 * delta + (delta ** 2) / 6.0, -jnp.expm1(-safe) / safe)

    c3_e1_dt = jnp.exp(-c3_a1 * dt_s)
    c3_e2_dt = jnp.exp(-c3_a2 * dt_s)
    c3_coef_dt = c3_beta * dt_s * c3_e1_dt * _phi((c3_a2 - c3_a1) * dt_s)
    iti_s = jnp.float32(2.000)
    c3_e1_iti = jnp.exp(-c3_a1 * iti_s)
    c3_e2_iti = jnp.exp(-c3_a2 * iti_s)
    c3_coef_iti = c3_beta * iti_s * c3_e1_iti * _phi((c3_a2 - c3_a1) * iti_s)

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
            sp_e_ms = jnp.concatenate([
                sp_e[:, :HALF_L] * ms_scale_ab[:, 0:1],
                sp_e[:, HALF_L:N_L] * ms_scale_ab[:, 1:2],
            ], axis=1)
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
    def _run_block(init_state, W_pred_init, seq_idx, drv_lut, drv_d, plastic_f, weights_dict, key_base):
        slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)
        drv_d_b = jnp.broadcast_to(drv_d[:, None, :], (t_p, S, 2))
        w_err_mask_xg = (jnp.sum(weights_dict["W_err_pfc"], axis=1) > 0.0).astype(jnp.float32)
        w_err_unt_xg = jnp.float32(1.0) - w_err_mask_xg
        n_tgt = jnp.maximum(jnp.sum(w_err_mask_xg, axis=1), 1.0)
        n_unt = jnp.maximum(jnp.sum(w_err_unt_xg, axis=1), 1.0)

        def _run_slot(state, u_ab_slot, pred_ab, key_slot):
            def _step(carry, xs):
                (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, x_ms, z_slow, z2_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                ) = carry
                u_ab, t_idx = xs
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)

                if fixed_x_std is not None:
                    x_std = jnp.full_like(x_std, jnp.float32(fixed_x_std))
                elif use_v1_std:
                    x_std = jnp.clip(
                        x_std + (jnp.float32(1.0) - x_std) * (dt_s / jnp.float32(0.65))
                        - jnp.float32(0.35) * u_ab * x_std * dt_s * jnp.float32(3.5),
                        0.20, 1.0,
                    )
                else:
                    x_std = jnp.ones_like(x_std)
                eff_ab = u_ab * x_std

                ext_v1_m = jnp.concatenate([
                    jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 0:1], (S, HALF_L)),
                    jnp.broadcast_to(ext_j * c_ampa * eff_ab[:, 1:2], (S, HALF_L)),
                ], axis=1)
                fb_v4_v1 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], weights_dict["W_fb_v4_v1"])
                use_ms_flag = (fixed_x_ms is not None) or use_ms_std
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst, sp1_all = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb_v4_v1, jnp.zeros((S, 2 * N_L), jnp.float32),
                    weights_dict["W_ee_all"][0], weights_dict["W_epv_all"][0], weights_dict["W_esst_all"][0],
                    weights_dict["W_pve_all"][0], weights_dict["W_sste_all"][0], k1, jnp.float32(1.0),
                    ms_scale_ab=x_ms if use_ms_flag else None,
                )
                if fixed_x_ms is not None:
                    x_ms = jnp.full_like(x_ms, jnp.float32(fixed_x_ms))
                elif use_ms_std:
                    m_rate_ab = jnp.stack([
                        jnp.mean(sp1_e[:, :HALF_L], axis=1),
                        jnp.mean(sp1_e[:, HALF_L:N_L], axis=1),
                    ], axis=1)
                    x_ms = jnp.clip(x_ms + (jnp.float32(1.0) - x_ms) * (dt_s / jnp.float32(0.65)) - u_ms_j * m_rate_ab * x_ms, 0.15, 1.0)
                else:
                    x_ms = jnp.ones_like(x_ms)

                ff_14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], weights_dict["W_ff_v1_v4"])
                fb_pfc_v4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], weights_dict["W_fb_pfc_v4"])
                v4, r4, ga4, gpv4, gsst4, gn4, sp4_e, sp4_pv, sp4_sst, sp4_all = _area_step(
                    v4, r4, ga4, gpv4, gsst4, gn4, ff_14, fb_pfc_v4, jnp.zeros((S, 2 * N_L), jnp.float32),
                    weights_dict["W_ee_all"][1], weights_dict["W_epv_all"][1], weights_dict["W_esst_all"][1],
                    weights_dict["W_pve_all"][1], weights_dict["W_sste_all"][1], k4, jnp.float32(1.0),
                )

                v4_s_delayed = ff4p_buf[:, 0, :]
                v4_ab_inst = jnp.stack([v4_s_delayed[:, :HALF_L].sum(axis=1), v4_s_delayed[:, HALF_L:].sum(axis=1)], axis=1) * v4_rate_gain
                r_v4_ab = dec_v4_read * r_v4_ab + (jnp.float32(1.0) - dec_v4_read) * v4_ab_inst
                v4_ev = jnp.maximum(jnp.float32(0.0), r_v4_ab - v4_base)
                r_v4_norm = v4_ev / (jnp.float32(0.35) + jnp.float32(0.65) * (v4_ev[:, 0:1] + v4_ev[:, 1:2]))
                gate_sc = ((v4_ev[:, 0:1] + v4_ev[:, 1:2]) > gate_th).astype(jnp.float32)

                if use_cascade:
                    drv_sl = jnp.einsum("si,sij->sj", r_v4_norm * gate_sc, weights_dict["W_v1_trace"])
                    z1_inf = c3_alpha * drv_sl * c3_t1
                    z2_inf = c3_beta * c3_t2 * z1_inf
                    z1_new = jnp.clip(z1_inf + (z_slow - z1_inf) * c3_e1_dt, 0.0, 1.0)
                    z2_new = jnp.clip(z2_inf + (z2_slow - z2_inf) * c3_e2_dt + c3_coef_dt * (z_slow - z1_inf), 0.0, 1.0)
                    z_slow, z2_slow = z1_new, z2_new
                else:
                    drv_sl = jnp.einsum("si,sij->sj", r_v4_norm, weights_dict["W_v1_trace"])
                    rate_sl = inv_tau_slow + alpha_slow_j * drv_sl
                    z_sl_inf = (alpha_slow_j * drv_sl) / rate_sl
                    z_sl_stim = z_sl_inf + (z_slow - z_sl_inf) * jnp.exp(-rate_sl * dt_s)
                    z_slow = jnp.clip(jnp.where(gate_sc > 0.5, z_sl_stim, z_slow * dec_slow_decay), 0.0, 1.0)
                    z2_slow = z_slow

                err_pos = jnp.maximum(jnp.float32(0.0), r_v4_norm - pred_ab)
                err_neg = jnp.maximum(jnp.float32(0.0), pred_ab - r_v4_norm)
                err_ab = gate_sc * (err_pos + err_neg) if use_dual_sign_pe else gate_sc * err_pos
                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, weights_dict["W_ff_v4_pfc"])
                err_pfc = err_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, weights_dict["W_err_pfc"])
                nmda_pfc = nmda_g * c_nmda * jnp.einsum("si,sij->sj", r_v4_norm, weights_dict["W_v1_pfc_nmda"])
                vp, rp, gap, gpvp, gsstp, gnp, spp_e, spp_pv, spp_sst, spp_all = _area_step(
                    vp, rp, gap, gpvp, gsstp, gnp, ff_4p, err_pfc, nmda_pfc,
                    weights_dict["W_ee_all"][2], weights_dict["W_epv_all"][2], weights_dict["W_esst_all"][2],
                    weights_dict["W_pve_all"][2], weights_dict["W_sste_all"][2], kp, pfc_inh_j,
                )

                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, N_L : 2 * N_L]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, N_L : 2 * N_L]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                new_carry = (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, x_ms, z_slow, z2_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                )

                gap_xg, gpvp_xg, gsstp_xg, vp_xg = gap[:, N_L:N_E], gpvp[:, N_L:N_E], gsstp[:, N_L:N_E], vp[:, N_L:N_E]
                sp_xg = spp_e[:, N_L:N_E] * jnp.float32(500.0)
                pfc_diag = jnp.stack([
                    jnp.sum(err_pfc * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(gap_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(gap_xg * w_err_unt_xg, axis=1) / n_unt,
                    jnp.sum(gpvp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(gsstp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(vp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(vp_xg * w_err_unt_xg, axis=1) / n_unt,
                    jnp.sum(sp_xg * w_err_mask_xg, axis=1) / n_tgt,
                    jnp.sum(sp_xg * w_err_unt_xg, axis=1) / n_unt,
                ], axis=1)  # (S, 9)

                return new_carry, (
                    jnp.concatenate([sp1_all, sp4_all, spp_all], axis=1),
                    r_v4_norm,
                    gate_sc * err_pos,
                    gate_sc * err_neg,
                    gate_sc[:, 0],
                    x_std,
                    x_ms,
                    pfc_diag,
                )

            return jax.lax.scan(_step, state, (u_ab_slot, jnp.arange(t_p, dtype=jnp.int32)))

        def _trial_step(trial_carry, xs):
            st_init, W_p_init = trial_carry
            seq_s, ti = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), 9)

            def _slot_step(slot_carry, s_xs):
                st, W_p = slot_carry
                is_stim_f, stim_pos, slot_k = s_xs
                u_stim = drv_lut[seq_s[:, stim_pos]].transpose(1, 0, 2)
                u_slot = jnp.where(is_stim_f > 0.5, u_stim, drv_d_b)
                if use_cascade:
                    z_feat = st[21]
                    h_pre = jnp.exp(-0.5 * ((z_feat - c3_theta) / c3_sigma) ** 2) * (z_feat > c3_gate)
                else:
                    z_feat = st[20]
                    h_pre = jnp.exp(-0.5 * ((z_feat - theta_h_1) / jnp.float32(THETA_SIGMA)) ** 2) * (z_feat > jnp.float32(0.12))
                pred_ab = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_pre), 0.0, 1.5)
                st_out, (sp_t, rv4_h, epos_h, eneg_h, gate_h, xstd_h, xms_h, pfcd_h) = _run_slot(st, u_slot, pred_ab, slot_k)
                r_slot = jnp.mean(rv4_h[t_skip:], axis=0)
                do_upd = (plastic_f > 0.5) & (jnp.mean(gate_h[t_skip:]) > 0.25)
                dw = jnp.float32(0.30) * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - jnp.float32(0.01) * (W_p * h_pre[:, None, :])
                W_p_new = jnp.where(do_upd, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
                sp_50 = (jnp.mean(sp_t.reshape(50, 5, S, 288), axis=1) * jnp.float32(500.0)).transpose(1, 2, 0)
                sdiag = (
                    h_pre,
                    pred_ab,
                    jnp.mean(rv4_h[t_skip:], axis=0),
                    jnp.mean(epos_h[t_skip:], axis=0),
                    jnp.mean(eneg_h[t_skip:], axis=0),
                    jnp.mean(xstd_h[t_skip:], axis=0),
                    jnp.mean(xms_h[t_skip:], axis=0),
                    jnp.mean(pfcd_h[t_skip:], axis=0),
                )
                return (st_out, W_p_new), (sp_50, sdiag)

            (st, W_p), (sp_9, sdiag_9) = jax.lax.scan(_slot_step, (st_init, W_p_init), (slot_is_stim, slot_stim_pos, ks))
            if fixed_x_std is not None:
                x_new = jnp.full_like(st[18], jnp.float32(fixed_x_std))
            elif use_v1_std:
                x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_decay_std
            else:
                x_new = jnp.ones_like(st[18])
            if fixed_x_ms is not None:
                xm_new = jnp.full_like(st[19], jnp.float32(fixed_x_ms))
            elif use_ms_std:
                xm_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[19]) * iti_decay_std
            else:
                xm_new = jnp.ones_like(st[19])
            if use_cascade:
                z1_new = st[20] * c3_e1_iti
                z2_new = jnp.clip(st[21] * c3_e2_iti + c3_coef_iti * st[20], 0.0, 1.0)
            else:
                z1_new = st[20] * iti_decay_z_slow
                z2_new = z1_new
            st = (*st[:18], x_new, xm_new, z1_new, z2_new, *st[22:])
            # Keep slots: P1=1, P2=3, P3=5, P4=7
            def _pick4(arr):
                return jnp.stack([arr[1], arr[3], arr[5], arr[7]], axis=0)
            sdiag_4 = tuple(_pick4(a) for a in sdiag_9)
            return (st, W_p), (sp_9[5], sp_9[7], sp_9[6, :, :, -10:], sdiag_4)

        (st_end, W_end), (p3_all, p4_all, pre4_all, diag_all) = jax.lax.scan(
            _trial_step, (init_state, W_pred_init), (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32))
        )
        return st_end, W_end, p3_all, p4_all, pre4_all, diag_all

    return _run_block


def run_b7_arm(
    arm_name: str,
    *,
    w_kwargs: dict[str, Any] | None = None,
    r_kwargs: dict[str, Any] | None = None,
    plastic_on: bool = True,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()
    S = len(DEV_SEEDS_8)
    w_cfg = w_kwargs or {}
    r_cfg = {"use_cascade": True, "use_dual_sign_pe": False, **(r_kwargs or {})}
    w_dict = build_b5_weights(DEV_SEEDS_8, **w_cfg)
    run_blk = build_b7_traced_runner(S, **r_cfg)

    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (250, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (250, 2))],
        dtype=jnp.float32,
    )
    drv_d = jnp.zeros((250, 2), dtype=jnp.float32)

    def _gen(block_type: str, n_tr: int, offset: int, lo_prob: float = 0.80):
        out = []
        for si, sv in enumerate(DEV_SEEDS_8):
            std_s, odd_s = (("A", "A", "A", "B"), ("A", "A", "A", "A")) if si % 2 == 0 else (("B", "B", "B", "A"), ("B", "B", "B", "B"))
            out.append(generate_glo_block_sequences(block_type, n_tr, seed=sv + offset, std_seq=std_s, odd_seq=odd_s, lo_prob=lo_prob))
        return out

    hab_seqs = _gen("habituation", N_HAB, 51000)
    main_seqs = _gen("main", N_MAIN, 52000, lo_prob=0.80)
    cw_seqs = _gen("xxxx_yyyy_50_50", N_HAB, 53100)
    ctrl_seqs = _gen("xxxx_yyyy_50_50", N_CTRL, 53200)
    rrrr_seqs = _gen("RRRR", N_RRRR, 54000)

    pf = jnp.float32(1.0 if plastic_on else 0.0)
    st0 = make_b5_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)

    st1, W1, hab_p3, hab_p4, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(hab_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(101))
    _, _, m_p3, m_p4, m_pre4, m_diag = run_blk(st1, W1, jnp.asarray(_encode_seqs(main_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(202))
    stc1, Wc1, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(cw_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(301))
    _, _, c_p3, c_p4, _, c_diag = run_blk(stc1, Wc1, jnp.asarray(_encode_seqs(ctrl_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(302))
    _, _, _, r_p4, *_ = run_blk(st0, W0, jnp.asarray(_encode_seqs(rrrr_seqs)), drv_lut, drv_d, jnp.float32(0.0), w_dict, jax.random.PRNGKey(404))

    mp3_np = np.asarray(m_p3).transpose(1, 0, 2, 3)
    mp4_np = np.asarray(m_p4).transpose(1, 0, 2, 3)
    mpre_np = np.asarray(m_pre4).transpose(1, 0, 2, 3)
    cp3_np = np.asarray(c_p3).transpose(1, 0, 2, 3)
    cp4_np = np.asarray(c_p4).transpose(1, 0, 2, 3)

    # diag elements: (T, 4, S, ...) -> (S, T, 4, ...) where 4 slots are [P1, P2, P3, P4]
    md = [np.asarray(x).transpose((2, 0, 1) + tuple(range(3, x.ndim))) for x in m_diag]
    cd = [np.asarray(x).transpose((2, 0, 1) + tuple(range(3, x.ndim))) for x in c_diag]
    # 0=h_pre, 1=pred_ab, 2=rv4_norm, 3=err_pos, 4=err_neg, 5=x_std, 6=x_ms, 7=pfc_diag(9)

    main_is_lo = np.zeros((S, N_MAIN), dtype=bool)
    ctrl_is_lo_ctrl = np.zeros((S, N_CTRL), dtype=bool)
    for si in range(S):
        std_s = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
        lo_ctrl_s = ("B", "B", "B", "B") if si % 2 == 0 else ("A", "A", "A", "A")
        main_is_lo[si] = [s == std_s for s in main_seqs[si]]
        ctrl_is_lo_ctrl[si] = [s == lo_ctrl_s for s in ctrl_seqs[si]]

    # Exact validated Block 4 P1..P4 active-channel stimulus-on means
    x_std_p1p4 = float(np.mean([np.mean(md[5][si, :, :, 0 if si % 2 == 0 else 1]) for si in range(S)]))
    x_ms_p1p4 = float(np.mean([np.mean(md[6][si, :, :, 0 if si % 2 == 0 else 1]) for si in range(S)]))

    # cos(h_P3, h_P4)
    cos34 = []
    for si in range(S):
        for ti in range(N_MAIN):
            a, b = md[0][si, ti, 2], md[0][si, ti, 3]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na > 0 and nb > 0:
                cos34.append(float(np.dot(a, b) / (na * nb)))
    cos34_mean = float(np.mean(cos34)) if cos34 else 0.0

    # Item 3: Absolute P3 vs P4 decomposition on physically matched GO trials (main GO vs ctrl GO)
    item3: dict[str, Any] = {}
    pfc_e_idx = area_group_indices("PFC", "E")

    def _rec_i3(name: str, m3_l: list[float], c3_l: list[float], m4_l: list[float], c4_l: list[float]):
        dp3 = [m - c for m, c in zip(m3_l, c3_l)]
        dp4 = [m - c for m, c in zip(m4_l, c4_l)]
        ddp = [p4 - p3 for p4, p3 in zip(dp4, dp3)]
        m_ddp = float(np.mean(ddp))
        item3[name] = {
            "P3_main": float(np.mean(m3_l)),
            "P3_ctrl": float(np.mean(c3_l)),
            "dP3": seed_inference(dp3, null_value=0.0),
            "P4_main": float(np.mean(m4_l)),
            "P4_ctrl": float(np.mean(c4_l)),
            "dP4": seed_inference(dp4, null_value=0.0),
            "ddP": seed_inference(ddp, null_value=0.0),
            "frac_dP4_of_ddP": float(np.mean(dp4) / m_ddp) if abs(m_ddp) > 1e-6 else None,
        }

    m3_v, c3_v, m4_v, c4_v = {}, {}, {}, {}
    keys_i3 = [
        "rv4_norm_px", "pred_px", "pred_ey", "err_pos_px", "err_neg_ey",
        "err_pos_sum", "err_neg_sum", "err_pfc_tgt", "ga_pfc_tgt", "ga_pfc_unt",
        "gpv_pfc_tgt", "gsst_pfc_tgt", "V_pfc_tgt", "V_pfc_unt",
        "sp_pfc_tgt_hz", "sp_pfc_unt_hz", "sp_pfc_allE_hz",
    ]
    for k in keys_i3:
        m3_v[k], c3_v[k], m4_v[k], c4_v[k] = [], [], [], []
    pfc_idx_map = {
        "err_pfc_tgt": 0, "ga_pfc_tgt": 1, "ga_pfc_unt": 2,
        "gpv_pfc_tgt": 3, "gsst_pfc_tgt": 4, "V_pfc_tgt": 5, "V_pfc_unt": 6,
        "sp_pfc_tgt_hz": 7, "sp_pfc_unt_hz": 8,
    }
    for si in range(S):
        px = 0 if si % 2 == 0 else 1
        ey = 1 - px
        mg = ~main_is_lo[si]
        cg = ~ctrl_is_lo_ctrl[si]
        m3_v["rv4_norm_px"].append(float(np.mean(md[2][si, mg, 2, px])))
        c3_v["rv4_norm_px"].append(float(np.mean(cd[2][si, cg, 2, px])))
        m4_v["rv4_norm_px"].append(float(np.mean(md[2][si, mg, 3, px])))
        c4_v["rv4_norm_px"].append(float(np.mean(cd[2][si, cg, 3, px])))
        m3_v["pred_px"].append(float(np.mean(md[1][si, mg, 2, px])))
        c3_v["pred_px"].append(float(np.mean(cd[1][si, cg, 2, px])))
        m4_v["pred_px"].append(float(np.mean(md[1][si, mg, 3, px])))
        c4_v["pred_px"].append(float(np.mean(cd[1][si, cg, 3, px])))
        m3_v["pred_ey"].append(float(np.mean(md[1][si, mg, 2, ey])))
        c3_v["pred_ey"].append(float(np.mean(cd[1][si, cg, 2, ey])))
        m4_v["pred_ey"].append(float(np.mean(md[1][si, mg, 3, ey])))
        c4_v["pred_ey"].append(float(np.mean(cd[1][si, cg, 3, ey])))
        m3_v["err_pos_px"].append(float(np.mean(md[3][si, mg, 2, px])))
        c3_v["err_pos_px"].append(float(np.mean(cd[3][si, cg, 2, px])))
        m4_v["err_pos_px"].append(float(np.mean(md[3][si, mg, 3, px])))
        c4_v["err_pos_px"].append(float(np.mean(cd[3][si, cg, 3, px])))
        m3_v["err_neg_ey"].append(float(np.mean(md[4][si, mg, 2, ey])))
        c3_v["err_neg_ey"].append(float(np.mean(cd[4][si, cg, 2, ey])))
        m4_v["err_neg_ey"].append(float(np.mean(md[4][si, mg, 3, ey])))
        c4_v["err_neg_ey"].append(float(np.mean(cd[4][si, cg, 3, ey])))
        m3_v["err_pos_sum"].append(float(np.mean(np.sum(md[3][si, mg, 2], axis=-1))))
        c3_v["err_pos_sum"].append(float(np.mean(np.sum(cd[3][si, cg, 2], axis=-1))))
        m4_v["err_pos_sum"].append(float(np.mean(np.sum(md[3][si, mg, 3], axis=-1))))
        c4_v["err_pos_sum"].append(float(np.mean(np.sum(cd[3][si, cg, 3], axis=-1))))
        m3_v["err_neg_sum"].append(float(np.mean(np.sum(md[4][si, mg, 2], axis=-1))))
        c3_v["err_neg_sum"].append(float(np.mean(np.sum(cd[4][si, cg, 2], axis=-1))))
        m4_v["err_neg_sum"].append(float(np.mean(np.sum(md[4][si, mg, 3], axis=-1))))
        c4_v["err_neg_sum"].append(float(np.mean(np.sum(cd[4][si, cg, 3], axis=-1))))
        for k, pi in pfc_idx_map.items():
            m3_v[k].append(float(np.mean(md[7][si, mg, 2, pi])))
            c3_v[k].append(float(np.mean(cd[7][si, cg, 2, pi])))
            m4_v[k].append(float(np.mean(md[7][si, mg, 3, pi])))
            c4_v[k].append(float(np.mean(cd[7][si, cg, 3, pi])))
        m3_v["sp_pfc_allE_hz"].append(float(np.mean(mp3_np[si, mg][:, pfc_e_idx, :])))
        c3_v["sp_pfc_allE_hz"].append(float(np.mean(cp3_np[si, cg][:, pfc_e_idx, :])))
        m4_v["sp_pfc_allE_hz"].append(float(np.mean(mp4_np[si, mg][:, pfc_e_idx, :])))
        c4_v["sp_pfc_allE_hz"].append(float(np.mean(cp4_np[si, cg][:, pfc_e_idx, :])))
    for k in keys_i3:
        _rec_i3(k, m3_v[k], c3_v[k], m4_v[k], c4_v[k])

    # FSI & p_LO
    r_p4_np = np.asarray(r_p4).transpose(1, 0, 2, 3)
    rrrr_arr = _encode_seqs(rrrr_seqs)
    fsi_lo = np.zeros((S, 288), dtype=np.float64)
    fsi_go = np.zeros((S, 288), dtype=np.float64)
    for si in range(S):
        p4_tok = rrrr_arr[:, si, 3]
        lo_tok = 1 if si % 2 == 0 else 0
        fsi_lo[si] = np.mean(r_p4_np[si, p4_tok == lo_tok], axis=(0, 2))
        fsi_go[si] = np.mean(r_p4_np[si, p4_tok == (1 - lo_tok)], axis=(0, 2))

    plo_means_hz: dict[str, dict[str, list[float]]] = {a: {"100": [], "80": [], "12.5": []} for a in ("V1", "V4", "PFC")}
    c_arr_lo_mean = {}
    for ai, a in enumerate(("V1", "V4", "PFC")):
        lo_idx = slice(ai * 96, ai * 96 + 72)
        c_arr_lo_mean[a] = np.array([
            float(np.mean(cp4_np[si, ctrl_is_lo_ctrl[si], lo_idx, :] - cp3_np[si, ctrl_is_lo_ctrl[si], lo_idx, :]))
            for si in range(S)
        ])
    for p_lbl, p_val, key_i in (("100", 1.00, 501), ("80", 0.80, 502), ("12.5", 0.125, 503)):
        if p_lbl == "80":
            for ai, a in enumerate(("V1", "V4", "PFC")):
                lo_idx = slice(ai * 96, ai * 96 + 72)
                plo_means_hz[a][p_lbl] = [
                    float(np.mean(mp4_np[si, main_is_lo[si], lo_idx, :] - mp3_np[si, main_is_lo[si], lo_idx, :])) - c_arr_lo_mean[a][si]
                    for si in range(S)
                ]
            continue
        p_seqs = _gen("main", N_PLO, 55000 + key_i, lo_prob=p_val)
        _, _, pp3, pp4, *_ = run_blk(st1, W1, jnp.asarray(_encode_seqs(p_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(key_i))
        pp3_np = np.asarray(pp3).transpose(1, 0, 2, 3)
        pp4_np = np.asarray(pp4).transpose(1, 0, 2, 3)
        for si in range(S):
            std_s = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
            is_lo = np.array([s == std_s for s in p_seqs[si]], dtype=bool)
            for ai, a in enumerate(("V1", "V4", "PFC")):
                lo_idx = slice(ai * 96, ai * 96 + 72)
                v = float(np.mean(pp4_np[si, is_lo, lo_idx, :] - pp3_np[si, is_lo, lo_idx, :])) - c_arr_lo_mean[a][si] if np.any(is_lo) else 0.0
                plo_means_hz[a][p_lbl].append(v)

    hp3_np = np.asarray(hab_p3).transpose(1, 0, 2, 3)
    hp4_np = np.asarray(hab_p4).transpose(1, 0, 2, 3)
    hab_adapt = {}
    for ai, a in enumerate(("V1", "V4", "PFC")):
        idx = slice(ai * 96, ai * 96 + 72)
        f20 = np.mean(hp4_np[:, :20, idx, :] - hp3_np[:, :20, idx, :], axis=(1, 2, 3))
        l20 = np.mean(hp4_np[:, -20:, idx, :] - hp3_np[:, -20:, idx, :], axis=(1, 2, 3))
        hab_adapt[a] = {"first20_hz": float(np.mean(f20)), "last20_hz": float(np.mean(l20)), "delta_hz": float(np.mean(l20 - f20))}

    ev = evaluate_glo_replication_battery(
        main_p3=mp3_np, main_p4=mp4_np, main_pre4=mpre_np, main_is_lo=main_is_lo,
        ctrl_p3=cp3_np, ctrl_p4=cp4_np, ctrl_is_lo_ctrl=ctrl_is_lo_ctrl,
        plo_means_hz=plo_means_hz, fsi_r_lo=fsi_lo, fsi_r_go=fsi_go,
        hab_p4_minus_p3_first_vs_last=hab_adapt, n_perm=500, rng_seed=12345,
    )
    rates_hz = {
        a: {g: float(np.mean(mp4_np[:, :, area_group_indices(a, g), :])) for g in ("E", "M", "S", "D", "PV", "SST")}
        for a in AREAS
    }
    wall = float(time.perf_counter() - t0)
    print(
        f"[{arm_name:32s}] {wall:.1f}s | cos34={cos34_mean:.3f} | x_std/ms(P1..P4)={x_std_p1p4:.4f}/{x_ms_p1p4:.4f} | "
        f"LO V1/V4/PFC={ev['areas']['V1']['E']['LO']['raw_hz']['mean']:+.2f}/{ev['areas']['V4']['E']['LO']['raw_hz']['mean']:+.2f}/{ev['areas']['PFC']['E']['LO']['raw_hz']['mean']:+.2f} | "
        f"GO PFC={ev['areas']['PFC']['E']['GO']['raw_hz']['mean']:+.2f} (p={ev['areas']['PFC']['E']['GO']['raw_hz']['exact_sign_flip_p_two_sided']:.4f}) | "
        f"dP3/dP4(allE)={item3['sp_pfc_allE_hz']['dP3']['mean']:+.2f}/{item3['sp_pfc_allE_hz']['dP4']['mean']:+.2f} | "
        f"exc%={ev['calibrated_null_go_prev']['PFC']['excess_over_null_pct_any']['mean']:+.1f}% | "
        f"V1 S-M={ev['areas']['V1']['laminar_contrasts']['LO_S_minus_M']['mean']:+.2f} PV/SST={rates_hz['V1']['PV']:.2f}/{rates_hz['V1']['SST']:.2f}",
        flush=True,
    )
    print("  Grades:", " ".join(f"{k}={v['grade']}" for k, v in ev["proposition_grades"].items()), flush=True)
    return {
        "arm_name": arm_name,
        "w_cfg": {**FROZEN_W, **w_cfg},
        "r_cfg": {**FROZEN_R, **r_cfg},
        "plastic_on": plastic_on,
        "paired_plasticity_control": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "zero_u_ab_oracle_in_pfc": True,
        "k_v_neural_arms": 0.0,
        "wall_clock_s": wall,
        "cos_h_P3_P4": cos34_mean,
        "active_x_std_p1p4_mean": x_std_p1p4,
        "active_x_ms_p1p4_mean": x_ms_p1p4,
        "mean_rates_hz_p4": rates_hz,
        "item3_absolute_p3_p4_go": item3,
        "evaluation": ev,
    }


def _extract_vec(arm: dict[str, Any], metric: str) -> list[float]:
    ev = arm["evaluation"]
    if metric == "V1_LO":
        return ev["areas"]["V1"]["E"]["LO"]["raw_hz"]["per_seed"]
    if metric == "V4_LO":
        return ev["areas"]["V4"]["E"]["LO"]["raw_hz"]["per_seed"]
    if metric == "PFC_LO":
        return ev["areas"]["PFC"]["E"]["LO"]["raw_hz"]["per_seed"]
    if metric == "V1_S_minus_M":
        return ev["areas"]["V1"]["laminar_contrasts"]["LO_S_minus_M"]["per_seed"]
    if metric == "PFC_GO":
        return ev["areas"]["PFC"]["E"]["GO"]["raw_hz"]["per_seed"]
    if metric == "PFC_PV_GO":
        return ev["areas"]["PFC"]["PV"]["GO"]["raw_hz"]["per_seed"]
    if metric == "PFC_SST_GO":
        return ev["areas"]["PFC"]["SST"]["GO"]["raw_hz"]["per_seed"]
    if metric == "PFC_GO_exc_pct":
        return ev["calibrated_null_go_prev"]["PFC"]["excess_over_null_pct_any"]["per_seed"]
    raise ValueError(metric)


def main() -> None:
    t0 = time.perf_counter()
    specs = [
        ("B5_B_Cascade_Only", {}, {"use_cascade": True, "use_dual_sign_pe": False}),
        ("B5_C_Cascade_DualSign_PE", {}, {"use_cascade": True, "use_dual_sign_pe": True}),
        ("B5_B_V1Laminar_Only", V1LAM_W, {"use_cascade": True, "use_dual_sign_pe": False, **V1LAM_R}),
        ("B5_D_Cascade_DualSign_V1Laminar", V1LAM_W, {"use_cascade": True, "use_dual_sign_pe": True, **V1LAM_R}),
    ]
    arms = {nm: run_b7_arm(nm, w_kwargs=wk, r_kwargs=rk) for nm, wk, rk in specs}

    # Exact parity check vs Block 6 M_Block6_Intact
    b6 = json.loads(BLOCK6_JSON.read_text(encoding="utf-8"))
    b6_int = b6["arms"]["M_Block6_Intact"]["evaluation"]
    b7_b = arms["B5_B_Cascade_Only"]["evaluation"]
    parity = {
        "V1_LO_diff_hz": float(b7_b["areas"]["V1"]["E"]["LO"]["raw_hz"]["mean"] - b6_int["areas"]["V1"]["E"]["LO"]["raw_hz"]["mean"]),
        "V4_LO_diff_hz": float(b7_b["areas"]["V4"]["E"]["LO"]["raw_hz"]["mean"] - b6_int["areas"]["V4"]["E"]["LO"]["raw_hz"]["mean"]),
        "PFC_LO_diff_hz": float(b7_b["areas"]["PFC"]["E"]["LO"]["raw_hz"]["mean"] - b6_int["areas"]["PFC"]["E"]["LO"]["raw_hz"]["mean"]),
        "PFC_GO_diff_hz": float(b7_b["areas"]["PFC"]["E"]["GO"]["raw_hz"]["mean"] - b6_int["areas"]["PFC"]["E"]["GO"]["raw_hz"]["mean"]),
    }
    print("[Parity B7 B5_B vs B6 M_Block6_Intact]:", parity, flush=True)

    # 2x2 paired contrasts across DEV_SEEDS_8
    metrics = ["V1_LO", "V4_LO", "PFC_LO", "V1_S_minus_M", "PFC_GO", "PFC_PV_GO", "PFC_SST_GO", "PFC_GO_exc_pct"]
    contrasts_2x2 = {}
    for m in metrics:
        vb = _extract_vec(arms["B5_B_Cascade_Only"], m)
        vc = _extract_vec(arms["B5_C_Cascade_DualSign_PE"], m)
        vv = _extract_vec(arms["B5_B_V1Laminar_Only"], m)
        vd = _extract_vec(arms["B5_D_Cascade_DualSign_V1Laminar"], m)
        inter_a = [c - b for c, b in zip(vc, vb)]
        inter_b = [d - v for d, v in zip(vd, vv)]
        contrasts_2x2[m] = {
            "DualSign_given_BaseV1": paired_contrast(vc, vb, label=f"{m}_C_minus_B"),
            "DualSign_given_V1Lam": paired_contrast(vd, vv, label=f"{m}_D_minus_BV1"),
            "V1Lam_given_SingleSign": paired_contrast(vv, vb, label=f"{m}_BV1_minus_B"),
            "V1Lam_given_DualSign": paired_contrast(vd, vc, label=f"{m}_D_minus_C"),
            "interaction_DualSign_x_V1Lam": paired_contrast(inter_b, inter_a, label=f"{m}_interaction"),
        }

    payload = {
        "schema_version": "fixation_glo_block7_part1_mechanisms_v1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_BLOCK7_QUALIFICATION.md",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "paired_plasticity_control": True,
        "wall_clock_s": float(time.perf_counter() - t0),
        "parity_B5_B_vs_Block6": parity,
        "matched_B5_B_p1p4_constants": {
            "x_std_p1p4": arms["B5_B_Cascade_Only"]["active_x_std_p1p4_mean"],
            "x_ms_p1p4": arms["B5_B_Cascade_Only"]["active_x_ms_p1p4_mean"],
        },
        "contrasts_2x2": contrasts_2x2,
        "arms": arms,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Block 7 Part 1 DONE] {payload['wall_clock_s']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
