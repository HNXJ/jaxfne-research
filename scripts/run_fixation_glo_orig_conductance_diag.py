#!/usr/bin/env python3
"""Fast single-seed conductance-balance diagnostic (seed 2018 ONLY, < 45 s).

Tests the analytically derived biophysical operating point:
  - Lower unselective spontaneous background: bg_jump = 0.14, tonic = +8.0 mV
  - Moderate LGN -> V1_M (ext_v1_m = 0.055)
  - Dense feature-selective M->S (p=0.50, w_ms in [0.16, 0.24]) + spike-driven x_ms STD
  - Calibrated recurrent S->S (2.2x) + pure-spike FF V1_S->V4_M (2.6x) & V4_S->PFC_M (2.2x)
  - Paired-plasticity control protocol, sparse extragranular PFC mismatch (p_err=0.125),
    graded sparse FB (fb_pfc_v4=1.20, sparse_fb_frac=0.30, fb_v4_v1=0.10), laminar E->PV/SST.
"""
from __future__ import annotations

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
    assert_omission_free,
    guard_seed,
)
from jomission.paradigm.glo_protocols import generate_glo_block_sequences  # noqa: E402
from run_fixation_glo_orig_mechanistic_screen_v2 import _encode_seqs, make_v2_init_state  # noqa: E402


def build_cb_weights(
    seeds: list[int],
    *,
    ms_lo: float = 0.24,
    ms_hi: float = 0.36,
    ms_p: float = 0.50,
    ss_gain: float = 2.8,
    ff14_scale: float = 3.2,
    ff4p_scale: float = 2.8,
    p_err: float = 0.125,
    fb_pfc_v4_scale: float = 1.20,
    fb_v4_v1_scale: float = 0.10,
    sparse_fb_frac: float = 0.30,
    laminar_ei: bool = True,
) -> dict[str, Any]:
    import jax.numpy as jnp

    for s in seeds:
        guard_seed(s)

    w_ee_all, w_epv_all, w_esst_all, w_pve_all, w_sste_all = [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)]
    w_ff14, w_ff4p, w_nmda_pfc, w_err_pfc, w_fbp4, w_fb41, w_tr = [], [], [], [], [], [], []

    ch_mask = np.full((N_L, N_L), 0.10, dtype=np.float32)
    ch_mask[:HALF_L, :HALF_L] = 1.0
    ch_mask[HALF_L:, HALF_L:] = 1.0
    ee_ch_mask = np.tile(np.where(ch_mask > 0.5, 1.35, 0.15).astype(np.float32), (3, 3))

    for s in seeds:
        rng = np.random.default_rng(s + 41000)
        for ai in range(3):
            wee = (rng.random((N_E, N_E)) < 0.16) * rng.uniform(0.018, 0.036, size=(N_E, N_E)) * ee_ch_mask
            ms_block = (rng.random((N_L, N_L)) < float(ms_p)) * rng.uniform(float(ms_lo), float(ms_hi), size=(N_L, N_L)) * ch_mask
            wee[:N_L, N_L : 2 * N_L] = ms_block
            wee[N_L : 2 * N_L, N_L : 2 * N_L] *= float(ss_gain)
            wee[N_L : 2 * N_L, 2 * N_L :] *= 1.5
            w_ee_all[ai].append(wee.astype(np.float32))

            w_epv = (rng.random((N_E, N_PV)) < 0.25) * rng.uniform(0.05, 0.10, size=(N_E, N_PV))
            w_esst = (rng.random((N_E, N_SST)) < 0.20) * rng.uniform(0.04, 0.08, size=(N_E, N_SST))
            if laminar_ei:
                w_epv[: 2 * N_L, :] *= 1.15
                w_epv[2 * N_L :, :] *= 0.25
                w_esst[: 2 * N_L, :] *= 1.15
                w_esst[2 * N_L :, :] *= 0.25
            w_epv_all[ai].append(w_epv.astype(np.float32))
            w_esst_all[ai].append(w_esst.astype(np.float32))
            w_pve_all[ai].append(((rng.random((N_PV, N_E)) < 0.30) * rng.uniform(0.09, 0.16, size=(N_PV, N_E))).astype(np.float32))
            w_sste_all[ai].append(((rng.random((N_SST, N_E)) < 0.25) * rng.uniform(0.05, 0.10, size=(N_SST, N_E))).astype(np.float32))

        w_ff14.append((float(ff14_scale) * (rng.random((N_L, N_L)) < 0.45) * rng.uniform(0.11, 0.17, size=(N_L, N_L)) * ch_mask).astype(np.float32))
        w_ff4p.append((float(ff4p_scale) * (rng.random((N_L, N_L)) < 0.45) * rng.uniform(0.09, 0.14, size=(N_L, N_L)) * ch_mask).astype(np.float32))
        w_nmda_pfc.append(rng.uniform(0.005, 0.010, size=(2, 2 * N_L)).astype(np.float32))

        mm = (rng.random(2 * N_L) < float(p_err)).astype(np.float32)
        if np.sum(mm) < 2:
            mm[rng.choice(2 * N_L, size=max(2, int(round(2 * N_L * p_err))), replace=False)] = 1.0
        w_err_pfc.append((mm[None, :] * rng.uniform(0.045, 0.075, size=(2, 2 * N_L))).astype(np.float32))

        fbp4_raw = float(fb_pfc_v4_scale) * (rng.random((N_L, 2 * N_L)) < 0.25) * rng.uniform(0.025, 0.045, size=(N_L, 2 * N_L))
        if sparse_fb_frac < 1.0:
            tgt_m = (rng.random(2 * N_L) < float(sparse_fb_frac)).astype(np.float32)
            if np.sum(tgt_m) < 2:
                tgt_m[rng.choice(2 * N_L, size=2, replace=False)] = 1.0
            fbp4_raw = fbp4_raw * tgt_m[None, :]
        w_fbp4.append(fbp4_raw.astype(np.float32))
        w_fb41.append((float(fb_v4_v1_scale) * (rng.random((N_L, 2 * N_L)) < 0.25) * rng.uniform(0.025, 0.045, size=(N_L, 2 * N_L))).astype(np.float32))

        wt = np.zeros((2, N_TRACE), dtype=np.float32)
        wt[0, : N_TRACE // 2] = 1.0
        wt[1, N_TRACE // 2 :] = 1.0
        w_tr.append(wt)

    return {
        "W_ee_all": jnp.stack([jnp.asarray(np.stack(w_ee_all[ai])) for ai in range(3)], axis=0),
        "W_epv_all": jnp.stack([jnp.asarray(np.stack(w_epv_all[ai])) for ai in range(3)], axis=0),
        "W_esst_all": jnp.stack([jnp.asarray(np.stack(w_esst_all[ai])) for ai in range(3)], axis=0),
        "W_pve_all": jnp.stack([jnp.asarray(np.stack(w_pve_all[ai])) for ai in range(3)], axis=0),
        "W_sste_all": jnp.stack([jnp.asarray(np.stack(w_sste_all[ai])) for ai in range(3)], axis=0),
        "W_ff_v1_v4": jnp.asarray(np.stack(w_ff14)),
        "W_ff_v4_pfc": jnp.asarray(np.stack(w_ff4p)),
        "W_v1_pfc_nmda": jnp.asarray(np.stack(w_nmda_pfc)),
        "W_err_pfc": jnp.asarray(np.stack(w_err_pfc)),
        "W_fb_pfc_v4": jnp.asarray(np.stack(w_fbp4)),
        "W_fb_v4_v1": jnp.asarray(np.stack(w_fb41)),
        "W_v1_trace": jnp.asarray(np.stack(w_tr)),
    }


def build_cb_runner(
    S: int,
    *,
    bg_jump: float = 0.14,
    tonic_mv: float = 11.0,
    ext_v1_m_gain: float = 0.045,
    err_pfc_gain: float = 1.40,
    nmda_v4_gain: float = 0.08,
    pfc_inh_scale: float = 1.15,
    v4_spont_base: float = 0.06,
    v4_gate_thresh: float = 0.08,
    ms_std_u: float = 0.18,
    use_v1_std: bool = True,
    use_ms_std: bool = True,
):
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
    v4_base = jnp.float32(v4_spont_base)
    tau_slow = jnp.asarray(TAU_SLOW_NP, dtype=jnp.float32)[None, :]
    inv_tau_slow = jnp.float32(1.0) / tau_slow
    dec_slow_decay = jnp.exp(-dt_s * inv_tau_slow)
    alpha_slow_j = jnp.float32(ALPHA_SLOW)
    theta_h = jnp.asarray(THETA_H_NP, dtype=jnp.float32)[None, :]
    iti_decay_std = jnp.float32(math.exp(-2.000 / 0.65))
    iti_decay_z_slow = jnp.exp(-jnp.float32(2.000) * inv_tau_slow)
    bg_j = jnp.float32(bg_jump)
    ton_j = jnp.float32(tonic_mv)
    ext_j = jnp.float32(ext_v1_m_gain)
    err_g = jnp.float32(err_pfc_gain)
    nmda_g = jnp.float32(nmda_v4_gain)
    pfc_inh_j = jnp.float32(pfc_inh_scale)
    gate_th = jnp.float32(v4_gate_thresh)
    u_ms_j = jnp.float32(ms_std_u)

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

        def _run_slot(state, u_ab_slot, pred_ab, key_slot):
            def _step(carry, xs):
                (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, x_ms, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                ) = carry
                u_ab, t_idx = xs
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)

                if use_v1_std:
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
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst, sp1_all = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb_v4_v1, jnp.zeros((S, 2 * N_L), jnp.float32),
                    weights_dict["W_ee_all"][0], weights_dict["W_epv_all"][0], weights_dict["W_esst_all"][0],
                    weights_dict["W_pve_all"][0], weights_dict["W_sste_all"][0], k1, jnp.float32(1.0),
                    ms_scale_ab=x_ms if use_ms_std else None,
                )
                if use_ms_std:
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

                drv_sl = jnp.einsum("si,sij->sj", r_v4_norm, weights_dict["W_v1_trace"])
                rate_sl = inv_tau_slow + alpha_slow_j * drv_sl
                z_sl_inf = (alpha_slow_j * drv_sl) / rate_sl
                z_sl_stim = z_sl_inf + (z_slow - z_sl_inf) * jnp.exp(-rate_sl * dt_s)
                z_slow = jnp.clip(jnp.where(gate_sc > 0.5, z_sl_stim, z_slow * dec_slow_decay), 0.0, 1.0)

                err_ab = gate_sc * jnp.maximum(jnp.float32(0.0), r_v4_norm - pred_ab)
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
                    x_std, x_ms, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                )
                return new_carry, (jnp.concatenate([sp1_all, sp4_all, spp_all], axis=1), r_v4_norm, gate_sc[:, 0])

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
                z_sl = st[20]
                h_pre = jnp.exp(-0.5 * ((z_sl - theta_h) / jnp.float32(THETA_SIGMA)) ** 2) * (z_sl > jnp.float32(0.12))
                pred_ab = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_pre), 0.0, 1.5)
                st_out, (sp_t, r_v4_hist, gate_hist) = _run_slot(st, u_slot, pred_ab, slot_k)
                r_slot = jnp.mean(r_v4_hist[t_skip:], axis=0)
                do_upd = (plastic_f > 0.5) & (jnp.mean(gate_hist[t_skip:]) > 0.25)
                dw = jnp.float32(0.30) * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - jnp.float32(0.01) * (W_p * h_pre[:, None, :])
                W_p_new = jnp.where(do_upd, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
                sp_50 = jnp.mean(sp_t.reshape(50, 5, S, 288), axis=1) * jnp.float32(500.0)
                return (st_out, W_p_new), sp_50.transpose(1, 2, 0)

            (st, W_p), sp_9 = jax.lax.scan(_slot_step, (st_init, W_p_init), (slot_is_stim, slot_stim_pos, ks))
            x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_decay_std if use_v1_std else jnp.ones_like(st[18])
            xm_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[19]) * iti_decay_std if use_ms_std else jnp.ones_like(st[19])
            z_sl_new = st[20] * iti_decay_z_slow
            st = (*st[:18], x_new, xm_new, z_sl_new, *st[21:])
            return (st, W_p), (sp_9[5], sp_9[7], sp_9[6, :, :, -10:])

        (st_end, W_end), (p3_all, p4_all, pre4_all) = jax.lax.scan(
            _trial_step, (init_state, W_pred_init), (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32))
        )
        return st_end, W_end, p3_all, p4_all, pre4_all

    return _run_block


def main() -> None:
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()
    seeds = [2018]
    S = 1
    w_dict = build_cb_weights(seeds)
    run_blk = build_cb_runner(S)

    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (250, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (250, 2))],
        dtype=jnp.float32,
    )
    drv_d = jnp.zeros((250, 2), dtype=jnp.float32)

    hab = [generate_glo_block_sequences("habituation", 100, seed=2018 + 51000)]
    main_s = [generate_glo_block_sequences("main", 80, seed=2018 + 52000, lo_prob=0.80)]
    cw = [generate_glo_block_sequences("xxxx_yyyy_50_50", 100, seed=2018 + 53100)]
    ctrl = [generate_glo_block_sequences("xxxx_yyyy_50_50", 60, seed=2018 + 53200)]
    rrrr = [generate_glo_block_sequences("RRRR", 40, seed=2018 + 54000)]

    st0 = make_v2_init_state(S)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    st1, W1, _, _, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(hab)), drv_lut, drv_d, jnp.float32(1.0), w_dict, jax.random.PRNGKey(101))
    _, _, mp3, mp4, _ = run_blk(st1, W1, jnp.asarray(_encode_seqs(main_s)), drv_lut, drv_d, jnp.float32(1.0), w_dict, jax.random.PRNGKey(202))
    stc1, Wc1, _, _, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(cw)), drv_lut, drv_d, jnp.float32(1.0), w_dict, jax.random.PRNGKey(301))
    _, _, cp3, cp4, _ = run_blk(stc1, Wc1, jnp.asarray(_encode_seqs(ctrl)), drv_lut, drv_d, jnp.float32(1.0), w_dict, jax.random.PRNGKey(302))
    _, _, _, rp4, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(rrrr)), drv_lut, drv_d, jnp.float32(0.0), w_dict, jax.random.PRNGKey(404))

    mp3n = np.asarray(mp3)[:, 0]
    mp4n = np.asarray(mp4)[:, 0]
    cp3n = np.asarray(cp3)[:, 0]
    cp4n = np.asarray(cp4)[:, 0]
    rp4n = np.asarray(rp4)[:, 0]
    p4_tok = _encode_seqs(rrrr)[:, 0, 3]
    r_lo = np.mean(rp4n[p4_tok == 1], axis=(0, 2))
    r_go = np.mean(rp4n[p4_tok == 0], axis=(0, 2))
    fsi = np.abs(r_lo - r_go) / np.maximum(r_lo + r_go, 1e-6)

    m_lo = np.array([s == ("A", "A", "A", "B") for s in main_s[0]])
    c_lo = np.array([s == ("B", "B", "B", "B") for s in ctrl[0]])
    md = mp4n - mp3n
    cd = cp4n - cp3n

    print(f"[CB DIAG] done in {time.perf_counter() - t0:.1f}s")
    for ai, a in enumerate(("V1", "V4", "PFC")):
        o = ai * 96
        r_e = float(np.mean(mp4n[:, o : o + 72]))
        r_pv = float(np.mean(mp4n[:, o + 72 : o + 84]))
        r_sst = float(np.mean(mp4n[:, o + 84 : o + 96]))
        lo_e = float(np.mean(md[m_lo, o : o + 72]) - np.mean(cd[c_lo, o : o + 72]))
        lo_m = float(np.mean(md[m_lo, o : o + 24]) - np.mean(cd[c_lo, o : o + 24]))
        lo_s = float(np.mean(md[m_lo, o + 24 : o + 48]) - np.mean(cd[c_lo, o + 24 : o + 48]))
        lo_d = float(np.mean(md[m_lo, o + 48 : o + 72]) - np.mean(cd[c_lo, o + 48 : o + 72]))
        go_e = float(np.mean(md[~m_lo, o : o + 72]) - np.mean(cd[~c_lo, o : o + 72]))
        go_pv = float(np.mean(md[~m_lo, o + 72 : o + 84]) - np.mean(cd[~c_lo, o + 72 : o + 84]))
        go_sst = float(np.mean(md[~m_lo, o + 84 : o + 96]) - np.mean(cd[~c_lo, o + 84 : o + 96]))
        lo_pv = float(np.mean(md[m_lo, o + 72 : o + 84]) - np.mean(cd[c_lo, o + 72 : o + 84]))
        lo_sst = float(np.mean(md[m_lo, o + 84 : o + 96]) - np.mean(cd[c_lo, o + 84 : o + 96]))
        fsi_a = float(np.mean(fsi[o : o + 72]))
        print(
            f"  {a:3s}: E={r_e:5.2f} PV={r_pv:5.2f} SST={r_sst:5.2f} | |FSI|={fsi_a:.3f} | "
            f"LO E={lo_e:+.2f} (M={lo_m:+.2f} S={lo_s:+.2f} D={lo_d:+.2f}) PV={lo_pv:+.2f} SST={lo_sst:+.2f} | "
            f"GO E={go_e:+.2f} PV={go_pv:+.2f} SST={go_sst:+.2f}"
        )


if __name__ == "__main__":
    main()
