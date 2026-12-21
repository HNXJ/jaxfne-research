#!/usr/bin/env python3
"""Block 2b — Paired-plasticity control + cascaded V1 M->S STD mechanistic screen.

Fixes the two root causes exposed by Blocks 1 & 2 (DEV_SEEDS_4 = [2018..2021],
seed 2026 strictly locked, zero omissions, zero condition labels,
v4_direct_bypass=0.0, use_is_stim_flag=False, zero_u_ab_oracle_in_pfc=True, k_v=0.0):
  1. Paired-plasticity control protocol matching PMC11741236 Fig. 1b:
       Main:        120 hab (xxxy)        -> 100 main (80/20 xxxy/xxxx), plastic ON
       Paired Ctrl: 120 warmup (50/50)    ->  80 ctrl (50/50 xxxx/yyyy), plastic ON
     Both start from matched (st0, W0) with the exact same online learning rule.
  2. Biophysical intracortical V1 M->S Tsodyks-Markram STD (x_ms driven strictly by
     V1_M spikes per orientation channel, tau_rec=0.65 s) + feature-selective M->S
     connectivity (p=0.45, ch_mask) + S->S amplification.

Evaluates 5 discriminating arms on DEV_SEEDS_4:
  - B0_Base_StrictCausal_FixedCtrl
  - B1_CascadedL23_Amp
  - B2_CascadedL23_DenseGO
  - B3a_CascadedL23_SparseGO_UniformEI
  - B3b_CascadedL23_SparseGO_LaminarEI

Outputs:
  results/fixation_boat/fixation_glo_orig_mechanistic_screen_v2.json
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
from jomission.fixation_boat.glo_replication_eval import evaluate_glo_replication_battery  # noqa: E402
from jomission.paradigm.glo_protocols import generate_glo_block_sequences  # noqa: E402

DEV_SEEDS_4 = [2018, 2019, 2020, 2021]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_orig_mechanistic_screen_v2.json"

N_HAB = 120
N_MAIN = 100
N_CTRL = 80
N_PLO = 80
N_RRRR = 40


def build_v2_weights(
    seeds: list[int],
    *,
    use_cascaded_ms: bool = True,
    ms_gain: float = 1.65,
    ss_gain: float = 2.4,
    ff14_scale: float = 2.1,
    ff4p_scale: float = 1.7,
    p_err: float = 0.30,
    fb_pfc_v4_scale: float = 1.0,
    fb_v4_v1_scale: float = 1.0,
    laminar_ei: bool = False,
    sparse_fb_frac: float = 1.0,
) -> dict[str, Any]:
    """Label-free, strictly physiological weights for Block 2b/3."""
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
            if use_cascaded_ms:
                # Feature-selective L4->L2/3 feedforward pathway (p=0.45 matching W_ff)
                ms_block = (rng.random((N_L, N_L)) < 0.45) * rng.uniform(0.065, 0.105, size=(N_L, N_L)) * ch_mask * float(ms_gain)
                wee[:N_L, N_L : 2 * N_L] = ms_block
                wee[N_L : 2 * N_L, N_L : 2 * N_L] *= float(ss_gain)
            else:
                wee[:N_L, N_L : 2 * N_L] *= 2.8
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
            pick = rng.choice(2 * N_L, size=max(2, int(round(2 * N_L * p_err))), replace=False)
            mm[pick] = 1.0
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


def make_v2_init_state(S: int, dt_ms_val: float = 2.0):
    import jax.numpy as jnp

    ff_steps = max(1, int(round(16.0 / dt_ms_val)))
    fb_steps = max(1, int(round(40.0 / dt_ms_val)))

    def _area():
        return (
            jnp.full((S, N_TOT), -68.0, jnp.float32),
            jnp.zeros((S, N_TOT), jnp.int32),
            jnp.zeros((S, N_TOT), jnp.float32),
            jnp.zeros((S, N_E), jnp.float32),
            jnp.zeros((S, N_E), jnp.float32),
            jnp.zeros((S, N_E), jnp.float32),
        )

    return (
        *_area(), *_area(), *_area(),
        jnp.ones((S, 2), jnp.float32),     # 18: x_std (thalamocortical V1_M)
        jnp.ones((S, 2), jnp.float32),     # 19: x_ms  (intracortical V1 M->S spike-driven STD)
        jnp.zeros((S, N_TRACE), jnp.float32),  # 20: z_slow
        jnp.zeros((S, ff_steps, N_L), jnp.float32),  # 21
        jnp.zeros((S, ff_steps, N_L), jnp.float32),  # 22
        jnp.zeros((S, fb_steps, N_L), jnp.float32),  # 23
        jnp.zeros((S, fb_steps, N_L), jnp.float32),  # 24
        jnp.zeros((S, 2), jnp.float32),    # 25: r_v4_ab
    )


def build_v2_runner(
    S: int,
    *,
    use_v1_std: bool = True,
    use_ms_std: bool = True,
    v4_spont_base: float = 0.12,
    err_pfc_gain: float = 0.15,
    nmda_v4_gain: float = 0.08,
    pfc_inh_scale: float = 1.15,
    v4_gate_thresh: float = 0.10,
):
    """Strictly causal 288-neuron runner with optional spike-driven V1 M->S STD."""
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
    err_g = jnp.float32(err_pfc_gain)
    nmda_g = jnp.float32(nmda_v4_gain)
    pfc_inh_j = jnp.float32(pfc_inh_scale)
    gate_th = jnp.float32(v4_gate_thresh)

    def _area_step(
        v, ref, ga, gpv, gsst, gn, ext_m, ext_sd, nmda_sd,
        W_ee, W_epv, W_esst, W_pve, W_sste, k_bg, inh_scale,
        ms_scale_ab=None,
    ):
        bg = (jax.random.uniform(k_bg, shape=(S, N_TOT)) < p_bg).astype(jnp.float32)
        ga = ga * dec_ampa + jnp.float32(0.24) * bg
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
        v_inf = (jnp.float32(-70.0 + 11.0) + g_inh * jnp.float32(-80.0)) / g_tot
        v_next = v_inf + (v - v_inf) * jnp.exp(-g_tot * dt_ms / tau_m)
        v = jnp.where(act, v_next, jnp.float32(-65.0))
        sp = act & (v >= jnp.float32(-50.0))
        v = jnp.where(sp, jnp.float32(-65.0), v)
        ref = jnp.where(sp, 1, jnp.maximum(0, ref - 1))
        sp_e = sp[:, :N_E].astype(jnp.float32)
        sp_pv = sp[:, N_E : N_E + N_PV].astype(jnp.float32)
        sp_sst = sp[:, N_E + N_PV :].astype(jnp.float32)
        if ms_scale_ab is not None:
            # Apply intracortical M->S presynaptic vesicle availability x_ms strictly to V1_M->V1_S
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
                    jnp.broadcast_to(jnp.float32(0.085) * c_ampa * eff_ab[:, 0:1], (S, HALF_L)),
                    jnp.broadcast_to(jnp.float32(0.085) * c_ampa * eff_ab[:, 1:2], (S, HALF_L)),
                ], axis=1)
                fb_v4_v1 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], weights_dict["W_fb_v4_v1"])
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst, sp1_all = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb_v4_v1, jnp.zeros((S, 2 * N_L), jnp.float32),
                    weights_dict["W_ee_all"][0], weights_dict["W_epv_all"][0], weights_dict["W_esst_all"][0],
                    weights_dict["W_pve_all"][0], weights_dict["W_sste_all"][0], k1, jnp.float32(1.0),
                    ms_scale_ab=x_ms if use_ms_std else None,
                )
                # Spike-driven intracortical M->S STD update from V1_M spikes
                if use_ms_std:
                    m_rate_ab = jnp.stack([
                        jnp.mean(sp1_e[:, :HALF_L], axis=1),
                        jnp.mean(sp1_e[:, HALF_L:N_L], axis=1),
                    ], axis=1)  # spikes per 2 ms step
                    x_ms = jnp.clip(
                        x_ms + (jnp.float32(1.0) - x_ms) * (dt_s / jnp.float32(0.65))
                        - jnp.float32(0.18) * m_rate_ab * x_ms,
                        0.15, 1.0,
                    )
                else:
                    x_ms = jnp.ones_like(x_ms)

                # Pure V1_S -> V4_M feedforward (ZERO direct sensory bypass)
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


def _encode_seqs(streams_per_seed: list[list[tuple[str, str, str, str]]]) -> np.ndarray:
    assert_omission_free(streams_per_seed)
    S = len(streams_per_seed)
    T = len(streams_per_seed[0])
    arr = np.zeros((T, S, 4), dtype=np.int32)
    for si, seqs in enumerate(streams_per_seed):
        for ti, seq in enumerate(seqs):
            for k, tok in enumerate(seq):
                arr[ti, si, k] = 0 if tok == "A" else 1
    return arr


def run_v2_arm(
    arm_name: str,
    seeds: list[int],
    *,
    use_cascaded_ms: bool = True,
    use_v1_std: bool = True,
    use_ms_std: bool = True,
    ms_gain: float = 1.65,
    ss_gain: float = 2.4,
    ff14_scale: float = 2.1,
    ff4p_scale: float = 1.7,
    p_err: float = 0.30,
    err_pfc_gain: float = 0.15,
    fb_pfc_v4_scale: float = 1.0,
    fb_v4_v1_scale: float = 1.0,
    laminar_ei: bool = False,
    sparse_fb_frac: float = 1.0,
    plastic_on: bool = True,
    n_perm_pop: int = 300,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()
    S = len(seeds)
    w_dict = build_v2_weights(
        seeds,
        use_cascaded_ms=use_cascaded_ms,
        ms_gain=ms_gain,
        ss_gain=ss_gain,
        ff14_scale=ff14_scale,
        ff4p_scale=ff4p_scale,
        p_err=p_err,
        fb_pfc_v4_scale=fb_pfc_v4_scale,
        fb_v4_v1_scale=fb_v4_v1_scale,
        laminar_ei=laminar_ei,
        sparse_fb_frac=sparse_fb_frac,
    )
    run_blk = build_v2_runner(S, use_v1_std=use_v1_std, use_ms_std=use_ms_std, err_pfc_gain=err_pfc_gain)
    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (250, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (250, 2))],
        dtype=jnp.float32,
    )
    drv_d = jnp.zeros((250, 2), dtype=jnp.float32)

    def _gen(block_type: str, n_tr: int, offset: int, lo_prob: float = 0.80):
        out = []
        for si, sv in enumerate(seeds):
            if si % 2 == 0:
                std_s, odd_s = ("A", "A", "A", "B"), ("A", "A", "A", "A")
            else:
                std_s, odd_s = ("B", "B", "B", "A"), ("B", "B", "B", "B")
            out.append(generate_glo_block_sequences(block_type, n_tr, seed=sv + offset, std_seq=std_s, odd_seq=odd_s, lo_prob=lo_prob))
        return out

    hab_seqs = _gen("habituation", N_HAB, 51000)
    main_seqs = _gen("main", N_MAIN, 52000, lo_prob=0.80)
    ctrl_warm_seqs = _gen("xxxx_yyyy_50_50", N_HAB, 53100)
    ctrl_seqs = _gen("xxxx_yyyy_50_50", N_CTRL, 53200)
    rrrr_seqs = _gen("RRRR", N_RRRR, 54000)

    pf = jnp.float32(1.0 if plastic_on else 0.0)
    st0 = make_v2_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)

    # PAIRED-PLASTICITY PROTOCOL (identical online rule, matched initial state & warmup length):
    # Main session:    Hab (xxxy)        -> Main (80/20 xxxy/xxxx)
    st1, W1, hab_p3, hab_p4, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(hab_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(101))
    _, _, m_p3, m_p4, m_pre4 = run_blk(st1, W1, jnp.asarray(_encode_seqs(main_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(202))
    # Paired Control:  Warmup (50/50)    -> Ctrl (50/50 xxxx/yyyy)
    stc1, Wc1, _, _, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(ctrl_warm_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(301))
    _, _, c_p3, c_p4, _ = run_blk(stc1, Wc1, jnp.asarray(_encode_seqs(ctrl_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(302))

    # Feature selectivity block (RRRR)
    _, _, _, r_p4, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(rrrr_seqs)), drv_lut, drv_d, jnp.float32(0.0), w_dict, jax.random.PRNGKey(404))
    r_p4_np = np.asarray(r_p4).transpose(1, 0, 2, 3)
    rrrr_arr = _encode_seqs(rrrr_seqs)
    fsi_lo = np.zeros((S, 288), dtype=np.float64)
    fsi_go = np.zeros((S, 288), dtype=np.float64)
    for si in range(S):
        p4_tok = rrrr_arr[:, si, 3]
        lo_tok = 1 if si % 2 == 0 else 0
        go_tok = 1 - lo_tok
        fsi_lo[si] = np.mean(r_p4_np[si, p4_tok == lo_tok], axis=(0, 2))
        fsi_go[si] = np.mean(r_p4_np[si, p4_tok == go_tok], axis=(0, 2))

    mp3_np = np.asarray(m_p3).transpose(1, 0, 2, 3)
    mp4_np = np.asarray(m_p4).transpose(1, 0, 2, 3)
    mpre_np = np.asarray(m_pre4).transpose(1, 0, 2, 3)
    cp3_np = np.asarray(c_p3).transpose(1, 0, 2, 3)
    cp4_np = np.asarray(c_p4).transpose(1, 0, 2, 3)

    main_is_lo = np.zeros((S, N_MAIN), dtype=bool)
    ctrl_is_lo_ctrl = np.zeros((S, N_CTRL), dtype=bool)
    for si in range(S):
        std_s = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
        lo_ctrl_s = ("B", "B", "B", "B") if si % 2 == 0 else ("A", "A", "A", "A")
        main_is_lo[si] = [s == std_s for s in main_seqs[si]]
        ctrl_is_lo_ctrl[si] = [s == lo_ctrl_s for s in ctrl_seqs[si]]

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
        _, _, pp3, pp4, _ = run_blk(st1, W1, jnp.asarray(_encode_seqs(p_seqs)), drv_lut, drv_d, pf, w_dict, jax.random.PRNGKey(key_i))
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

    eval_out = evaluate_glo_replication_battery(
        main_p3=mp3_np,
        main_p4=mp4_np,
        main_pre4=mpre_np,
        main_is_lo=main_is_lo,
        ctrl_p3=cp3_np,
        ctrl_p4=cp4_np,
        ctrl_is_lo_ctrl=ctrl_is_lo_ctrl,
        plo_means_hz=plo_means_hz,
        fsi_r_lo=fsi_lo,
        fsi_r_go=fsi_go,
        hab_p4_minus_p3_first_vs_last=hab_adapt,
        n_perm=n_perm_pop,
        rng_seed=12345,
    )

    rates_hz = {}
    for ai, a in enumerate(("V1", "V4", "PFC")):
        off = ai * 96
        rates_hz[a] = {
            "E": float(np.mean(mp4_np[:, :, off : off + 72, :])),
            "PV": float(np.mean(mp4_np[:, :, off + 72 : off + 84, :])),
            "SST": float(np.mean(mp4_np[:, :, off + 84 : off + 96, :])),
        }

    wall = float(time.perf_counter() - t0)
    ev = eval_out
    print(
        f"[{arm_name}] {wall:.1f}s | E: V1={rates_hz['V1']['E']:.2f} V4={rates_hz['V4']['E']:.2f} PFC={rates_hz['PFC']['E']:.2f} "
        f"| V1 LO M={ev['areas']['V1']['M']['LO']['raw_hz']['mean']:+.2f} S={ev['areas']['V1']['S']['LO']['raw_hz']['mean']:+.2f} "
        f"| GO: V1={ev['areas']['V1']['E']['GO']['raw_hz']['mean']:+.2f} V4={ev['areas']['V4']['E']['GO']['raw_hz']['mean']:+.2f} PFC={ev['areas']['PFC']['E']['GO']['raw_hz']['mean']:+.2f} "
        f"| PV/SST GO={ev['areas']['PFC']['PV']['GO']['raw_hz']['mean']:+.2f}/{ev['areas']['PFC']['SST']['GO']['raw_hz']['mean']:+.2f} "
        f"| FSI V4={ev['feature_selectivity']['V4']['mean_abs_fsi']['mean']:.2f}",
        flush=True,
    )
    print("  Grades:", " ".join(f"{k}={v['grade'][0]}" for k, v in ev["proposition_grades"].items()), flush=True)
    return {
        "arm_name": arm_name,
        "config": {
            "use_cascaded_ms": use_cascaded_ms,
            "use_v1_std": use_v1_std,
            "use_ms_std": use_ms_std,
            "ms_gain": ms_gain,
            "ss_gain": ss_gain,
            "ff14_scale": ff14_scale,
            "ff4p_scale": ff4p_scale,
            "p_err": p_err,
            "err_pfc_gain": err_pfc_gain,
            "fb_pfc_v4_scale": fb_pfc_v4_scale,
            "fb_v4_v1_scale": fb_v4_v1_scale,
            "laminar_ei": laminar_ei,
            "sparse_fb_frac": sparse_fb_frac,
            "plastic_on": plastic_on,
        },
        "paired_plasticity_control": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "wall_clock_s": wall,
        "mean_rates_hz_p4": rates_hz,
        "evaluation": eval_out,
    }


def main() -> None:
    for s in DEV_SEEDS_4:
        guard_seed(s)
    t0 = time.perf_counter()
    specs = [
        ("B0_Base_StrictCausal_FixedCtrl", dict(use_cascaded_ms=False, use_ms_std=False, ff14_scale=1.0, ff4p_scale=1.0, p_err=0.30, err_pfc_gain=0.15, fb_pfc_v4_scale=1.0, fb_v4_v1_scale=1.0, laminar_ei=False)),
        ("B1_CascadedL23_Amp", dict(p_err=0.30, err_pfc_gain=0.15, fb_pfc_v4_scale=1.0, fb_v4_v1_scale=1.0, laminar_ei=False)),
        ("B2_CascadedL23_DenseGO", dict(p_err=0.30, err_pfc_gain=0.65, fb_pfc_v4_scale=1.0, fb_v4_v1_scale=1.0, laminar_ei=False)),
        ("B3a_CascadedL23_SparseGO_UniformEI", dict(p_err=0.125, err_pfc_gain=1.10, fb_pfc_v4_scale=1.20, fb_v4_v1_scale=0.10, laminar_ei=False, sparse_fb_frac=0.30)),
        ("B3b_CascadedL23_SparseGO_LaminarEI", dict(p_err=0.125, err_pfc_gain=1.10, fb_pfc_v4_scale=1.20, fb_v4_v1_scale=0.10, laminar_ei=True, sparse_fb_frac=0.30)),
    ]
    arms = {name: run_v2_arm(name, DEV_SEEDS_4, **kw) for name, kw in specs}

    receipt = {
        "schema_version": "fixation_glo_orig_mechanistic_screen_v2",
        "protocol_id": "FIXATION-GLO-ORIG-REPLICATION-BLOCK2B-SCREEN-V2",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_ORIGINAL_REPLICATION_MATRIX.md",
        "spec_sha": "cbf72fcb",
        "dev_seeds_screen": DEV_SEEDS_4,
        "paired_plasticity_control": True,
        "seed_2026_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "wall_clock_s": float(time.perf_counter() - t0),
        "arms": arms,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[BLOCK 2B DONE] Wrote {OUT_JSON} in {receipt['wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
