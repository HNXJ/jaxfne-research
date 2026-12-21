#!/usr/bin/env python3
"""Block 1 — Zero-tuning baseline evaluation of glo_full288 against PMC11741236.

Evaluates two baseline arms on DEV_SEEDS_8 = [2018..2025] (seed 2026 strictly locked,
zero stimulus omissions, exact Westerberg-Xiong 500+500 ms protocol):
  1. M_Base_288_AsIs: exact glo_full288.py weights & equations (no tuning)
  2. M_Base_288_StrictCausal: identical EXCEPT removing the two audited shortcuts:
       (a) direct sensory bypass 0.045 * eff_ab into V4_M -> 0.0
       (b) external is_stim_f clock flag -> causal self-gating from delayed V4_S spikes

Outputs:
  results/fixation_boat/fixation_glo_orig_baseline_v1.json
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
    N_FAST,
    N_L,
    N_PV,
    N_SST,
    N_TOT,
    N_TRACE,
    TAU_SLOW_NP,
    THETA_H_NP,
    THETA_SIGMA,
    assert_omission_free,
    build_calibrated_weights,
    guard_seed,
    make_init_state,
)
from jomission.fixation_boat.glo_replication_eval import evaluate_glo_replication_battery  # noqa: E402
from jomission.paradigm.glo_protocols import generate_glo_block_sequences  # noqa: E402

DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_orig_baseline_v1.json"

N_HAB = 120
N_MAIN = 100
N_CTRL = 80
N_PLO = 80
N_RRRR = 40


def _build_per_unit_wx_runner(
    S: int,
    *,
    v4_direct_bypass: float,
    use_is_stim_flag: bool,
    v4_spont_base: float = 0.12,
    err_pfc_gain: float = 0.15,
    nmda_v4_gain: float = 0.08,
    pfc_inh_scale: float = 1.15,
    lr_scale: float = 1.0,
    v4_gate_thresh: float = 0.10,
):
    """Exact glo_full288.py dynamics with per-unit 10 ms binned spike recorder for P3/P4/preP4."""
    import jax
    import jax.numpy as jnp

    dt_ms_val = 2.0
    t_p = 250  # 500 ms @ 2 ms
    t_d = 250  # 500 ms @ 2 ms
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
    ref_steps = 1
    t_skip = 30  # 60 ms @ 2 ms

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
    lr_j = jnp.float32(0.30 * float(lr_scale))
    wd_j = jnp.float32(0.01 * float(lr_scale))
    err_g = jnp.float32(err_pfc_gain)
    nmda_g = jnp.float32(nmda_v4_gain)
    pfc_inh_j = jnp.float32(pfc_inh_scale)
    bypass_j = jnp.float32(v4_direct_bypass)
    gate_th = jnp.float32(v4_gate_thresh)

    def _area_step(v, ref, ga, gpv, gsst, gn, ext_m, ext_sd, nmda_sd, W_ee, W_epv, W_esst, W_pve, W_sste, k_bg, inh_scale):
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
        ref = jnp.where(sp, ref_steps, jnp.maximum(0, ref - 1))

        sp_e = sp[:, :N_E].astype(jnp.float32)
        sp_pv = sp[:, N_E : N_E + N_PV].astype(jnp.float32)
        sp_sst = sp[:, N_E + N_PV :].astype(jnp.float32)
        ga = ga.at[:, :N_E].add(jnp.einsum("si,sij->sj", sp_e, W_ee))
        ga = ga.at[:, N_E : N_E + N_PV].add(jnp.einsum("si,sij->sj", sp_e, W_epv))
        ga = ga.at[:, N_E + N_PV :].add(jnp.einsum("si,sij->sj", sp_e, W_esst))
        gpv = gpv + inh_scale * jnp.einsum("si,sij->sj", sp_pv, W_pve)
        gsst = gsst + inh_scale * jnp.einsum("si,sij->sj", sp_sst, W_sste)
        return v, ref, ga, gpv, gsst, gn, sp_e, sp_pv, sp_sst, sp.astype(jnp.float32)

    @jax.jit
    def _run_block(init_state, W_pred_init, seq_idx, drv_lut, drv_d, plastic_f, weights_dict, key_base):
        W_ee_all = weights_dict["W_ee_all"]
        W_epv_all = weights_dict["W_epv_all"]
        W_esst_all = weights_dict["W_esst_all"]
        W_pve_all = weights_dict["W_pve_all"]
        W_sste_all = weights_dict["W_sste_all"]
        W_ff_v1_v4 = weights_dict["W_ff_v1_v4"]
        W_ff_v4_pfc = weights_dict["W_ff_v4_pfc"]
        W_v1_pfc_nmda = weights_dict["W_v1_pfc_nmda"]
        W_err_pfc = weights_dict["W_err_pfc"]
        W_fb_pfc_v4 = weights_dict["W_fb_pfc_v4"]
        W_fb_v4_v1 = weights_dict["W_fb_v4_v1"]
        W_v1_trace = weights_dict["W_v1_trace"]

        slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)
        drv_d_b = jnp.broadcast_to(drv_d[:, None, :], (t_p, S, 2))

        def _run_slot(state, u_ab_slot, pred_ab, is_stim_f, key_slot):
            def _step(carry, xs):
                (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, z_slow, z_fast, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                ) = carry
                u_ab, t_idx = xs
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)

                x_std = jnp.clip(
                    x_std + (jnp.float32(1.0) - x_std) * (dt_s / jnp.float32(0.65))
                    - jnp.float32(0.35) * u_ab * x_std * dt_s * jnp.float32(3.5),
                    0.20,
                    1.0,
                )
                eff_ab = u_ab * x_std

                ext_v1_m = jnp.concatenate([
                    jnp.broadcast_to(jnp.float32(0.085) * c_ampa * eff_ab[:, 0:1], (S, HALF_L)),
                    jnp.broadcast_to(jnp.float32(0.085) * c_ampa * eff_ab[:, 1:2], (S, HALF_L)),
                ], axis=1)
                fb_v4_v1 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], W_fb_v4_v1)
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, sp1_pv, sp1_sst, sp1_all = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb_v4_v1, jnp.zeros((S, 2 * N_L), jnp.float32),
                    W_ee_all[0], W_epv_all[0], W_esst_all[0], W_pve_all[0], W_sste_all[0], k1, jnp.float32(1.0),
                )

                ff_14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], W_ff_v1_v4)
                ext_v4_m = ff_14 + jnp.concatenate([
                    jnp.broadcast_to(bypass_j * c_ampa * eff_ab[:, 0:1], (S, HALF_L)),
                    jnp.broadcast_to(bypass_j * c_ampa * eff_ab[:, 1:2], (S, HALF_L)),
                ], axis=1)
                fb_pfc_v4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], W_fb_pfc_v4)
                v4, r4, ga4, gpv4, gsst4, gn4, sp4_e, sp4_pv, sp4_sst, sp4_all = _area_step(
                    v4, r4, ga4, gpv4, gsst4, gn4, ext_v4_m, fb_pfc_v4, jnp.zeros((S, 2 * N_L), jnp.float32),
                    W_ee_all[1], W_epv_all[1], W_esst_all[1], W_pve_all[1], W_sste_all[1], k4, jnp.float32(1.0),
                )

                v4_s_delayed = ff4p_buf[:, 0, :]
                v4_ab_inst = jnp.stack([
                    v4_s_delayed[:, :HALF_L].sum(axis=1),
                    v4_s_delayed[:, HALF_L:].sum(axis=1),
                ], axis=1) * v4_rate_gain
                r_v4_ab = dec_v4_read * r_v4_ab + (jnp.float32(1.0) - dec_v4_read) * v4_ab_inst
                v4_ev = jnp.maximum(jnp.float32(0.0), r_v4_ab - v4_base)
                r_v4_norm = v4_ev / (jnp.float32(0.35) + jnp.float32(0.65) * (v4_ev[:, 0:1] + v4_ev[:, 1:2]))

                # Causal self-gate from delayed V4_S evoked activity vs external is_stim_f flag
                if use_is_stim_flag:
                    gate_sc = jnp.full((S, 1), is_stim_f, dtype=jnp.float32)
                else:
                    v4_ev_sum = v4_ev[:, 0:1] + v4_ev[:, 1:2]
                    gate_sc = (v4_ev_sum > gate_th).astype(jnp.float32)

                drv_sl = jnp.einsum("si,sij->sj", r_v4_norm, W_v1_trace)
                rate_sl = inv_tau_slow + alpha_slow_j * drv_sl
                z_sl_inf = (alpha_slow_j * drv_sl) / rate_sl
                z_sl_stim = z_sl_inf + (z_slow - z_sl_inf) * jnp.exp(-rate_sl * dt_s)
                z_sl_dec = z_slow * dec_slow_decay
                z_slow = jnp.clip(jnp.where(gate_sc > 0.5, z_sl_stim, z_sl_dec), 0.0, 1.0)

                err_ab = gate_sc * jnp.maximum(jnp.float32(0.0), r_v4_norm - pred_ab)
                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, W_ff_v4_pfc)
                err_pfc = err_g * c_ampa * jnp.einsum("si,sij->sj", err_ab, W_err_pfc)
                nmda_pfc = nmda_g * c_nmda * jnp.einsum("si,sij->sj", r_v4_norm, W_v1_pfc_nmda)
                vp, rp, gap, gpvp, gsstp, gnp, spp_e, spp_pv, spp_sst, spp_all = _area_step(
                    vp, rp, gap, gpvp, gsstp, gnp, ff_4p, err_pfc, nmda_pfc,
                    W_ee_all[2], W_epv_all[2], W_esst_all[2], W_pve_all[2], W_sste_all[2], kp, pfc_inh_j,
                )

                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, N_L : 2 * N_L]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, N_L : 2 * N_L]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * N_L : 3 * N_L]], axis=1)

                new_carry = (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, z_slow, z_fast, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                )
                sp_288 = jnp.concatenate([sp1_all, sp4_all, spp_all], axis=1)  # (S, 288)
                return new_carry, (sp_288, r_v4_norm, gate_sc[:, 0])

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
                z_sl = st[19]
                h_pre = jnp.exp(-0.5 * ((z_sl - theta_h) / jnp.float32(THETA_SIGMA)) ** 2) * (z_sl > jnp.float32(0.12))
                pred_ab = jnp.clip(jnp.einsum("scr,sr->sc", W_p, h_pre), 0.0, 1.5)
                if use_is_stim_flag:
                    pred_ab = is_stim_f * pred_ab
                st_out, (sp_t, r_v4_hist, gate_hist) = _run_slot(st, u_slot, pred_ab, is_stim_f, slot_k)
                r_slot = jnp.mean(r_v4_hist[t_skip:], axis=0)
                if use_is_stim_flag:
                    do_upd = (plastic_f > 0.5) & (is_stim_f > 0.5)
                else:
                    # Causal self-gated plasticity update: updates when V4_S detected stimulus presence
                    do_upd = (plastic_f > 0.5) & (jnp.mean(gate_hist[t_skip:]) > 0.25)
                dw = lr_j * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - wd_j * (W_p * h_pre[:, None, :])
                W_p_new = jnp.where(do_upd, jnp.clip(W_p + dw, 0.0, 2.5), W_p)
                # Downsample 250 steps (2 ms) -> 50 bins (10 ms) in Hz
                sp_50 = jnp.mean(sp_t.reshape(50, 5, S, 288), axis=1) * jnp.float32(500.0)
                return (st_out, W_p_new), sp_50.transpose(1, 2, 0)  # (S, 288, 50)

            (st, W_p), sp_9 = jax.lax.scan(_slot_step, (st_init, W_p_init), (slot_is_stim, slot_stim_pos, ks))
            x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_decay_std
            z_sl_new = st[19] * iti_decay_z_slow
            st = (*st[:18], x_new, z_sl_new, *st[20:])
            # sp_9 indices: 5=p3, 6=d3 (last 10 bins = -100..0 ms), 7=p4
            return (st, W_p), (sp_9[5], sp_9[7], sp_9[6, :, :, -10:])

        (st_end, W_end), (p3_all, p4_all, pre4_all) = jax.lax.scan(
            _trial_step, (init_state, W_pred_init), (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32))
        )
        return st_end, W_end, p3_all, p4_all, pre4_all

    return _run_block


def _encode_seqs(streams_per_seed: list[list[tuple[str, str, str, str]]]) -> np.ndarray:
    """Return shape (T, S, 4) int32 where A=0, B=1."""
    assert_omission_free(streams_per_seed)
    S = len(streams_per_seed)
    T = len(streams_per_seed[0])
    arr = np.zeros((T, S, 4), dtype=np.int32)
    for si, seqs in enumerate(streams_per_seed):
        for ti, seq in enumerate(seqs):
            for k, tok in enumerate(seq):
                arr[ti, si, k] = 0 if tok == "A" else 1
    return arr


def _run_arm(arm_name: str, *, v4_direct_bypass: float, use_is_stim_flag: bool) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()
    S = len(DEV_SEEDS_8)
    w_dict = build_calibrated_weights(DEV_SEEDS_8, coupled=True, fb_scale=1.0)
    run_blk = _build_per_unit_wx_runner(
        S, v4_direct_bypass=v4_direct_bypass, use_is_stim_flag=use_is_stim_flag
    )
    drv_lut = jnp.array(
        [np.broadcast_to(np.array([1.0, 0.0], np.float32), (250, 2)),
         np.broadcast_to(np.array([0.0, 1.0], np.float32), (250, 2))],
        dtype=jnp.float32,
    )
    drv_d = jnp.zeros((250, 2), dtype=jnp.float32)

    # Counterbalanced std/odd across seeds (even idx: AAAB/AAAA; odd idx: BBBA/BBBB)
    def _gen(block_type: str, n_tr: int, offset: int, lo_prob: float = 0.80):
        out = []
        for si, sv in enumerate(DEV_SEEDS_8):
            if si % 2 == 0:
                std_s, odd_s = ("A", "A", "A", "B"), ("A", "A", "A", "A")
            else:
                std_s, odd_s = ("B", "B", "B", "A"), ("B", "B", "B", "B")
            out.append(generate_glo_block_sequences(block_type, n_tr, seed=sv + offset, std_seq=std_s, odd_seq=odd_s, lo_prob=lo_prob))
        return out

    hab_seqs = _gen("habituation", N_HAB, 51000)
    main_seqs = _gen("main", N_MAIN, 52000, lo_prob=0.80)
    ctrl_seqs = _gen("xxxx_yyyy_50_50", N_CTRL, 53000)
    rrrr_seqs = _gen("RRRR", N_RRRR, 54000)

    # Main run: Hab -> Main (plastic) -> Ctrl (static, fresh state matched weights? Continuous state with frozen W matches session!)
    st0 = make_init_state(S, dt_ms_val=2.0)
    W0 = jnp.zeros((S, 2, N_TRACE), dtype=jnp.float32)
    st1, W1, hab_p3, hab_p4, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(hab_seqs)), drv_lut, drv_d, jnp.float32(1.0), w_dict, jax.random.PRNGKey(101))
    st2, W2, m_p3, m_p4, m_pre4 = run_blk(st1, W1, jnp.asarray(_encode_seqs(main_seqs)), drv_lut, drv_d, jnp.float32(1.0), w_dict, jax.random.PRNGKey(202))
    _, _, c_p3, c_p4, _ = run_blk(st2, W2, jnp.asarray(_encode_seqs(ctrl_seqs)), drv_lut, drv_d, jnp.float32(0.0), w_dict, jax.random.PRNGKey(303))

    # Feature selectivity block (RRRR)
    _, _, _, r_p4, _ = run_blk(st0, W0, jnp.asarray(_encode_seqs(rrrr_seqs)), drv_lut, drv_d, jnp.float32(0.0), w_dict, jax.random.PRNGKey(404))
    r_p4_np = np.asarray(r_p4).transpose(1, 0, 2, 3)  # (S, N_RRRR, 288, 50)
    rrrr_arr = _encode_seqs(rrrr_seqs)  # (T, S, 4)
    fsi_lo = np.zeros((S, 288), dtype=np.float64)
    fsi_go = np.zeros((S, 288), dtype=np.float64)
    for si in range(S):
        p4_tok = rrrr_arr[:, si, 3]
        # Counterbalanced: for even si, LO ori = B (1), GO ori = A (0)
        lo_tok = 1 if si % 2 == 0 else 0
        go_tok = 1 - lo_tok
        fsi_lo[si] = np.mean(r_p4_np[si, p4_tok == lo_tok], axis=(0, 2))
        fsi_go[si] = np.mean(r_p4_np[si, p4_tok == go_tok], axis=(0, 2))

    # Convert to (S, T, 288, 50)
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

    # p_LO context-probability sweep: {100%, 80%, 12.5%} reusing same learned weights W1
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
                vals = [
                    float(np.mean(mp4_np[si, main_is_lo[si], lo_idx, :] - mp3_np[si, main_is_lo[si], lo_idx, :])) - c_arr_lo_mean[a][si]
                    for si in range(S)
                ]
                plo_means_hz[a][p_lbl] = vals
            continue
        p_seqs = _gen("main", N_PLO, 55000 + key_i, lo_prob=p_val)
        _, _, pp3, pp4, _ = run_blk(st1, W1, jnp.asarray(_encode_seqs(p_seqs)), drv_lut, drv_d, jnp.float32(1.0), w_dict, jax.random.PRNGKey(key_i))
        pp3_np = np.asarray(pp3).transpose(1, 0, 2, 3)
        pp4_np = np.asarray(pp4).transpose(1, 0, 2, 3)
        for si in range(S):
            std_s = ("A", "A", "A", "B") if si % 2 == 0 else ("B", "B", "B", "A")
            is_lo = np.array([s == std_s for s in p_seqs[si]], dtype=bool)
            for ai, a in enumerate(("V1", "V4", "PFC")):
                lo_idx = slice(ai * 96, ai * 96 + 72)
                if np.any(is_lo):
                    v = float(np.mean(pp4_np[si, is_lo, lo_idx, :] - pp3_np[si, is_lo, lo_idx, :])) - c_arr_lo_mean[a][si]
                else:
                    v = 0.0
                plo_means_hz[a][p_lbl].append(v)

    # Habituation adaptation (first 20 vs last 20 trials of habituation)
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
        n_perm=500,
        rng_seed=12345,
    )

    # Mean physiological firing rates per area & cell type
    rates_hz = {}
    for ai, a in enumerate(("V1", "V4", "PFC")):
        off = ai * 96
        rates_hz[a] = {
            "E": float(np.mean(mp4_np[:, :, off : off + 72, :])),
            "PV": float(np.mean(mp4_np[:, :, off + 72 : off + 84, :])),
            "SST": float(np.mean(mp4_np[:, :, off + 84 : off + 96, :])),
        }

    wall = float(time.perf_counter() - t0)
    print(f"[{arm_name}] done in {wall:.1f}s | rates E: V1={rates_hz['V1']['E']:.2f} V4={rates_hz['V4']['E']:.2f} PFC={rates_hz['PFC']['E']:.2f}", flush=True)
    for pid, gd in eval_out["proposition_grades"].items():
        print(f"  {pid}: {gd['grade']:12s} | { {k: v for k, v in gd.items() if k != 'grade'} }", flush=True)

    return {
        "arm_name": arm_name,
        "v4_direct_bypass": v4_direct_bypass,
        "use_is_stim_flag": use_is_stim_flag,
        "wall_clock_s": wall,
        "mean_rates_hz_p4": rates_hz,
        "evaluation": eval_out,
    }


def main() -> None:
    for s in DEV_SEEDS_8:
        guard_seed(s)
    t0 = time.perf_counter()
    res_asis = _run_arm("M_Base_288_AsIs", v4_direct_bypass=0.045, use_is_stim_flag=True)
    res_causal = _run_arm("M_Base_288_StrictCausal", v4_direct_bypass=0.0, use_is_stim_flag=False)

    receipt = {
        "schema_version": "fixation_glo_orig_baseline_v1",
        "protocol_id": "FIXATION-GLO-ORIG-REPLICATION-BLOCK1-V1",
        "spec_path": "docs/programme/SPEC_FIXATION_GLO_ORIGINAL_REPLICATION_MATRIX.md",
        "spec_sha": "cbf72fcb",
        "empirical_reference": "Westerberg-Xiong et al. 2025-09-25 bioRxiv v4 (PMC11741236)",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "k_v_neural_arms": 0.0,
        "target_driven_tuning": False,
        "wall_clock_s": float(time.perf_counter() - t0),
        "arms": {
            "M_Base_288_AsIs": res_asis,
            "M_Base_288_StrictCausal": res_causal,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[BLOCK 1 DONE] Wrote {OUT_JSON} in {receipt['wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
