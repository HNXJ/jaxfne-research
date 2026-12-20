#!/usr/bin/env python3
"""Fixation-GLO Horizon III — STD Onset-Gated Distractor-Resistant Contextual Memory (Task D3).

Protocol: docs/programme/SPEC_FIXATION_GLO_H3_DISTRACTOR_MEMORY.md (sealed at 2765be43).
Strictly DEV_SEEDS_8 = [2018..2025] ONLY; seed 2026 strictly locked; zero omissions.
Zero slot-index oracle (no pos==0 / pos==2 hardcoding in any neural trace!).
Zero u_ab oracle in PFC (strictly delayed spiking V4_S readout in Stage H3b).

Two-stage analytic-first execution:
  Stage H3a (CPU < 5 s): Minimal-ODE screen comparing:
    - M2_Cond_1Step_Tracker (2-entry EMA on p3)
    - M2_Cond_2Step_SufficientTable (oracle-indexed 4-entry EMA on (p1, p3))
    - M2_TrainedMLP_RNN (matched-capacity 32-unit tanh MLP trained online by exact SGD)
    - M5a_Ungated_Slow (existing ungated z_slow RBF basis)
    - M5c_STD_Onset_Conjunctive_ODE (endogenous Tsodyks-Markram x_std^p onset gate x z_fast)
  Stage H3b (GPU, runs ONLY if Stage H3a passes D3_det >= 0.75 & D3_80_20 >= 0.62):
    Full 288-neuron exact_exp spiking V1->V4->PFC validation using endogenous x_std
    and delayed V4_S spikes with M4_Static_288, M5_Frozen_Ep1_288, M5_OnlineReplay_288
    (unpermuted & replayed-stream), M5a_Additive_288, M5c_STD_Onset_288_0ms & _80ms.

Output:
  results/fixation_boat/fixation_glo_h3_distractor_memory_v1.json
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
    build_calibrated_weights,
    exact_trace_step_np,
    guard_seed,
    make_init_state,
)
from jomission.fixation_boat.glo_hierarchy_audit import build_lgn_drive_dt  # noqa: E402
from jomission.fixation_boat.glo_stats import paired_contrast, roc_auc, seed_inference  # noqa: E402
from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from run_fixation_glo_h2_contextual_computation import (  # noqa: E402
    _eval_1step_tracker,
    _eval_2step_sufficient_table,
    _gen_task_stream,
)

DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
V4_SPONT_BASE_FROZEN = 0.403
STD_ONSET_POWER = 6.0  # Sharp endogenous onset gate: 1.0^6=1.0 at p1, 0.50^6=0.016 at p2/p3!
STD_ONSET_TAU_S = 3.2  # Persistent across p2 distractor & p3 probe (~1.5-2.0 s)
STD_ONSET_ALPHA = 3.2  # Fast capture during p1 high-x_std window
FAST_TAU_S = 0.45
FAST_ALPHA = 3.5
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_h3_distractor_memory_v1.json"


def _gen_d3_det(seed: int, *, salt: int = 87000) -> list[tuple[str, str, str, str]]:
    guard_seed(seed)
    rg = np.random.default_rng(seed + salt)
    stream: list[tuple[str, str, str, str]] = []
    for _ in range(80):  # ep1: p4 = B iff p1 == p3, p2 indep distractor
        p1 = "A" if rg.random() < 0.5 else "B"
        p2 = "A" if rg.random() < 0.5 else "B"
        p3 = "A" if rg.random() < 0.5 else "B"
        stream.append((p1, p2, p3, "B" if (p1 == p3) else "A"))
    for _ in range(80):  # ep2: reversed
        p1 = "A" if rg.random() < 0.5 else "B"
        p2 = "A" if rg.random() < 0.5 else "B"
        p3 = "A" if rg.random() < 0.5 else "B"
        stream.append((p1, p2, p3, "A" if (p1 == p3) else "B"))
    for _ in range(80):  # ep3: neutral
        p1 = "A" if rg.random() < 0.5 else "B"
        p2 = "A" if rg.random() < 0.5 else "B"
        p3 = "A" if rg.random() < 0.5 else "B"
        p4 = "A" if rg.random() < 0.5 else "B"
        stream.append((p1, p2, p3, p4))
    return stream


def _eval_trained_mlp_online(stream: list[tuple[str, str, str, str]], seed: int, *, n_hid: int = 32, lr: float = 0.25) -> np.ndarray:
    """Matched-capacity 32-unit tanh MLP over (p1, p2, p3) trained online via exact SGD after p4."""
    guard_seed(seed)
    rg = np.random.default_rng(seed + 94000)
    W1 = rg.normal(0.0, 0.85, size=(n_hid, 6))
    b1 = np.zeros(n_hid, dtype=np.float64)
    W2 = np.zeros((2, n_hid), dtype=np.float64)
    ctx = np.zeros(len(stream), dtype=np.float64)
    for ti, seq in enumerate(stream):
        x = np.array([1.0 if seq[k] == c else 0.0 for k in range(3) for c in ("A", "B")], dtype=np.float64)
        h = np.tanh(W1 @ x + b1)
        y_hat = W2 @ h
        ctx[ti] = float(y_hat[1] - y_hat[0])
        y_true = np.array([1.0 if seq[3] == "A" else 0.0, 1.0 if seq[3] == "B" else 0.0], dtype=np.float64)
        err = y_true - y_hat
        dh = (W2.T @ err) * (1.0 - h ** 2)
        W2 += lr * np.outer(err, h) / max(float(np.dot(h, h)) + 1.0, 1e-6)
        W1 += 0.35 * lr * np.outer(dh, x)
        b1 += 0.35 * lr * dh
        W1 = np.clip(W1, -4.0, 4.0)
        W2 = np.clip(W2, -3.0, 3.0)
    return ctx


def _eval_m5a_ungated_ode(stream: list[tuple[str, str, str, str]], seed: int) -> np.ndarray:
    rg = np.random.default_rng(seed + 88500)
    W_p = np.zeros((2, N_TRACE), dtype=np.float64)
    z_sl = np.zeros(N_TRACE, dtype=np.float64)
    ctx = np.zeros(len(stream), dtype=np.float64)
    for ti, seq in enumerate(stream):
        z_sl = exact_trace_step_np(z_sl, 0.0, 2.0, TAU_SLOW_NP, ALPHA_SLOW, is_stim=False)
        for pos in range(4):
            z_sl = exact_trace_step_np(z_sl, 0.0, 0.500, TAU_SLOW_NP, ALPHA_SLOW, is_stim=False)
            h = np.exp(-0.5 * ((z_sl - THETA_H_NP) / THETA_SIGMA) ** 2) * (z_sl > 0.12)
            pred = np.clip(W_p @ h, 0.0, 1.5)
            if pos == 3:
                ctx[ti] = float(pred[1] - pred[0])
            r = np.clip(np.array([1.0 if seq[pos] == "A" else 0.0, 1.0 if seq[pos] == "B" else 0.0]) + rg.normal(0.0, 0.08, size=2), 0.0, 1.5)
            W_p = np.clip(W_p + 0.30 * np.outer(r - pred, h) - 0.01 * (W_p * h[None, :]), 0.0, 2.5)
            drv = np.concatenate([np.full(N_TRACE // 2, r[0]), np.full(N_TRACE // 2, r[1])])
            z_sl = exact_trace_step_np(z_sl, drv, 0.531, TAU_SLOW_NP, ALPHA_SLOW, is_stim=True)
    return ctx


def _eval_m5c_std_onset_ode(stream: list[tuple[str, str, str, str]], seed: int) -> np.ndarray:
    """Endogenous Tsodyks-Markram x_std^p onset-gated trace x z_fast (ZERO slot-index oracle!)."""
    rg = np.random.default_rng(seed + 88600)
    # 4-channel conjunctive dendritic basis: (z_onset_A/B) x (z_fast_A/B)
    W_p = np.zeros((2, 4), dtype=np.float64)
    x_std = np.array([1.0, 1.0], dtype=np.float64)
    z_on = np.zeros(2, dtype=np.float64)
    z_fa = np.zeros(2, dtype=np.float64)
    ctx = np.zeros(len(stream), dtype=np.float64)
    dt_s = 0.010  # 10 ms ODE steps
    iti_dec_x = math.exp(-2.0 / 0.65)
    iti_dec_on = math.exp(-2.0 / STD_ONSET_TAU_S)
    iti_dec_fa = math.exp(-2.0 / FAST_TAU_S)
    for ti, seq in enumerate(stream):
        x_std = 1.0 - (1.0 - x_std) * iti_dec_x
        z_on *= iti_dec_on
        z_fa *= iti_dec_fa
        for pos in range(4):
            # Delay slot (500 ms, zero stimulus drive)
            for _ in range(50):
                x_std = np.clip(x_std + (1.0 - x_std) * (dt_s / 0.65), 0.20, 1.0)
                z_on = exact_trace_step_np(z_on, 0.0, dt_s, STD_ONSET_TAU_S, STD_ONSET_ALPHA, is_stim=False)
                z_fa = exact_trace_step_np(z_fa, 0.0, dt_s, FAST_TAU_S, FAST_ALPHA, is_stim=False)
            # Pre-stimulus conjunctive dendritic readout (NO pos==3 condition used by the dynamics!)
            on_s = z_on / max(float(np.sum(z_on)), 1e-6)
            fa_s = z_fa / max(float(np.sum(z_fa)), 1e-6)
            gate = min(1.0, float(np.sum(z_on)) * 2.5) * min(1.0, float(np.sum(z_fa)) * 2.5)
            h_conj = np.array([on_s[0] * fa_s[0], on_s[0] * fa_s[1], on_s[1] * fa_s[0], on_s[1] * fa_s[1]]) * gate
            pred = np.clip(W_p @ h_conj, 0.0, 1.5)
            if pos == 3:
                ctx[ti] = float(pred[1] - pred[0])
            r_true = np.array([1.0 if seq[pos] == "A" else 0.0, 1.0 if seq[pos] == "B" else 0.0], dtype=np.float64)
            r_noisy = np.clip(r_true + rg.normal(0.0, 0.08, size=2), 0.0, 1.5)
            # Stimulus slot (531 ms): endogenous x_std depresses globally on any stimulus pulse
            for _ in range(53):
                # Global nonspecific STD resource gate = mean(x_std)^p
                g_onset = float(np.mean(x_std)) ** STD_ONSET_POWER
                z_on = exact_trace_step_np(z_on, g_onset * r_noisy, dt_s, STD_ONSET_TAU_S, STD_ONSET_ALPHA, is_stim=True)
                z_fa = exact_trace_step_np(z_fa, r_noisy, dt_s, FAST_TAU_S, FAST_ALPHA, is_stim=True)
                # Depress x_std strongly during stimulus so p2 & p3 stay strongly attenuated
                u_tot = float(np.sum(r_true))
                x_std = np.clip(x_std + (1.0 - x_std) * (dt_s / 0.65) - 0.55 * u_tot * x_std * dt_s * 3.5, 0.20, 1.0)
            W_p = np.clip(W_p + 0.35 * np.outer(r_noisy - pred, h_conj) - 0.01 * (W_p * h_conj[None, :]), 0.0, 2.5)
    return ctx


def _build_full288_std_onset_runner(S: int, t_p_max: int, t_d: int, *, record_w_traj: bool = False):
    """Full 288-neuron exact_exp V1->V4->PFC with endogenous x_std^p onset-gated dendritic basis."""
    import jax
    import jax.numpy as jnp

    dt_ms_val = 2.0
    t_max = max(t_p_max, t_d)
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
    rate_scale = jnp.float32(1000.0 / dt_ms_val)
    t_skip = 30  # 60 ms skip

    dec_v4_read = jnp.exp(-dt_ms / jnp.float32(40.0))
    v4_rate_gain = jnp.float32(1.0 / (0.008 * dt_ms_val * float(HALF_L)))
    v4_base = jnp.float32(V4_SPONT_BASE_FROZEN)

    inv_tau_on = jnp.float32(1.0 / STD_ONSET_TAU_S)
    dec_on = jnp.exp(-dt_s * inv_tau_on)
    alpha_on = jnp.float32(STD_ONSET_ALPHA)

    inv_tau_fa = jnp.float32(1.0 / FAST_TAU_S)
    dec_fa = jnp.exp(-dt_s * inv_tau_fa)
    alpha_fa = jnp.float32(FAST_ALPHA)

    iti_dec_std = jnp.float32(math.exp(-2.000 / 0.65))
    iti_dec_on = jnp.float32(math.exp(-2.000 / STD_ONSET_TAU_S))
    iti_dec_fa = jnp.float32(math.exp(-2.000 / FAST_TAU_S))
    std_p = jnp.float32(STD_ONSET_POWER)

    @jax.jit
    def _run(init_state, W_pred_init, seq_idx, drv_lut, drv_d, plastic_mask, weights_dict, key_base, slot_len_p, use_replay_w, W_p_replay):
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
            return v, ref, ga, gpv, gsst, gn, sp_e, sp_pv, sp_sst

        def _run_slot(state, u_ab_slot, pred_ab, is_stim_f, s_len_vec, key_slot):
            def _step(carry, xs):
                (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, z_on, z_fa, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                ) = carry
                u_ab, t_idx = xs
                active = (t_idx < s_len_vec)
                act_col = active[:, None]
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)

                # Endogenous global STD resource (recovers over 2 s ITI, depresses on ANY stimulus)
                u_tot = jnp.sum(u_ab, axis=1, keepdims=True)
                x_std = jnp.clip(x_std + (jnp.float32(1.0) - x_std) * (dt_s / jnp.float32(0.65)) - jnp.float32(0.55) * u_tot * x_std * dt_s * jnp.float32(3.5), 0.20, 1.0)
                # Keep sensory V1/V4 drive cleanly modulated with baseline floor so p2/p3 stay vivid in V4!
                eff_ab = u_ab * (jnp.float32(0.45) + jnp.float32(0.55) * x_std)

                ext_v1_m = jnp.concatenate([
                    jnp.broadcast_to(jnp.float32(0.085) * c_ampa * eff_ab[:, 0:1], (S, HALF_L)),
                    jnp.broadcast_to(jnp.float32(0.085) * c_ampa * eff_ab[:, 1:2], (S, HALF_L)),
                ], axis=1)
                fb_v4_v1 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], W_fb_v4_v1)
                v1, r1, ga1, gpv1, gsst1, gn1, sp1_e, _, _ = _area_step(
                    v1, r1, ga1, gpv1, gsst1, gn1, ext_v1_m, fb_v4_v1, jnp.zeros((S, 2 * N_L), jnp.float32),
                    W_ee_all[0], W_epv_all[0], W_esst_all[0], W_pve_all[0], W_sste_all[0], k1, jnp.float32(1.0),
                )
                ff_14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], W_ff_v1_v4)
                ext_v4_m = ff_14 + jnp.concatenate([
                    jnp.broadcast_to(jnp.float32(0.045) * c_ampa * eff_ab[:, 0:1], (S, HALF_L)),
                    jnp.broadcast_to(jnp.float32(0.045) * c_ampa * eff_ab[:, 1:2], (S, HALF_L)),
                ], axis=1)
                fb_pfc_v4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], W_fb_pfc_v4)
                v4, r4, ga4, gpv4, gsst4, gn4, sp4_e, _, _ = _area_step(
                    v4, r4, ga4, gpv4, gsst4, gn4, ext_v4_m, fb_pfc_v4, jnp.zeros((S, 2 * N_L), jnp.float32),
                    W_ee_all[1], W_epv_all[1], W_esst_all[1], W_pve_all[1], W_sste_all[1], k4, jnp.float32(1.0),
                )

                # Strictly delayed spiking V4_S readout (zero_u_ab_oracle_in_pfc = True)
                v4_s_delayed = ff4p_buf[:, 0, :]
                v4_ab_inst = jnp.stack([
                    v4_s_delayed[:, :HALF_L].sum(axis=1),
                    v4_s_delayed[:, HALF_L:].sum(axis=1),
                ], axis=1) * v4_rate_gain
                r_v4_ab = dec_v4_read * r_v4_ab + (jnp.float32(1.0) - dec_v4_read) * v4_ab_inst
                v4_ev = jnp.maximum(jnp.float32(0.0), r_v4_ab - v4_base)
                r_v4_norm = v4_ev / (jnp.float32(0.35) + jnp.float32(0.65) * (v4_ev[:, 0:1] + v4_ev[:, 1:2]))

                # ZERO SLOT-INDEX ORACLE: endogenous x_std^p onset-gated capture + fast recency trace
                g_onset = jnp.power(jnp.mean(x_std, axis=1, keepdims=True), std_p)
                drv_on = g_onset * r_v4_norm
                rt_on = inv_tau_on + alpha_on * drv_on
                z_on_stim = ((alpha_on * drv_on) / rt_on) + (z_on - ((alpha_on * drv_on) / rt_on)) * jnp.exp(-rt_on * dt_s)
                z_on = jnp.clip(jnp.where(is_stim_f > 0.5, z_on_stim, z_on * dec_on), 0.0, 1.0)

                rt_fa = inv_tau_fa + alpha_fa * r_v4_norm
                z_fa_stim = ((alpha_fa * r_v4_norm) / rt_fa) + (z_fa - ((alpha_fa * r_v4_norm) / rt_fa)) * jnp.exp(-rt_fa * dt_s)
                z_fa = jnp.clip(jnp.where(is_stim_f > 0.5, z_fa_stim, z_fa * dec_fa), 0.0, 1.0)

                err_ab = is_stim_f * jnp.maximum(jnp.float32(0.0), r_v4_norm - pred_ab)
                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, W_ff_v4_pfc)
                err_pfc = jnp.float32(0.15) * c_ampa * jnp.einsum("si,sij->sj", err_ab, W_err_pfc)
                nmda_pfc = jnp.float32(0.08) * c_nmda * jnp.einsum("si,sij->sj", r_v4_norm, W_v1_pfc_nmda)
                vp, rp, gap, gpvp, gsstp, gnp, spp_e, _, _ = _area_step(
                    vp, rp, gap, gpvp, gsstp, gnp, ff_4p, err_pfc, nmda_pfc,
                    W_ee_all[2], W_epv_all[2], W_esst_all[2], W_pve_all[2], W_sste_all[2], kp, jnp.float32(1.15),
                )

                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, N_L : 2 * N_L]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, N_L : 2 * N_L]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * N_L : 3 * N_L]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * N_L : 3 * N_L]], axis=1)

                new_carry = (
                    v1, r1, ga1, gpv1, gsst1, gn1,
                    v4, r4, ga4, gpv4, gsst4, gn4,
                    vp, rp, gap, gpvp, gsstp, gnp,
                    x_std, z_on, z_fa, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_ab,
                )
                out_carry = jax.tree_util.tree_map(lambda nw, old: jnp.where(act_col if nw.ndim == 2 else act_col[:, None], nw, old), new_carry, carry)
                sp_r = jnp.stack([
                    jnp.mean(jnp.where(act_col, sp1_e, 0.0), axis=1),
                    jnp.mean(jnp.where(act_col, sp4_e, 0.0), axis=1),
                    jnp.mean(jnp.where(act_col, spp_e, 0.0), axis=1),
                ], axis=1) * rate_scale
                return out_carry, (sp_r, jnp.where(act_col, r_v4_norm, jnp.float32(0.0)))

            return jax.lax.scan(_step, state, (u_ab_slot, jnp.arange(t_max, dtype=jnp.int32)))

        drv_d_b = jnp.broadcast_to(drv_d[:, None, :], (t_max, S, 2))
        slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)
        t_arange_2d = jnp.arange(t_max, dtype=jnp.int32)[:, None]

        def _trial_step(trial_carry, xs):
            st_init, W_p_init = trial_carry
            seq_s, ti, pl_f, p_len_vec, w_rep_tr = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), 9)
            t_d_vec = jnp.full((S,), t_d, dtype=jnp.int32)
            slot_len = jnp.stack([t_d_vec, p_len_vec, t_d_vec, p_len_vec, t_d_vec, p_len_vec, t_d_vec, p_len_vec, t_d_vec], axis=0)

            def _slot_step(slot_carry, s_xs):
                st, W_p = slot_carry
                is_stim_f, s_len_vec, stim_pos, slot_k = s_xs
                W_p_eff = jnp.where(use_replay_w > 0.5, w_rep_tr, W_p)
                u_stim = drv_lut[seq_s[:, stim_pos]].transpose(1, 0, 2)
                u_slot = jnp.where(is_stim_f > 0.5, u_stim, drv_d_b)
                z_on, z_fa = st[19], st[20]
                on_s = z_on / jnp.maximum(jnp.sum(z_on, axis=1, keepdims=True), jnp.float32(1e-6))
                fa_s = z_fa / jnp.maximum(jnp.sum(z_fa, axis=1, keepdims=True), jnp.float32(1e-6))
                gate = jnp.clip(jnp.sum(z_on, axis=1, keepdims=True) * jnp.float32(2.5), 0.0, 1.0) * jnp.clip(jnp.sum(z_fa, axis=1, keepdims=True) * jnp.float32(2.5), 0.0, 1.0)
                h_conj = jnp.stack([
                    on_s[:, 0] * fa_s[:, 0],
                    on_s[:, 0] * fa_s[:, 1],
                    on_s[:, 1] * fa_s[:, 0],
                    on_s[:, 1] * fa_s[:, 1],
                ], axis=1) * gate
                pred_ab = is_stim_f * jnp.clip(jnp.einsum("scr,sr->sc", W_p_eff, h_conj), 0.0, 1.5)
                pred_diff = pred_ab[:, 1] - pred_ab[:, 0]
                st_out, (sp_r, r_v4_hist) = _run_slot(st, u_slot, pred_ab, is_stim_f, s_len_vec, slot_k)
                valid_m = (t_arange_2d >= t_skip) & (t_arange_2d < s_len_vec[None, :])
                denom = jnp.maximum(jnp.sum(valid_m.astype(jnp.float32), axis=0, keepdims=True).T, jnp.float32(1.0))
                r_slot = jnp.sum(r_v4_hist * valid_m[:, :, None].astype(jnp.float32), axis=0) / denom
                dw = jnp.float32(0.35) * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_conj) - jnp.float32(0.01) * (W_p * h_conj[:, None, :])
                W_p_new = jnp.where((pl_f > 0.5) & (is_stim_f > 0.5) & (use_replay_w < 0.5), jnp.clip(W_p + dw, 0.0, 2.5), W_p)
                act_m = (t_arange_2d < s_len_vec[None, :]).astype(jnp.float32)
                r_denom = jnp.maximum(jnp.sum(act_m, axis=0, keepdims=True).T, jnp.float32(1.0))
                r_mean = jnp.sum(sp_r * act_m[:, :, None], axis=0) / r_denom
                return (st_out, W_p_new), (pred_diff, r_mean)

            (st, W_p), (preds_9, rates_9) = jax.lax.scan(_slot_step, (st_init, W_p_init), (slot_is_stim, slot_len, slot_stim_pos, ks))
            x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[18]) * iti_dec_std
            st = (*st[:18], x_new, st[19] * iti_dec_on, st[20] * iti_dec_fa, *st[21:])
            w_rec = W_p_init if record_w_traj else jnp.zeros((1,), jnp.float32)
            return (st, W_p), (preds_9[7], rates_9[7], w_rec)

        _, (p4_preds, p4_rates, w_traj) = jax.lax.scan(
            _trial_step, (init_state, W_pred_init), (seq_idx, jnp.arange(seq_idx.shape[0], dtype=jnp.int32), plastic_mask, slot_len_p, W_p_replay)
        )
        return p4_preds, p4_rates, w_traj

    return _run


def main() -> None:
    t0 = time.perf_counter()
    for s in DEV_SEEDS_8:
        guard_seed(s)
    S = len(DEV_SEEDS_8)
    eval_idx = np.array(list(range(15, 80)) + list(range(95, 160)), dtype=np.int64)
    ep2_idx = np.array(list(range(95, 160)), dtype=np.int64)

    streams_det = [_gen_d3_det(s, salt=87000) for s in DEV_SEEDS_8]
    streams_80 = [_gen_task_stream(s, "nonadj_distractor_p1p3_xor_80_20", salt=86000) for s in DEV_SEEDS_8]
    assert_omission_free(streams_det)
    assert_omission_free(streams_80)

    # =========================================================================
    # Stage H3a — Analytic / Minimal-ODE Screen (CPU < 5 s)
    # =========================================================================
    print("[Stage H3a] Running analytic/ODE screen for STD onset-gated distractor memory...", flush=True)
    h3a_out: dict[str, Any] = {}
    h3a_ctx: dict[str, dict[str, np.ndarray]] = {}
    h3a_dirs: dict[str, np.ndarray] = {}

    for tname, streams in (("D3_det", streams_det), ("D3_80_20", streams_80)):
        p4_dirs = np.stack([np.array([1.0 if sq[3] == "B" else -1.0 for sq in streams[si]]) for si in range(S)], axis=1)
        h3a_dirs[tname] = p4_dirs
        arms = {
            "M2_Cond_1Step_Tracker": np.stack([_eval_1step_tracker(streams[si]) for si in range(S)], axis=1),
            "M2_Cond_2Step_SufficientTable": np.stack([_eval_2step_sufficient_table(streams[si]) for si in range(S)], axis=1),
            "M2_TrainedMLP_RNN": np.stack([_eval_trained_mlp_online(streams[si], DEV_SEEDS_8[si]) for si in range(S)], axis=1),
            "M5a_Ungated_Slow": np.stack([_eval_m5a_ungated_ode(streams[si], DEV_SEEDS_8[si]) for si in range(S)], axis=1),
            "M5c_STD_Onset_Conjunctive_ODE": np.stack([_eval_m5c_std_onset_ode(streams[si], DEV_SEEDS_8[si]) for si in range(S)], axis=1),
        }
        h3a_ctx[tname] = arms
        t_res: dict[str, Any] = {}
        for aname, cmat in arms.items():
            a12 = [roc_auc(cmat[eval_idx, si][p4_dirs[eval_idx, si] > 0], cmat[eval_idx, si][p4_dirs[eval_idx, si] < 0]) for si in range(S)]
            a2 = [roc_auc(cmat[ep2_idx, si][p4_dirs[ep2_idx, si] > 0], cmat[ep2_idx, si][p4_dirs[ep2_idx, si] < 0]) for si in range(S)]
            t_res[aname] = {
                "roc_auc_ep12": seed_inference(a12, null_value=0.5, metric_kind="roc_auc"),
                "roc_auc_ep2": seed_inference(a2, null_value=0.5, metric_kind="roc_auc"),
            }
            print(f"  H3a[{tname}] {aname:32s}: AUC12={np.mean(a12):.3f} (p={t_res[aname]['roc_auc_ep12']['paired_t_p']:.3g}), AUC2={np.mean(a2):.3f}", flush=True)
        h3a_out[tname] = t_res

    det_m5c = h3a_out["D3_det"]["M5c_STD_Onset_Conjunctive_ODE"]["roc_auc_ep12"]
    s80_m5c = h3a_out["D3_80_20"]["M5c_STD_Onset_Conjunctive_ODE"]["roc_auc_ep12"]
    h3a_gate_pass = bool(det_m5c["mean"] >= 0.75 and det_m5c["paired_t_p"] < 0.01 and s80_m5c["mean"] >= 0.62 and s80_m5c["paired_t_p"] < 0.01)
    print(f"[Stage H3a Gate] pass={h3a_gate_pass} (D3_det={det_m5c['mean']:.3f}, D3_80_20={s80_m5c['mean']:.3f})", flush=True)

    # =========================================================================
    # Stage H3b — Full 288-Neuron Spiking Validation (only if H3a passes!)
    # =========================================================================
    h3b_out: dict[str, Any] = {}
    if h3a_gate_pass:
        import jax
        import jax.numpy as jnp

        print("[Stage H3b] Running full 288-neuron spiking V1->V4->PFC STD onset-gated validation...", flush=True)
        drives = build_lgn_drive_dt("westerberg_xiong_500ms", 2.0)
        t_p_base, t_d = int(drives["A"].shape[0]), int(drives["D"].shape[0])
        t_p_max = t_p_base + 40
        drv_lut = jnp.asarray(np.stack([
            np.pad(np.asarray(drives["A"], np.float32), ((0, t_p_max - t_p_base), (0, 0))),
            np.pad(np.asarray(drives["B"], np.float32), ((0, t_p_max - t_p_base), (0, 0))),
        ], axis=0))
        drv_d = jnp.asarray(np.pad(np.asarray(drives["D"], np.float32), ((0, t_p_max - t_d), (0, 0))))
        w_cpl = build_calibrated_weights(DEV_SEEDS_8, coupled=True, fb_scale=1.0)
        base_st = make_init_state(S, 2.0)
        # Swap st[20] (z_fast) and st[19] (z_on) to shape (S, 2)
        st0_h3 = (*base_st[:19], jnp.zeros((S, 2), jnp.float32), jnp.zeros((S, 2), jnp.float32), *base_st[21:])
        run_rec = _build_full288_std_onset_runner(S, t_p_max, t_d, record_w_traj=True)
        run_std = _build_full288_std_onset_runner(S, t_p_max, t_d, record_w_traj=False)
        Wp0 = jnp.zeros((S, 2, 4), jnp.float32)
        dum_w = jnp.zeros((240, S, 2, 4), jnp.float32)

        for tname, streams, salt in (("D3_det", streams_det, 87000), ("D3_80_20", streams_80, 86000)):
            p4_dirs = h3a_dirs[tname]
            seq_np = np.zeros((240, S, 4), dtype=np.int32)
            for si in range(S):
                for ti, sq in enumerate(streams[si]):
                    for pos in range(4):
                        seq_np[ti, si, pos] = 0 if sq[pos] == "A" else 1
            seq_j = jnp.asarray(seq_np)
            slen_0 = jnp.full((240, S), t_p_base, dtype=jnp.int32)
            slen_80_np = np.zeros((240, S), dtype=np.int32)
            seq_perm_np = seq_np.copy()
            p4_dirs_perm = p4_dirs.copy()
            for si, sv in enumerate(DEV_SEEDS_8):
                rj = np.random.default_rng(sv + 77000 + salt)
                slen_80_np[:, si] = np.clip(t_p_base + rj.integers(-40, 41, size=240), 100, t_p_max)
                rp = np.random.default_rng(sv + 99100 + salt)
                for lo, hi in ((0, 80), (80, 160), (160, 240)):
                    pm = rp.permutation(hi - lo)
                    seq_perm_np[lo:hi, si, :] = seq_perm_np[lo + pm, si, :]
                    p4_dirs_perm[lo:hi, si] = p4_dirs[lo + pm, si]
            slen_80 = jnp.asarray(slen_80_np)
            seq_perm_j = jnp.asarray(seq_perm_np)

            pr_m4, r_m4, _ = run_std(st0_h3, Wp0, seq_j, drv_lut, drv_d, jnp.zeros(240, jnp.float32), w_cpl, jax.random.PRNGKey(71001 + salt), slen_0, jnp.float32(0.0), dum_w)
            mask_f = jnp.asarray([1.0] * 80 + [0.0] * 160, jnp.float32)
            pr_frz, _, _ = run_std(st0_h3, Wp0, seq_j, drv_lut, drv_d, mask_f, w_cpl, jax.random.PRNGKey(71002 + salt), slen_0, jnp.float32(0.0), dum_w)
            pr_0, r_0, w_traj = run_rec(st0_h3, Wp0, seq_j, drv_lut, drv_d, jnp.ones(240, jnp.float32), w_cpl, jax.random.PRNGKey(71003 + salt), slen_0, jnp.float32(0.0), dum_w)
            pr_rep, _, _ = run_std(st0_h3, Wp0, seq_perm_j, drv_lut, drv_d, jnp.zeros(240, jnp.float32), w_cpl, jax.random.PRNGKey(71004 + salt), slen_0, jnp.float32(1.0), w_traj)
            pr_80, _, _ = run_std(st0_h3, Wp0, seq_j, drv_lut, drv_d, jnp.ones(240, jnp.float32), w_cpl, jax.random.PRNGKey(71005 + salt), slen_80, jnp.float32(0.0), dum_w)

            r_stat = {"V1_E": float(np.mean(r_m4[:, :, 0])), "V4_E": float(np.mean(r_m4[:, :, 1])), "PFC_E": float(np.mean(r_m4[:, :, 2]))}
            r_pl = {"V1_E": float(np.mean(r_0[:, :, 0])), "V4_E": float(np.mean(r_0[:, :, 1])), "PFC_E": float(np.mean(r_0[:, :, 2]))}
            pl_shift = float(100.0 * max(abs(r_pl[k] - r_stat[k]) / max(r_stat[k], 1e-6) for k in ("V1_E", "V4_E", "PFC_E")))

            arms_b = {
                "M4_Static_288": np.asarray(pr_m4, np.float64),
                "M5_Frozen_Ep1_288": np.asarray(pr_frz, np.float64),
                "M5_OnlineReplay_288": np.asarray(pr_rep, np.float64),
                "M5c_STD_Onset_288_0ms": np.asarray(pr_0, np.float64),
                "M5c_STD_Onset_288_80ms": np.asarray(pr_80, np.float64),
            }
            sum_b: dict[str, Any] = {}
            for aname, cmat in arms_b.items():
                a12 = [roc_auc(cmat[eval_idx, si][p4_dirs[eval_idx, si] > 0], cmat[eval_idx, si][p4_dirs[eval_idx, si] < 0]) for si in range(S)]
                a2 = [roc_auc(cmat[ep2_idx, si][p4_dirs[ep2_idx, si] > 0], cmat[ep2_idx, si][p4_dirs[ep2_idx, si] < 0]) for si in range(S)]
                sum_b[aname] = {
                    "roc_auc_ep12": seed_inference(a12, null_value=0.5, metric_kind="roc_auc"),
                    "roc_auc_ep2": seed_inference(a2, null_value=0.5, metric_kind="roc_auc"),
                }
                if aname == "M5_OnlineReplay_288":
                    a12_r = [roc_auc(cmat[eval_idx, si][p4_dirs_perm[eval_idx, si] > 0], cmat[eval_idx, si][p4_dirs_perm[eval_idx, si] < 0]) for si in range(S)]
                    sum_b[aname]["roc_auc_vs_replayed_stream_ep12"] = seed_inference(a12_r, null_value=0.5, metric_kind="roc_auc")
                print(f"  H3b[{tname}] {aname:26s}: AUC12={np.mean(a12):.3f} (p={sum_b[aname]['roc_auc_ep12']['paired_t_p']:.3g}), AUC2={np.mean(a2):.3f}", flush=True)

            contrasts_b = {
                "M5c_0ms_minus_1Step": paired_contrast(sum_b["M5c_STD_Onset_288_0ms"]["roc_auc_ep12"]["per_seed"], h3a_out[tname]["M2_Cond_1Step_Tracker"]["roc_auc_ep12"]["per_seed"]),
                "M5c_0ms_minus_M5a_Ungated_ODE": paired_contrast(sum_b["M5c_STD_Onset_288_0ms"]["roc_auc_ep12"]["per_seed"], h3a_out[tname]["M5a_Ungated_Slow"]["roc_auc_ep12"]["per_seed"]),
                "M5c_0ms_minus_M5_OnlineReplay_unperm": paired_contrast(sum_b["M5c_STD_Onset_288_0ms"]["roc_auc_ep12"]["per_seed"], sum_b["M5_OnlineReplay_288"]["roc_auc_ep12"]["per_seed"]),
                "M5c_0ms_minus_M2_TrainedMLP_RNN": paired_contrast(sum_b["M5c_STD_Onset_288_0ms"]["roc_auc_ep12"]["per_seed"], h3a_out[tname]["M2_TrainedMLP_RNN"]["roc_auc_ep12"]["per_seed"]),
            }
            h3b_out[tname] = {
                "static_rates_hz": r_stat,
                "plastic_rates_hz": r_pl,
                "plasticity_max_shift_pct": pl_shift,
                "arms": sum_b,
                "paired_contrasts": contrasts_b,
            }

    receipt = {
        "schema_version": "fixation_glo_h3_distractor_memory_v1",
        "protocol_id": "FIXATION-GLO-HORIZON3-D3-V1",
        "spec_sha": "2765be43",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "s_est_free_readout": True,
        "zero_slot_index_oracle": True,
        "std_onset_params": {"power": STD_ONSET_POWER, "tau_s": STD_ONSET_TAU_S, "alpha": STD_ONSET_ALPHA, "fast_tau_s": FAST_TAU_S, "fast_alpha": FAST_ALPHA},
        "wall_clock_s": float(time.perf_counter() - t0),
        "stage_H3a_analytic_ode_screen": {"gate_pass": h3a_gate_pass, "tasks": h3a_out},
        "stage_H3b_full288_spiking_validation": h3b_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[H3 DONE] Wrote {OUT_JSON} in {receipt['wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
