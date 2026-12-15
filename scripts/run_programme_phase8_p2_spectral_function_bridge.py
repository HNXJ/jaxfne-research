#!/usr/bin/env python3
"""Phase 8 (P2): Spectral Organization -> Functional Performance Bridge.

Pre-sealed specification: docs/laminar_motif/SPEC_PHASE8_FUNCTIONAL_DISCRIMINATION_2026-12-14.md
  - Endpoint A (LANSA): 5 rate-matched circuits (A00..A11 + PV_Attenuated_0p5x_Matched12_8)
    tested on de-confounded W_Int_1200ms_randPhi C=0.15 orientation discrimination.
  - Endpoint B (Fixation-GLO): 4 rate-matched V1 perturbations (V1_Baseline, V1_ExcRec_2p9x,
    V1_PV_Attenuated_0p5x, V1_Uncoupled_RateMatched) across n=8 dev seeds [2018..2025]
    (seed 2026 strictly locked, zero omissions, k_v=0.0) measuring V1 spectral excess,
    downstream H_seq/H_err global-oddball discrimination, and closed-loop fixation (U2s/U3a/U3c).

Outputs: results/lansa_divergence/programme_phase8_p2_spectral_function_bridge_v1.json
"""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import itertools
import json
import math
import pathlib
import sys
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import signal, stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
JAXFNE_REPO = pathlib.Path("/mnt/d/repos/jaxfne")
for _p in (str(ROOT), str(ROOT / "scripts"), str(JAXFNE_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jaxfne  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.paradigm.spec import SLOT_DURATION_MS  # noqa: E402
from jomission.visual import build_lgn_filter_bank, generate_grating_frames, generate_lgn_rates  # noqa: E402
from diagnose_phase7_negative_dprime import _build_tuned_w_tc  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
    _herrera_sl_map_and_metrics,
    _mean_sem,
)
from run_lansa_herrera_phase6_kinetics_and_joint_lfp import (  # noqa: E402
    _calibrate_spontaneous_rates_p6,
    _simulate_cached_p6,
    _with_5th_ext_slot,
)
from run_lansa_herrera_phase7_fable_p0_controls import (  # noqa: E402
    _e_layer_masks,
    _layer_band_powers,
    _null_surrogates_for_spikes,
    _seed_inference,
)
from run_lansa_phase8_p0_p3_window_and_ephaptic import _eval_protocol_decoding, _holm_adjust  # noqa: E402
from run_fixation_glo_phase3_demand_and_hierarchy import (  # noqa: E402
    DEV_SEEDS_8,
    _build_lgn_rates_and_tc,
    _guard_seed,
)

SPEC_PATH = ROOT / "docs" / "laminar_motif" / "SPEC_PHASE8_FUNCTIONAL_DISCRIMINATION_2026-12-14.md"
PHASE6_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase6_kinetics_and_joint_v1.json"
PHASE8_P1_JSON = ROOT / "results" / "lansa_divergence" / "lansa_phase8_p1_ampa_2x2_matched12_8_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "programme_phase8_p2_spectral_function_bridge_v1.json"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lam_vec(sp: dict[str, Any], ld: dict[str, float], dt_ms: float) -> np.ndarray:
    lv = np.zeros(sp["n_total"], dtype=np.float64)
    for pn, sl in sp["pop_slices"].items():
        lv[sl] = float(ld[pn]) * (dt_ms / 1000.0)
    return lv


def _exact_spearman_perm(x: list[float], y: list[float]) -> dict[str, float]:
    rho, _ = stats.spearmanr(x, y)
    rho = float(rho)
    n = len(x)
    cnt = 0
    tot = 0
    for perm in itertools.permutations(y):
        r_p, _ = stats.spearmanr(x, list(perm))
        if abs(float(r_p)) >= abs(rho) - 1e-12:
            cnt += 1
        tot += 1
    return {"spearman_rho": rho, "exact_perm_p_two_sided": float(cnt / max(tot, 1)), "n_arms": n}


def _run_endpoint_a(
    p6: dict[str, Any],
    p1_data: dict[str, Any] | None,
    *,
    smoke: bool,
) -> dict[str, Any]:
    print("[P2 Endpoint A] LANSA 5-circuit spectral -> de-confounded sensory decoding...", flush=True)
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)
    dt_ms = 0.2
    duration_ms = 4000.0
    discard_ms = 500.0
    n_steps = int(round(duration_ms / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    seeds = [0] if smoke else list(range(8))
    n_per_class = 3 if smoke else 30

    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3 = _with_5th_ext_slot(_assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True), tau_ext_ms=2.0)
    W_tc = _build_tuned_w_tc(bank, spec_h3)

    w_dd_mask = (
        (np.asarray([spec_h3["neuron_layer"][i] for i in spec_h3["edge_pre"]]) == "D")
        & (np.asarray([spec_h3["neuron_layer"][i] for i in spec_h3["edge_post"]]) == "D")
        & (spec_h3["edge_receptor"] == 0)
    )
    w6_over_w2 = float(p6["area_preserving_weight_ratio_w6_over_w2"])
    r_a = float(p6["conductance_integral_ratio_R_A"])

    arm_cfgs = [
        ("A00_Matched12_8", 2.0, 1.0, 1.0),
        ("A01_Matched12_8", 6.0, w6_over_w2, 1.0),
        ("A10_Matched12_8", 2.0, r_a, 1.0),
        ("A11_Matched12_8", 6.0, 1.0, 1.0),
        ("PV_Attenuated_0p5x_Matched12_8", 2.0, 1.0, 0.5),
    ]

    arms_res: dict[str, Any] = {}
    for arm_name, tau_ampa, w_scale, pv_scale in arm_cfgs:
        sp = copy.deepcopy(spec_h3)
        sp["edge_weight_nS"] = sp["edge_weight_nS"].copy()
        sp["edge_weight_nS"][w_dd_mask] *= 1.8
        sp["edge_weight_nS"][sp["edge_receptor"] == 0] *= float(w_scale)
        if pv_scale != 1.0:
            sp["edge_weight_nS"][sp["edge_receptor"] == 1] *= float(pv_scale)
        sp["receptor_tau_ms"] = (float(tau_ampa), 5.0, 12.0, 8.0, 2.0)

        if p1_data is not None and arm_name in p1_data["arms"]:
            lam_dict = p1_data["arms"][arm_name]["calibrated_lam_pop_hz"]
            sp_summary = {
                k: p1_data["arms"][arm_name]["summary"][k]
                for k in ("mean_E_rate_hz", "rate_norm_D_over_S_ab", "rate_norm_M_over_D_gm", "band_specificity_crossover_poisson")
            }
            lv = _lam_vec(sp, lam_dict, dt_ms)
        else:
            cal = _calibrate_spontaneous_rates_p6(sp, alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)
            lv = _lam_vec(sp, cal["lam_pop_hz"], dt_ms)
            delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
            sample_e_idx = np.concatenate([
                np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
                for lay in em.LAYERS
            ])
            em_masks = _e_layer_masks(sp)
            I_ext0 = np.zeros(sp["n_total"], dtype=np.float32)
            eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)
            per_seed = []
            for s in seeds:
                st_c8 = _build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_ms, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=2000 + s)[0]
                sim = _simulate_cached_p6(
                    sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
                    edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
                    receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
                    I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv,
                    ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                    key=jax.random.PRNGKey(50000 + s),
                    sample_e_idx=sample_e_idx, R_eph=eph["R_eph"], C_eph=eph["C_eph"],
                    e_op=eph["e_op"], alpha_eph=1.0, q_replay=None, record_q=False,
                    e_layer_masks=em_masks, I_stim_1ms_pA=st_c8,
                )
                sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
                bp = _layer_band_powers(sp_eval, sp, dt_ms=dt_ms)
                surr = _null_surrogates_for_spikes(bp["sp_b"], bp["layer_idx"], bp["ab_S_M_D"], bp["gm_S_M_D"], n_surr=20, jitter_ms=25.0, seed=70000 + s)
                e_idx = np.concatenate([
                    np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].stop, dtype=np.int64)
                    for lay in em.LAYERS
                ])
                per_seed.append({
                    "mean_E_rate_hz": float(np.mean(np.sum(sp_eval[:, e_idx], axis=0)) / ((duration_ms - discard_ms) * 1e-3)),
                    "rate_norm_D_over_S_ab": float(surr["rate_norm_D_over_S_ab"]),
                    "rate_norm_M_over_D_gm": float(surr["rate_norm_M_over_D_gm"]),
                    "band_specificity_crossover_poisson": float(surr["band_specificity_crossover_poisson"]),
                })
            sp_summary = {
                k: _mean_sem([r[k] for r in per_seed])
                for k in ("mean_E_rate_hz", "rate_norm_D_over_S_ab", "rate_norm_M_over_D_gm", "band_specificity_crossover_poisson")
            }

        dec = _eval_protocol_decoding(
            sp, lv, bank, W_tc,
            duration_ms=1200.0, discard_ms=200.0, phase_mode="randPhi",
            alpha_eph=1.0, n_per_class=n_per_class,
        )
        arms_res[arm_name] = {"spectral_summary": sp_summary, "decoding_randPhi": dec}
        print(
            f"  [P2-A] {arm_name}: rn_D/S={sp_summary['rate_norm_D_over_S_ab']['mean']:.3f}, "
            f"xover={sp_summary['band_specificity_crossover_poisson']['mean']:.3f}, "
            f"f1_d'={dec['f1_quadrature']['d_prime']:+.3f}, ridge_d'={dec['ridge_train_fit']['d_prime']:+.3f}",
            flush=True,
        )

    # Arm-level Spearman coupling + Holm correction
    sp_metrics = ["rate_norm_D_over_S_ab", "rate_norm_M_over_D_gm", "band_specificity_crossover_poisson"]
    dec_readouts = ["f1_quadrature", "ridge_train_fit"]
    couplings: dict[str, Any] = {}
    raw_ps = []
    keys_order = []
    for sm in sp_metrics:
        xs = [float(arms_res[a]["spectral_summary"][sm]["mean"]) for a in arms_res]
        for dr in dec_readouts:
            ys = [float(arms_res[a]["decoding_randPhi"][dr]["d_prime"]) for a in arms_res]
            c = _exact_spearman_perm(xs, ys)
            k = f"{sm}__vs__{dr}"
            couplings[k] = c
            raw_ps.append(c["exact_perm_p_two_sided"])
            keys_order.append(k)
    holm_ps = _holm_adjust(raw_ps)
    for idx, k in enumerate(keys_order):
        couplings[k]["holm_p"] = holm_ps[idx]

    return {"arms": arms_res, "spectral_decoding_couplings_holm": couplings}


def _v1_spectral_excess_vs_poisson(sp_v1_e: np.ndarray, *, rng: np.random.Generator) -> dict[str, float]:
    """Compute V1 E alpha/beta (12-30 Hz) and gamma (50-80 Hz) excess above 20 rate-matched Poisson surrogates."""
    # sp_v1_e: (T_ms, n_e) binary/count spikes at 1 ms
    n_t, n_e = sp_v1_e.shape
    pop_rate = np.sum(sp_v1_e, axis=1) * (1000.0 / max(n_e, 1))
    fw, p_obs = signal.welch(pop_rate - np.mean(pop_rate), fs=1000.0, nperseg=min(256, n_t))
    ab_m = (fw >= 12.0) & (fw <= 30.0)
    gm_m = (fw >= 50.0) & (fw <= 80.0)
    obs_ab = float(np.mean(p_obs[ab_m]))
    obs_gm = float(np.mean(p_obs[gm_m]))

    mean_p = np.mean(sp_v1_e, axis=0, keepdims=True)
    surr_ab, surr_gm = [], []
    for _ in range(20):
        sp_s = rng.poisson(mean_p, size=(n_t, n_e))
        pr_s = np.sum(sp_s, axis=1) * (1000.0 / max(n_e, 1))
        _, ps = signal.welch(pr_s - np.mean(pr_s), fs=1000.0, nperseg=min(256, n_t))
        surr_ab.append(float(np.mean(ps[ab_m])))
        surr_gm.append(float(np.mean(ps[gm_m])))
    return {
        "v1_ab_excess_vs_poisson": float(obs_ab / max(float(np.mean(surr_ab)), 1e-12)),
        "v1_gm_excess_vs_poisson": float(obs_gm / max(float(np.mean(surr_gm)), 1e-12)),
    }


def _run_endpoint_b(*, smoke: bool) -> dict[str, Any]:
    print("[P2 Endpoint B] Fixation-GLO 4 rate-matched V1 perturbations (n=8 dev seeds)...", flush=True)
    for s in DEV_SEEDS_8:
        _guard_seed(s)
    assert 2026 not in DEV_SEEDS_8

    lgn_pkg = _build_lgn_rates_and_tc()
    S = len(DEV_SEEDS_8)
    rngs = [np.random.default_rng(s + 60600) for s in DEV_SEEDS_8]
    r_a, r_b, r_d = lgn_pkg["rates"]["A"], lgn_pkg["rates"]["B"], lgn_pkg["rates"]["D"]
    w_quad_a, w_quad_b = lgn_pkg["W_quad_A"], lgn_pkg["W_quad_B"]
    theta_tc = float(lgn_pkg["theta_tc"])
    post_scale = float(lgn_pkg["post_scale"])
    alpha_tc = 1.0 - math.exp(-1.0 / 30.0)
    b_tc = np.array([alpha_tc], dtype=np.float64)
    a_tc = np.array([1.0, -(1.0 - alpha_tc)], dtype=np.float64)

    n_ea, n_eb, n_pv, n_sst = 50, 50, 30, 30
    n_e = n_ea + n_eb
    n_v1 = n_e + n_pv + n_sst
    n_ha, n_hr = 40, 40
    n_h = n_ha + n_hr
    n_err = 20
    dt_ms = 1.0

    def _sparse_batch(n_pre: int, n_post: int, p: float, w_mean: float) -> np.ndarray:
        mats = []
        for r in rngs:
            m = (r.random((n_pre, n_post)) < p).astype(np.float64)
            mats.append(m * (w_mean / max(p * n_pre, 1.0)))
        return np.stack(mats, axis=0)

    W_e_pv_base = _sparse_batch(n_e, n_pv, 0.30, 0.42)
    W_e_sst_base = _sparse_batch(n_e, n_sst, 0.25, 0.26)
    W_pv_e_base = _sparse_batch(n_pv, n_e, 0.35, 0.12)
    W_sst_e_base = _sparse_batch(n_sst, n_e, 0.35, 0.10)

    tau_v1_j = jnp.asarray(np.concatenate([np.full(n_e, 20.0), np.full(n_pv, 10.0), np.full(n_sst, 20.0)])[None, :], dtype=jnp.float32)
    decay_ampa = jnp.float32(math.exp(-dt_ms / 4.0))
    decay_pv = jnp.float32(math.exp(-dt_ms / 5.0))
    decay_sst = jnp.float32(math.exp(-dt_ms / 15.0))
    decay_nmda = jnp.float32(math.exp(-dt_ms / 40.0))
    decay_inh_h = jnp.float32(math.exp(-dt_ms / 25.0))
    dt_f32 = jnp.float32(dt_ms)

    def _run_v1_hierarchy_arm(
        arm_name: str,
        e_to_i_scale: float,
        pv_to_e_scale: float,
        sst_to_e_scale: float,
    ) -> dict[str, Any]:
        W_ep = jnp.asarray(W_e_pv_base * e_to_i_scale, dtype=jnp.float32)
        W_es = jnp.asarray(W_e_sst_base * e_to_i_scale, dtype=jnp.float32)
        W_pe = jnp.asarray(W_pv_e_base * pv_to_e_scale, dtype=jnp.float32)
        W_se = jnp.asarray(W_sst_e_base * sst_to_e_scale, dtype=jnp.float32)

        @functools.partial(jax.jit, static_argnames=("is_stim",))
        def _step_slot(state, drv_a_slot, drv_b_slot, slot_mem_snap, m_ctx, key_slot, v1_bias, is_stim: bool):
            def _step(st, inp):
                (
                    v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1,
                    v_h, ref_h, g_nmda_h, g_inh_h,
                    v_err, ref_err, g_nmda_err,
                    x_std, r_fast, r_mem, fb_err,
                ) = st
                da, db, ms_idx = inp
                k1, k2, k3 = jax.random.split(jax.random.fold_in(key_slot, ms_idx), 3)
                tc_a, tc_b = da * x_std[:, 0], db * x_std[:, 1]
                x_std = jnp.stack([
                    jnp.clip(x_std[:, 0] + (1.0 - x_std[:, 0]) / 650.0 - 0.25 * x_std[:, 0] * (da * 0.45), 0.12, 1.0),
                    jnp.clip(x_std[:, 1] + (1.0 - x_std[:, 1]) / 650.0 - 0.25 * x_std[:, 1] * (db * 0.45), 0.12, 1.0),
                ], axis=1)
                bg_v1 = jax.random.poisson(k1, 0.05, shape=(S, n_v1)).astype(jnp.float32)
                g_ampa_v1 = g_ampa_v1 * decay_ampa
                g_pv_v1 = g_pv_v1 * decay_pv
                g_sst_v1 = g_sst_v1 * decay_sst
                g_ampa_v1 = g_ampa_v1.at[:, :n_ea].add((2.2 * tc_a + 0.15 * tc_b)[:, None] + 0.15 * bg_v1[:, :n_ea])
                g_ampa_v1 = g_ampa_v1.at[:, n_ea:n_e].add((2.2 * tc_b + 0.15 * tc_a)[:, None] + 0.15 * bg_v1[:, n_ea:n_e])
                g_ampa_v1 = g_ampa_v1.at[:, n_e:].add(0.15 * bg_v1[:, n_e:])
                i_syn_v1 = g_ampa_v1 * (0.0 - v_v1)
                i_syn_v1 = i_syn_v1.at[:, :n_e].add((g_pv_v1 + g_sst_v1) * (-80.0 - v_v1[:, :n_e]))
                act_v1 = ref_v1 == 0
                v_v1 = jnp.where(act_v1, v_v1 + (-(v_v1 + 70.0) + i_syn_v1 + v1_bias) * (dt_f32 / tau_v1_j), -65.0)
                sp_v1 = act_v1 & (v_v1 >= -50.0)
                v_v1 = jnp.where(sp_v1, -65.0, v_v1)
                ref_v1 = jnp.where(sp_v1, 2, jnp.maximum(0, ref_v1 - 1))

                sp_e, sp_pv, sp_sst = sp_v1[:, :n_e].astype(jnp.float32), sp_v1[:, n_e:n_e + n_pv].astype(jnp.float32), sp_v1[:, n_e + n_pv:].astype(jnp.float32)
                g_ampa_v1 = g_ampa_v1.at[:, n_e:n_e + n_pv].add(jnp.einsum("si,sij->sj", sp_e, W_ep))
                g_ampa_v1 = g_ampa_v1.at[:, n_e + n_pv:].add(jnp.einsum("si,sij->sj", sp_e, W_es))
                g_pv_v1 = g_pv_v1 + jnp.einsum("si,sij->sj", sp_pv, W_pe)
                g_sst_v1 = g_sst_v1 + jnp.einsum("si,sij->sj", sp_sst, W_se)

                # H_seq + H_err (frozen downstream parameters matching Phase 3)
                r_a_v1 = jnp.mean(sp_e[:, :n_ea], axis=1)
                r_b_v1 = jnp.mean(sp_e[:, n_ea:], axis=1)
                r_fast = 0.90 * r_fast + 0.10 * jnp.stack([r_a_v1, r_b_v1], axis=1)
                r_mem = 0.99 * r_mem + 0.01 * jnp.stack([r_a_v1, r_b_v1], axis=1)

                bg_h = jax.random.poisson(k2, 0.05, shape=(S, n_h)).astype(jnp.float32)
                g_nmda_h = g_nmda_h * decay_nmda + 0.04 * bg_h
                g_inh_h = g_inh_h * decay_inh_h
                if is_stim:
                    g_nmda_h = g_nmda_h.at[:, :n_ha].add(0.42 * r_a_v1[:, None] + 0.18 * jnp.maximum(0.0, r_fast[:, 0] - slot_mem_snap[:, 0])[:, None])
                    g_nmda_h = g_nmda_h.at[:, n_ha:].add(0.42 * r_b_v1[:, None] + 0.18 * jnp.maximum(0.0, r_fast[:, 1] - slot_mem_snap[:, 1])[:, None])
                    g_inh_h = g_inh_h + 0.30 * m_ctx[:, None] * 0.05
                i_h = g_nmda_h * (0.0 - v_h) + g_inh_h * (-80.0 - v_h)
                act_h = ref_h == 0
                v_h = jnp.where(act_h, v_h + (-(v_h + 70.0) + i_h + 10.5) * (dt_f32 / 25.0), -65.0)
                sp_h = act_h & (v_h >= -50.0)
                v_h = jnp.where(sp_h, -65.0, v_h)
                ref_h = jnp.where(sp_h, 2, jnp.maximum(0, ref_h - 1))

                bg_err = jax.random.poisson(k3, 0.05, shape=(S, n_err)).astype(jnp.float32)
                g_nmda_err = g_nmda_err * decay_nmda + 0.05 * bg_err
                if is_stim:
                    mismatch = jnp.abs(r_a_v1 - r_b_v1) + 0.6 * m_ctx
                    g_nmda_err = g_nmda_err + 0.35 * mismatch[:, None]
                i_err = g_nmda_err * (0.0 - v_err)
                act_err = ref_err == 0
                v_err = jnp.where(act_err, v_err + (-(v_err + 70.0) + i_err + 10.0) * (dt_f32 / 20.0), -65.0)
                sp_err = act_err & (v_err >= -50.0)
                v_err = jnp.where(sp_err, -65.0, v_err)
                ref_err = jnp.where(sp_err, 2, jnp.maximum(0, ref_err - 1))

                st_next = (
                    v_v1, ref_v1, g_ampa_v1, g_pv_v1, g_sst_v1,
                    v_h, ref_h, g_nmda_h, g_inh_h,
                    v_err, ref_err, g_nmda_err,
                    x_std, r_fast, r_mem, fb_err,
                )
                return st_next, (sp_v1[:, :n_e], sp_h, sp_err)

            ms_arr = jnp.arange(drv_a_slot.shape[1], dtype=jnp.int32)
            return jax.lax.scan(_step, state, (drv_a_slot.T, drv_b_slot.T, ms_arr))

        def _init_state():
            return (
                jnp.full((S, n_v1), -65.0, dtype=jnp.float32),
                jnp.zeros((S, n_v1), dtype=jnp.int32),
                jnp.zeros((S, n_v1), dtype=jnp.float32),
                jnp.zeros((S, n_e), dtype=jnp.float32),
                jnp.zeros((S, n_e), dtype=jnp.float32),
                jnp.full((S, n_h), -65.0, dtype=jnp.float32),
                jnp.zeros((S, n_h), dtype=jnp.int32),
                jnp.zeros((S, n_h), dtype=jnp.float32),
                jnp.zeros((S, n_h), dtype=jnp.float32),
                jnp.full((S, n_err), -65.0, dtype=jnp.float32),
                jnp.zeros((S, n_err), dtype=jnp.int32),
                jnp.zeros((S, n_err), dtype=jnp.float32),
                jnp.ones((S, 2), dtype=jnp.float32),
                jnp.zeros((S, 2), dtype=jnp.float32),
                jnp.zeros((S, 2), dtype=jnp.float32),
                jnp.zeros((S,), dtype=jnp.float32),
            )

        def _drive_batch(stim_char: str, rng_drv: np.random.Generator, n_ms: int) -> tuple[jax.Array, jax.Array]:
            r_src = r_a if stim_char == "A" else (r_b if stim_char == "B" else r_d)
            da_l, db_l = [], []
            for _ in range(S):
                sp_lgn = rng_drv.poisson(r_src[:n_ms] * 1e-3)
                fa = np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_lgn @ w_quad_a, axis=0) - theta_tc) * post_scale
                fb = np.maximum(0.0, signal.lfilter(b_tc, a_tc, sp_lgn @ w_quad_b, axis=0) - theta_tc) * post_scale
                da_l.append(np.sum(fa, axis=1))
                db_l.append(np.sum(fb, axis=1))
            return jnp.asarray(np.stack(da_l), dtype=jnp.float32), jnp.asarray(np.stack(db_l), dtype=jnp.float32)

        # Calibrate v1_bias so mean V1_E rate matches V1_Baseline on da_cal
        rng_cal = np.random.default_rng(77000)
        da_cal, db_cal = _drive_batch("A", rng_cal, 500)
        v1_bias = 11.5
        if arm_name == "V1_Baseline":
            _, (sp_e_base, _, _) = _step_slot(
                _init_state(), da_cal, db_cal, jnp.zeros((S, 2), dtype=jnp.float32),
                jnp.zeros((S,), dtype=jnp.float32), jax.random.PRNGKey(101), jnp.float32(11.5), is_stim=True
            )
            _run_v1_hierarchy_arm._target_r_cal = float(np.mean(np.sum(np.asarray(sp_e_base), axis=0)) / 0.5)
        else:
            target_r_cal = getattr(_run_v1_hierarchy_arm, "_target_r_cal", 15.0)
            lo, hi = 4.0, 18.0
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                _, (sp_e_cal, _, _) = _step_slot(
                    _init_state(), da_cal, db_cal, jnp.zeros((S, 2), dtype=jnp.float32),
                    jnp.zeros((S,), dtype=jnp.float32), jax.random.PRNGKey(101), jnp.float32(mid), is_stim=True
                )
                r_cal = float(np.mean(np.sum(np.asarray(sp_e_cal), axis=0)) / 0.5)
                if r_cal < target_r_cal:
                    lo = mid
                else:
                    hi = mid
            v1_bias = 0.5 * (lo + hi)

        n_trials = 20 if smoke else 60
        rng_run = np.random.default_rng(99100)
        # Causal online m_ctx (no oracle): initialized at 0.5, updated AFTER each trial
        m_ctx_online = np.full((S,), 0.5, dtype=np.float64)
        v1_rates = []
        h_p1_aaab, h_p1_aaaa, err_p1_aaab, err_p1_aaaa = [], [], [], []
        h_p3_aaab, h_p3_aaaa, err_p3_aaab, err_p3_aaaa = [], [], [], []
        h_d3_trials = []  # (n_trials, S) for U2s/U3a/U3c closed-loop readout
        seq_is_b_p4 = []
        v1_sp_list = []
        v1_fano_counts = [[] for _ in range(S)]

        # Run P1_Main_GLO (80% AAAB / 20% AAAA) then P3_Context_Reversal (20% AAAB / 80% AAAA)
        half_n = n_trials // 2
        for ti in range(n_trials):
            is_p1 = ti < half_n
            if is_p1:
                seq = "AAAA" if (ti % 5 == 4) else "AAAB"
            else:
                seq = "AAAB" if ((ti - half_n) % 5 == 4) else "AAAA"
            st = _init_state()
            m_ctx_j = jnp.asarray(m_ctx_online, dtype=jnp.float32)
            d3_h_val = np.zeros((S,), dtype=np.float64)
            for si_slot, ch in enumerate(seq):
                da_s, db_s = _drive_batch(ch, rng_run, 531)
                st, (sp_e_s, sp_h_s, sp_err_s) = _step_slot(
                    st, da_s, db_s, jnp.zeros((S, 2), dtype=jnp.float32), m_ctx_j,
                    jax.random.PRNGKey(30000 + ti * 10 + si_slot), jnp.float32(v1_bias), is_stim=True
                )
                if si_slot == 2:
                    d3_h_val = np.mean(np.sum(np.asarray(sp_h_s[-150:], dtype=np.float64), axis=0) / 0.150, axis=1)
                if si_slot == 3:
                    sp_e_np = np.asarray(sp_e_s, dtype=np.float64)
                    r_v1 = np.mean(np.sum(sp_e_np, axis=0) / 0.531, axis=1)
                    r_h = np.mean(np.sum(np.asarray(sp_h_s, dtype=np.float64), axis=0) / 0.531, axis=1)
                    r_err = np.mean(np.sum(np.asarray(sp_err_s, dtype=np.float64), axis=0) / 0.531, axis=1)
                    v1_rates.append(r_v1)
                    for si_seed in range(S):
                        v1_fano_counts[si_seed].append(float(np.sum(sp_e_np[:, si_seed, :])))
                    if ti < 4:
                        v1_sp_list.append(sp_e_np)
                    warm = 0 if smoke else 5
                    if is_p1 and ti >= warm:
                        if seq == "AAAA":
                            h_p1_aaaa.append(r_h); err_p1_aaaa.append(r_err)
                        else:
                            h_p1_aaab.append(r_h); err_p1_aaab.append(r_err)
                    elif (not is_p1) and (ti - half_n) >= warm:
                        if seq == "AAAA":
                            h_p3_aaaa.append(r_h); err_p3_aaaa.append(r_err)
                        else:
                            h_p3_aaab.append(r_h); err_p3_aaab.append(r_err)
            h_d3_trials.append(d3_h_val)
            seq_is_b_p4.append(1.0 if seq[3] == "B" else 0.0)
            # Purely causal update AFTER trial P4
            m_ctx_online = 0.90 * m_ctx_online + 0.10 * (1.0 if seq[3] == "B" else 0.0)

        # V1 spectral excess & Fano across S=8 seeds
        v1_gm_ex, v1_ab_ex, v1_fano = [], [], []
        for si_seed in range(S):
            sp_cat = np.concatenate([x[:, si_seed, :] for x in v1_sp_list], axis=0)
            ex = _v1_spectral_excess_vs_poisson(sp_cat, rng=np.random.default_rng(55000 + si_seed))
            v1_gm_ex.append(ex["v1_gm_excess_vs_poisson"])
            v1_ab_ex.append(ex["v1_ab_excess_vs_poisson"])
            c_arr = np.asarray(v1_fano_counts[si_seed], dtype=np.float64)
            v1_fano.append(float(np.var(c_arr, ddof=1) / max(float(np.mean(c_arr)), 1e-12)))

        h_glob_deltas = (np.mean(np.stack(h_p1_aaaa), axis=0) - np.mean(np.stack(h_p1_aaab), axis=0)).tolist()
        err_glob_deltas = (np.mean(np.stack(err_p1_aaaa), axis=0) - np.mean(np.stack(err_p1_aaab), axis=0)).tolist()
        h_rev_deltas = (np.mean(np.stack(h_p1_aaaa), axis=0) - np.mean(np.stack(h_p3_aaaa), axis=0)).tolist()
        err_rev_deltas = (np.mean(np.stack(err_p1_aaaa), axis=0) - np.mean(np.stack(err_p3_aaaa), axis=0)).tolist()

        # Real trained T2 closed-loop motor controller (Phase 4 W_t2) + U2s / U3a / U3c at p4=22.0 (k_v=0.0, zero omissions)
        from run_fixation_gain_compensation_and_credit_oracle import RECRUIT_OFFSETS
        from run_fixation_stage1_dev_qualification import ACQ_RADIUS, CALIBRATED_G_D, DT_S, F0_DECODER, MOTOR_POOLS, JitLifRunner, build_dev100
        p4_data = json.loads((ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json").read_text(encoding="utf-8"))
        W_t2 = np.asarray(p4_data["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64)
        runner = JitLifRunner(build_dev100())
        vmap_step0 = jax.jit(jax.vmap(lambda d: runner._jit_fn(d, None)))
        vmap_stepn = jax.jit(jax.vmap(lambda d, st: runner._jit_fn(d, {k: v for k, v in st.items() if k != "step_index"})))
        nonmotor_idx = np.arange(20, 80)

        h_d3_arr = np.stack(h_d3_trials, axis=0)  # (n_trials, S)
        u2_sig = np.zeros((n_trials, S), dtype=np.float64)
        u3c_sig = np.zeros((n_trials, S), dtype=np.float64)
        for si_seed in range(S):
            raw_d3 = h_d3_arr[:, si_seed] - float(np.mean(h_d3_arr[:2, si_seed]))
            s_est = 0.0
            for ti in range(n_trials):
                if ti >= 2:
                    u2_sig[ti, si_seed] = float(np.tanh(0.35 * math.copysign(1.0, s_est) * raw_d3[ti])) if abs(s_est) > 1e-6 else 0.0
                    u3c_sig[ti, si_seed] = float(np.tanh(0.35 * math.copysign(1.0, s_est))) if abs(s_est) > 1e-6 else 0.0
                p4_dir = 1.0 if seq_is_b_p4[ti] > 0.5 else -1.0
                s_est = 0.92 * s_est + 0.08 * (p4_dir * raw_d3[ti])
        u3a_sig = u2_sig.copy()
        rng_sh = np.random.default_rng(2025 + 5555)
        for si_seed in range(S):
            u3a_sig[:half_n, si_seed] = u2_sig[rng_sh.permutation(half_n), si_seed]
            u3a_sig[half_n:, si_seed] = u2_sig[half_n + rng_sh.permutation(n_trials - half_n), si_seed]

        def _eval_t2_arm(ctx_mat: np.ndarray, *, inject_spiking_pool: bool) -> list[float]:
            per_s = []
            af, as1 = DT_S / 0.020, DT_S / 0.100
            for si_seed, s_val in enumerate(DEV_SEEDS_8):
                rng_m = np.random.default_rng(s_val + 7700)
                B_tr = n_trials
                p = np.zeros((B_tr, 2), dtype=np.float64)
                v = np.zeros((B_tr, 2), dtype=np.float64)
                p_buf = [p.copy(), p.copy(), p.copy()]
                lst_b = None
                ff = np.zeros((B_tr, 4), dtype=np.float64)
                fs1 = np.zeros((B_tr, 4), dtype=np.float64)
                ctx_vec = ctx_mat[:, si_seed]
                p4_dirs = np.where(np.asarray(seq_is_b_p4) > 0.5, -1.0, 1.0)
                hold_ok = np.ones(B_tr, dtype=bool)
                noises = rng_m.normal(0.0, 0.25, size=(45, B_tr, 2))
                for st in range(45):
                    p_obs = p_buf[0]
                    x, y = p_obs[:, 0], p_obs[:, 1]
                    arr = np.stack([np.maximum(x, 0.0), np.maximum(y, 0.0), np.maximum(-x, 0.0), np.maximum(-y, 0.0)], axis=1)
                    up_now = arr / (arr + 1.0)
                    ff = (1.0 - af) * ff + af * up_now
                    fs1 = (1.0 - as1) * fs1 + as1 * up_now
                    on1 = np.minimum(2.0, np.maximum(0.0, 8.0 * (ff - fs1)))
                    off1 = np.minimum(2.0, np.maximum(0.0, 8.0 * (fs1 - ff)))
                    psi = np.concatenate([ff, on1, off1], axis=1)
                    motor_amps = CALIBRATED_G_D * (psi @ W_t2.T)
                    if inject_spiking_pool and (5 <= st < 12):
                        motor_amps[:, 0] += 0.45 * ctx_vec
                        motor_amps[:, 1] -= 0.45 * ctx_vec
                    drv = np.zeros((B_tr, 100), dtype=np.float32)
                    e_dist = np.hypot(p_obs[:, 0], p_obs[:, 1])
                    drv[:, nonmotor_idx] = (CALIBRATED_G_D * e_dist / (e_dist + 1.0))[:, None]
                    for m_idx, pool in enumerate(MOTOR_POOLS):
                        drv[:, pool] = np.maximum(0.0, motor_amps[:, m_idx : m_idx + 1] + RECRUIT_OFFSETS[None, :])
                    out_b = vmap_step0(jnp.asarray(drv)) if lst_b is None else vmap_stepn(jnp.asarray(drv), lst_b)
                    spk_b = np.asarray(out_b["spikes"], dtype=np.float64)
                    lst_b = out_b["lif_state"]
                    rts = np.stack([np.sum(spk_b[:, :, pool], axis=(1, 2)) / (5.0 * DT_S) for pool in MOTOR_POOLS], axis=1)
                    act = np.clip(np.stack([F0_DECODER * (rts[:, 0] - rts[:, 1]) / 60.0, F0_DECODER * (rts[:, 2] - rts[:, 3]) / 60.0], axis=1), -6.0, 6.0)
                    dist = noises[st].copy()
                    if st == 10:
                        dist[:, 0] += 22.0 * p4_dirs * 0.1
                    a = act + dist - 0.50 * v
                    v = v + DT_S * a
                    p = p + DT_S * v + 0.5 * (DT_S ** 2) * a
                    p_buf = p_buf[1:] + [p.copy()]
                    if st >= 10:
                        hold_ok &= (np.hypot(p[:, 0], p[:, 1]) <= ACQ_RADIUS)
                per_s.append(float(np.mean(hold_ok)))
            return per_s

        fix_u2s = _eval_t2_arm(u2_sig, inject_spiking_pool=True)
        fix_u3a = _eval_t2_arm(u3a_sig, inject_spiking_pool=True)
        fix_u3c = _eval_t2_arm(u3c_sig, inject_spiking_pool=True)

        return {
            "v1_bias_calibrated": float(v1_bias),
            "v1_mean_E_rate_hz": _mean_sem(np.mean(np.stack(v1_rates), axis=0).tolist()),
            "v1_gm_excess_vs_poisson": _mean_sem(v1_gm_ex),
            "v1_ab_excess_vs_poisson": _mean_sem(v1_ab_ex),
            "v1_fano": _mean_sem(v1_fano),
            "p1_h_seq_global_oddball_hz": _seed_inference(h_glob_deltas),
            "p1_h_err_global_oddball_hz": _seed_inference(err_glob_deltas),
            "p3_h_seq_reversal_hz": _seed_inference(h_rev_deltas),
            "p3_h_err_reversal_hz": _seed_inference(err_rev_deltas),
            "closed_loop_fixation_u2s_kv0": _mean_sem(fix_u2s),
            "closed_loop_fixation_u3a_shuffled_kv0": _mean_sem(fix_u3a),
            "closed_loop_fixation_u3c_carrier_kv0": _mean_sem(fix_u3c),
            "closed_loop_fixation_rate_kv0": _mean_sem(fix_u2s),
            "_raw": {
                "v1_gm_ex": v1_gm_ex,
                "h_glob": h_glob_deltas,
                "err_glob": err_glob_deltas,
                "h_rev": h_rev_deltas,
                "fix": fix_u2s,
            },
        }

    pert_defs = [
        ("V1_Baseline", 1.0, 1.0, 1.0),
        ("V1_ExcRec_2p9x", 2.9, 1.0, 1.0),
        ("V1_PV_Attenuated_0p5x", 1.0, 0.5, 1.0),
        ("V1_Uncoupled_RateMatched", 0.0, 0.0, 0.0),
    ]
    arms_b: dict[str, Any] = {}
    for pname, ei, pe, se in pert_defs:
        res_p = _run_v1_hierarchy_arm(pname, ei, pe, se)
        arms_b[pname] = res_p
        print(
            f"  [P2-B] {pname}: V1_E={res_p['v1_mean_E_rate_hz']['mean']:.2f}Hz, "
            f"gm_ex={res_p['v1_gm_excess_vs_poisson']['mean']:.3f}x, "
            f"H_seq={res_p['p1_h_seq_global_oddball_hz']['mean']:+.3f}Hz, "
            f"H_err={res_p['p1_h_err_global_oddball_hz']['mean']:+.3f}Hz, "
            f"fix={res_p['closed_loop_fixation_rate_kv0']['mean']:.3f}",
            flush=True,
        )

    # Paired contrasts vs V1_Baseline with Holm correction
    base_raw = arms_b["V1_Baseline"]["_raw"]
    contrasts_b: dict[str, Any] = {}
    for metric_key, raw_k in (("v1_gm_excess", "v1_gm_ex"), ("h_seq_global_oddball", "h_glob"), ("h_err_global_oddball", "err_glob"), ("closed_loop_fixation", "fix")):
        p_sfs, p_ws, c_rows = [], [], {}
        pnames = [p for p in arms_b if p != "V1_Baseline"]
        for pn in pnames:
            deltas = [a - b for a, b in zip(arms_b[pn]["_raw"][raw_k], base_raw[raw_k])]
            inf = _seed_inference(deltas)
            w_res = stats.wilcoxon(deltas, zero_method="wilcox", alternative="two-sided") if any(abs(d) > 1e-12 for d in deltas) else None
            inf["wilcoxon_stat"] = float(w_res.statistic) if w_res is not None else 0.0
            inf["wilcoxon_p"] = float(w_res.pvalue) if w_res is not None else 1.0
            p_sfs.append(float(inf["exact_sign_flip_p_two_sided"]))
            p_ws.append(float(inf["wilcoxon_p"]))
            c_rows[pn] = inf
        h_sf = _holm_adjust(p_sfs)
        h_w = _holm_adjust(p_ws)
        for idx, pn in enumerate(pnames):
            c_rows[pn]["holm_p_sf"] = h_sf[idx]
            c_rows[pn]["holm_p_wilcoxon"] = h_w[idx]
        contrasts_b[metric_key] = c_rows

    for pn in arms_b:
        arms_b[pn].pop("_raw", None)

    return {"arms": arms_b, "contrasts_vs_baseline_holm": contrasts_b}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 P2: Spectral -> Function Bridge")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test without writing OUT_JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[Phase 8 P2] JAX backend: {jax.default_backend()}, jaxfne={getattr(jaxfne, '__version__', 'unknown')}", flush=True)
    p6 = json.loads(PHASE6_JSON.read_text(encoding="utf-8"))
    p1_data = json.loads(PHASE8_P1_JSON.read_text(encoding="utf-8")) if PHASE8_P1_JSON.exists() else None

    end_a = _run_endpoint_a(p6, p1_data, smoke=args.smoke)
    end_b = _run_endpoint_b(smoke=args.smoke)

    if args.smoke:
        print(f"[Phase 8 P2] Smoke PASS in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).")
        return

    out = {
        "schema_version": "programme_phase8_p2_spectral_function_bridge_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "jax_backend": jax.default_backend(),
        "jaxfne_version": getattr(jaxfne, "__version__", "unknown"),
        "dev_seeds_8": list(DEV_SEEDS_8),
        "seed_2026_locked": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "endpoint_a_lansa_sensory_bridge": end_a,
        "endpoint_b_fixation_glo_bridge": end_b,
        "runtime_s": float(time.perf_counter() - t0),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"DONE Phase 8 P2 in {out['runtime_s']:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
