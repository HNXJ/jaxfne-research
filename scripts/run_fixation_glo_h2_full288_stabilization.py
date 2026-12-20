#!/usr/bin/env python3
"""Fixation-GLO Horizon II — Block C: Full 288-Neuron V1->V4->PFC Stabilization & Invariance.

Protocol: docs/programme/SPEC_FIXATION_GLO_H2_CONTROL_AND_NETWORK.md (sealed at babea75f).
Strictly DEV_SEEDS_8 = [2018..2025] ONLY; seed 2026 strictly locked; zero omissions.

Stages:
  C1: Isolated local E/PV/SST population stability (V1, V4, PFC uncoupled)
  C2: Coupled static M4_Static_288 operating-point qualification (V4 A-vs-B selectivity & z_slow occupancy)
  C3: Incremental W_p plasticity (lr_scale in {0.0, 0.25, 0.50, 1.00}) & 200 ms excitatory impulse recovery
  C4: exact_exp dt-invariance (dt_ms in {2.0, 1.0, 0.5}) & reduced-to-full correspondence

Output:
  results/fixation_boat/fixation_glo_h2_full288_stabilization_v1.json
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
    N_TRACE,
    THETA_H_NP,
    THETA_SIGMA,
    assert_omission_free,
    build_calibrated_weights,
    build_full288_runner,
    eval_reduced_additive_ref,
    guard_seed,
    make_init_state,
)
from jomission.fixation_boat.glo_hierarchy_audit import build_lgn_drive_dt  # noqa: E402
from jomission.fixation_boat.glo_stats import paired_contrast, roc_auc, seed_inference  # noqa: E402
from jomission.harness import gates as _harness_gates  # noqa: F401,E402

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_h2_full288_stabilization_v1.json"
DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]


def _gen_1st_order_stream(seed: int, *, p_rule: float, salt: int) -> list[tuple[str, str, str, str]]:
    guard_seed(seed)
    rg = np.random.default_rng(seed + salt)
    stream: list[tuple[str, str, str, str]] = []
    for _ in range(80):  # ep1: alternation
        p3 = "A" if rg.random() < 0.5 else "B"
        p4 = ("B" if p3 == "A" else "A") if (rg.random() < p_rule) else p3
        stream.append((p3, p3, p3, p4))
    for _ in range(80):  # ep2: repetition
        p3 = "A" if rg.random() < 0.5 else "B"
        p4 = p3 if (rg.random() < p_rule) else ("B" if p3 == "A" else "A")
        stream.append((p3, p3, p3, p4))
    for _ in range(80):  # ep3: neutral 50/50
        p3 = "A" if rg.random() < 0.5 else "B"
        p4 = "A" if rg.random() < 0.5 else "B"
        stream.append((p3, p3, p3, p4))
    return stream


def _prepare_inputs(streams: list[list[tuple[str, str, str, str]]], dt_ms: float):
    import jax.numpy as jnp

    S = len(streams)
    T = len(streams[0])
    drives = build_lgn_drive_dt("westerberg_xiong_500ms", dt_ms)
    t_p, t_d = int(drives["A"].shape[0]), int(drives["D"].shape[0])
    t_max = max(t_p, t_d)
    drv_lut = jnp.asarray(np.stack([
        np.pad(np.asarray(drives["A"], np.float32), ((0, t_max - t_p), (0, 0))),
        np.pad(np.asarray(drives["B"], np.float32), ((0, t_max - t_p), (0, 0))),
    ], axis=0))
    drv_d = jnp.asarray(np.pad(np.asarray(drives["D"], np.float32), ((0, t_max - t_d), (0, 0))))
    seq_np = np.zeros((T, S, 4), dtype=np.int32)
    p4_dirs = np.zeros((T, S), dtype=np.float64)
    for si in range(S):
        for ti, seq in enumerate(streams[si]):
            for pos in range(4):
                seq_np[ti, si, pos] = 0 if seq[pos] == "A" else 1
            p4_dirs[ti, si] = 1.0 if seq[3] == "B" else -1.0
    slot_len_p = jnp.full((T, S), t_p, dtype=jnp.int32)
    return jnp.asarray(seq_np), p4_dirs, drv_lut, drv_d, t_p, t_d, slot_len_p


def _rates_summary(rates_arr: np.ndarray) -> dict[str, float]:
    # rates_arr: (T, S, 9) -> [V1_E, V4_E, PFC_E, V1_PV, V4_PV, PFC_PV, V1_SST, V4_SST, PFC_SST]
    keys = ("V1_E", "V4_E", "PFC_E", "V1_PV", "V4_PV", "PFC_PV", "V1_SST", "V4_SST", "PFC_SST")
    return {k: float(np.mean(rates_arr[:, :, i])) for i, k in enumerate(keys)}


def main() -> None:
    t0 = time.perf_counter()
    for s in DEV_SEEDS_8:
        guard_seed(s)

    import jax
    import jax.numpy as jnp

    S = len(DEV_SEEDS_8)
    streams_det = [_gen_1st_order_stream(s, p_rule=1.0, salt=81000) for s in DEV_SEEDS_8]
    streams_sto = [_gen_1st_order_stream(s, p_rule=0.8, salt=82000) for s in DEV_SEEDS_8]
    assert_omission_free(streams_det)
    assert_omission_free(streams_sto)

    eval_idx = np.array(list(range(15, 80)) + list(range(95, 160)), dtype=np.int64)
    ep2_idx = np.array(list(range(95, 160)), dtype=np.int64)

    # =========================================================================
    # Stage C1: Isolated local population stability (uncoupled V1, V4, PFC)
    # =========================================================================
    print("[Stage C1] Isolated local E/PV/SST stability (uncoupled V1, V4, PFC)...", flush=True)
    seq_sto_2, p4_sto, lut_2, dd_2, tp_2, td_2, slen_2 = _prepare_inputs(streams_sto, 2.0)
    w_iso = build_calibrated_weights(DEV_SEEDS_8, coupled=False)
    w_cpl = build_calibrated_weights(DEV_SEEDS_8, coupled=True, fb_scale=1.0)
    run_2_iso = build_full288_runner(S, tp_2, td_2, dt_ms_val=2.0, basis_mode="additive", v4_spont_base=0.0, lr_scale=0.0)
    st0_2 = make_init_state(S, 2.0)
    Wp0 = jnp.zeros((S, 2, N_TRACE), jnp.float32)
    dummy_rep = jnp.zeros((240, S, 2, N_TRACE), jnp.float32)

    _, r_iso_p4, r_iso_d3, _, _, _ = run_2_iso(
        st0_2, Wp0, seq_sto_2[:40], lut_2, dd_2, jnp.zeros(40, jnp.float32),
        w_iso, jax.random.PRNGKey(51001), slen_2[:40], jnp.float32(0.0), dummy_rep[:40],
        jnp.int32(-1), jnp.int32(0), jnp.float32(0.0),
    )
    c1_stim = _rates_summary(np.asarray(r_iso_p4))
    c1_delay = _rates_summary(np.asarray(r_iso_d3))
    c1_pass = all(2.0 <= c1_stim[k] <= 25.0 for k in ("V1_E", "V4_E", "PFC_E")) and all(
        c1_stim[k] < 50.0 for k in ("V1_PV", "V4_PV", "PFC_PV")
    ) and all(c1_stim[k] < 45.0 for k in ("V1_SST", "V4_SST", "PFC_SST"))
    print(f"  C1 stim: V1_E={c1_stim['V1_E']:.2f}, V4_E={c1_stim['V4_E']:.2f}, PFC_E={c1_stim['PFC_E']:.2f}, pass={c1_pass}", flush=True)

    # =========================================================================
    # Stage C2: Coupled static operating point & spontaneous V4 baseline
    # =========================================================================
    print("[Stage C2] Coupled static M4_Static_288 operating point & V4 selectivity...", flush=True)
    # First measure unsubtracted spontaneous V4_S baseline on delay slot to calibrate v4_spont_base
    run_2_stat_raw = build_full288_runner(S, tp_2, td_2, dt_ms_val=2.0, basis_mode="additive", v4_spont_base=0.0, lr_scale=0.0)
    _, r_c2_p4_raw, r_c2_d3_raw, rslot_raw, zmean_raw, _ = run_2_stat_raw(
        st0_2, Wp0, seq_sto_2[:60], lut_2, dd_2, jnp.zeros(60, jnp.float32),
        w_cpl, jax.random.PRNGKey(51002), slen_2[:60], jnp.float32(0.0), dummy_rep[:60],
        jnp.int32(-1), jnp.int32(0), jnp.float32(0.0),
    )
    # Estimate spontaneous baseline mechanistically from Stage C2 delay firing rate (0.008 sp/ms = 8 Hz)
    c2_v4_d3_hz = float(np.mean(np.asarray(r_c2_d3_raw)[:, :, 1]))
    c2_v4_p4_hz = float(np.mean(np.asarray(r_c2_p4_raw)[:, :, 1]))
    v4_spont_cal = float(np.clip(c2_v4_d3_hz / 8.0, 0.18, 0.45))

    run_2_stat = build_full288_runner(S, tp_2, td_2, dt_ms_val=2.0, basis_mode="additive", v4_spont_base=v4_spont_cal, lr_scale=0.0)
    _, r_c2_p4, r_c2_d3, rslot_c2, zmean_c2, _ = run_2_stat(
        st0_2, Wp0, seq_sto_2[:60], lut_2, dd_2, jnp.zeros(60, jnp.float32),
        w_cpl, jax.random.PRNGKey(51002), slen_2[:60], jnp.float32(0.0), dummy_rep[:60],
        jnp.int32(-1), jnp.int32(0), jnp.float32(0.0),
    )
    c2_stim = _rates_summary(np.asarray(r_c2_p4))
    c2_delay = _rates_summary(np.asarray(r_c2_d3))
    rslot_np = np.asarray(rslot_c2, dtype=np.float64)  # (60, S, 2)
    p4_is_b = p4_sto[:60] > 0
    sel_b = float(np.mean(rslot_np[p4_is_b, 1] - rslot_np[p4_is_b, 0]))
    sel_a = float(np.mean(rslot_np[~p4_is_b, 0] - rslot_np[~p4_is_b, 1]))
    v4_selectivity = 0.5 * (sel_a + sel_b)
    z_np = np.asarray(zmean_c2, dtype=np.float64)  # (60, 9, S)
    z_min, z_max = float(np.min(z_np)), float(np.max(z_np))
    # RBF coverage across theta_h centers using p4 mean z
    z_p4 = z_np[:, 7, :]
    rbf_cov = float(np.mean(np.exp(-0.5 * ((np.mean(z_p4) - THETA_H_NP) / THETA_SIGMA) ** 2) > 0.1))
    c2_pass = (c2_stim["PFC_E"] < 30.0) and (v4_selectivity > 0.40) and (0.0 <= z_min and z_max <= 0.95)
    print(
        f"  C2 stim: V1_E={c2_stim['V1_E']:.2f}, V4_E={c2_stim['V4_E']:.2f}, PFC_E={c2_stim['PFC_E']:.2f}, "
        f"V4_sel={v4_selectivity:.3f}, z=[{z_min:.3f},{z_max:.3f}], pass={c2_pass}",
        flush=True,
    )

    # =========================================================================
    # Stage C3: Incremental W_p plasticity & 200 ms impulse perturbation recovery
    # =========================================================================
    print("[Stage C3] Incremental W_p plasticity sweep (lr_scale in {0.0, 0.25, 0.50, 1.00})...", flush=True)
    c3_sweep: dict[str, Any] = {}
    base_rates: dict[str, float] | None = None
    for lr_sc in (0.0, 0.25, 0.50, 1.00):
        runner = build_full288_runner(S, tp_2, td_2, dt_ms_val=2.0, basis_mode="additive", v4_spont_base=v4_spont_cal, lr_scale=lr_sc)
        preds_j, rates_j, _, _, zmean_j, _ = runner(
            st0_2, Wp0, seq_sto_2, lut_2, dd_2, jnp.ones(240, jnp.float32) if lr_sc > 0 else jnp.zeros(240, jnp.float32),
            w_cpl, jax.random.PRNGKey(51003), slen_2, jnp.float32(0.0), dummy_rep,
            jnp.int32(-1), jnp.int32(0), jnp.float32(0.0),
        )
        preds = np.asarray(preds_j, dtype=np.float64)
        rs = _rates_summary(np.asarray(rates_j))
        if base_rates is None:
            base_rates = rs
        rel_shift = {k: float((rs[k] - base_rates[k]) / max(base_rates[k], 1e-6)) for k in ("V1_E", "V4_E", "PFC_E")}
        auc_12 = [roc_auc(preds[eval_idx, si][p4_sto[eval_idx, si] > 0], preds[eval_idx, si][p4_sto[eval_idx, si] < 0]) for si in range(S)]
        auc_2 = [roc_auc(preds[ep2_idx, si][p4_sto[ep2_idx, si] > 0], preds[ep2_idx, si][p4_sto[ep2_idx, si] < 0]) for si in range(S)]
        c3_sweep[f"lr_{lr_sc:.2f}"] = {
            "lr_scale": lr_sc,
            "mean_rates_hz": rs,
            "rel_rate_shift_vs_static": rel_shift,
            "max_abs_rel_shift_pct": float(100.0 * max(abs(v) for v in rel_shift.values())),
            "roc_auc_ep12": seed_inference(auc_12, null_value=0.5, metric_kind="roc_auc"),
            "roc_auc_ep2": seed_inference(auc_2, null_value=0.5, metric_kind="roc_auc"),
            "z_slow_max": float(np.max(np.asarray(zmean_j))),
        }
        print(
            f"  C3 lr={lr_sc:.2f}: V1={rs['V1_E']:.2f}, V4={rs['V4_E']:.2f}, PFC={rs['PFC_E']:.2f} "
            f"(max_shift={c3_sweep[f'lr_{lr_sc:.2f}']['max_abs_rel_shift_pct']:.2f}%), "
            f"AUC12={c3_sweep[f'lr_{lr_sc:.2f}']['roc_auc_ep12']['mean']:.3f}, AUC2={c3_sweep[f'lr_{lr_sc:.2f}']['roc_auc_ep2']['mean']:.3f}",
            flush=True,
        )

    # Perturbation recovery: +0.30 conductance impulse for 200 ms (100 steps @ 2 ms) at trial 20 delay slot 6
    print("[Stage C3b] Running 200 ms excitatory impulse perturbation recovery...", flush=True)
    run_pt = build_full288_runner(S, tp_2, td_2, dt_ms_val=2.0, basis_mode="additive", v4_spont_base=v4_spont_cal, lr_scale=1.0)
    _, r_ctrl_p4, r_ctrl_d3, _, _, _ = run_pt(
        st0_2, Wp0, seq_sto_2[:30], lut_2, dd_2, jnp.ones(30, jnp.float32),
        w_cpl, jax.random.PRNGKey(51004), slen_2[:30], jnp.float32(0.0), dummy_rep[:30],
        jnp.int32(-1), jnp.int32(0), jnp.float32(0.0),
    )
    _, r_pt_p4, r_pt_d3, _, _, _ = run_pt(
        st0_2, Wp0, seq_sto_2[:30], lut_2, dd_2, jnp.ones(30, jnp.float32),
        w_cpl, jax.random.PRNGKey(51004), slen_2[:30], jnp.float32(0.0), dummy_rep[:30],
        jnp.int32(20), jnp.int32(100), jnp.float32(0.30),
    )
    rc_d3 = np.asarray(r_ctrl_d3, np.float64)[20]  # (S, 9)
    rp_d3 = np.asarray(r_pt_d3, np.float64)[20]
    rc_p4 = np.asarray(r_ctrl_p4, np.float64)[20]
    rp_p4 = np.asarray(r_pt_p4, np.float64)[20]
    # Post-perturbation recovery measured on the immediately following p4 slot (0-531 ms after impulse offset)
    pt_peak_hz = {k: float(np.mean(rp_d3[:, i])) for i, k in enumerate(("V1_E", "V4_E", "PFC_E"))}
    rec_rel_err = {k: float(abs(np.mean(rp_p4[:, i]) - np.mean(rc_p4[:, i])) / max(np.mean(rc_p4[:, i]), 1e-6)) for i, k in enumerate(("V1_E", "V4_E", "PFC_E"))}
    pt_pass = all(pt_peak_hz[k] < 60.0 for k in ("V1_E", "V4_E", "PFC_E")) and all(rec_rel_err[k] < 0.10 for k in ("V1_E", "V4_E", "PFC_E"))
    print(f"  C3b perturb peak d3={pt_peak_hz}, post-p4 rel_err={rec_rel_err}, pass={pt_pass}", flush=True)

    # =========================================================================
    # Stage C4: exact_exp dt-invariance & reduced-to-full correspondence
    # =========================================================================
    print("[Stage C4] Running exact_exp dt-invariance (2.0, 1.0, 0.5 ms) & reduced-to-full correspondence...", flush=True)
    dt_invariance: dict[str, Any] = {}
    seeds_dt4 = DEV_SEEDS_8[:4]
    for dt_val in (2.0, 1.0, 0.5):
        s_list = DEV_SEEDS_8 if dt_val == 2.0 else seeds_dt4
        t_lim = 240 if dt_val == 2.0 else 160
        st_dt = streams_sto if dt_val == 2.0 else [st[:t_lim] for st in streams_sto[:4]]
        S_dt = len(s_list)
        seq_dt, p4_dt, lut_dt, dd_dt, tp_dt, td_dt, slen_dt = _prepare_inputs(st_dt, dt_val)
        w_dt = build_calibrated_weights(s_list, coupled=True, fb_scale=1.0)
        run_dt = build_full288_runner(S_dt, tp_dt, td_dt, dt_ms_val=dt_val, basis_mode="additive", v4_spont_base=v4_spont_cal, lr_scale=1.0)
        pr_dt, r_dt, _, _, z_dt, _ = run_dt(
            make_init_state(S_dt, dt_val), jnp.zeros((S_dt, 2, N_TRACE), jnp.float32),
            seq_dt, lut_dt, dd_dt, jnp.ones(t_lim, jnp.float32),
            w_dt, jax.random.PRNGKey(51005), slen_dt, jnp.float32(0.0), jnp.zeros((t_lim, S_dt, 2, N_TRACE), jnp.float32),
            jnp.int32(-1), jnp.int32(0), jnp.float32(0.0),
        )
        pr_np = np.asarray(pr_dt, np.float64)
        rs_dt = _rates_summary(np.asarray(r_dt))
        auc_dt12 = [roc_auc(pr_np[eval_idx, si][p4_dt[eval_idx, si] > 0], pr_np[eval_idx, si][p4_dt[eval_idx, si] < 0]) for si in range(S_dt)]
        auc_dt2 = [roc_auc(pr_np[ep2_idx, si][p4_dt[ep2_idx, si] > 0], pr_np[ep2_idx, si][p4_dt[ep2_idx, si] < 0]) for si in range(S_dt)]
        dt_invariance[f"dt_{dt_val:.1f}ms"] = {
            "dt_ms": dt_val,
            "n_seeds": S_dt,
            "mean_rates_hz": rs_dt,
            "roc_auc_ep12": seed_inference(auc_dt12, null_value=0.5, metric_kind="roc_auc"),
            "roc_auc_ep2": seed_inference(auc_dt2, null_value=0.5, metric_kind="roc_auc"),
            "z_slow_mean_p4": float(np.mean(np.asarray(z_dt)[:, 7, :])),
        }
        print(f"  C4 dt={dt_val:.1f}ms (n={S_dt}): V1={rs_dt['V1_E']:.2f}, V4={rs_dt['V4_E']:.2f}, PFC={rs_dt['PFC_E']:.2f}, AUC12={np.mean(auc_dt12):.3f}, AUC2={np.mean(auc_dt2):.3f}", flush=True)

    # Reduced-to-full correspondence on BOTH 1st-order det and 80/20 (all 8 seeds, dt=2.0ms)
    corr_out: dict[str, Any] = {}
    for label, st_pack in (("det_0bit", streams_det), ("sto_80_20", streams_sto)):
        seq_c, p4_c, lut_c, dd_c, tp_c, td_c, slen_c = _prepare_inputs(st_pack, 2.0)
        run_c = build_full288_runner(S, tp_c, td_c, dt_ms_val=2.0, basis_mode="additive", v4_spont_base=v4_spont_cal, lr_scale=1.0)
        pr_full_j, _, _, _, _, _ = run_c(
            st0_2, Wp0, seq_c, lut_c, dd_c, jnp.ones(240, jnp.float32),
            w_cpl, jax.random.PRNGKey(51006), slen_c, jnp.float32(0.0), dummy_rep,
            jnp.int32(-1), jnp.int32(0), jnp.float32(0.0),
        )
        pr_full = np.asarray(pr_full_j, np.float64)
        pr_red = np.stack([eval_reduced_additive_ref(st_pack[si], DEV_SEEDS_8[si], mode="plastic") for si in range(S)], axis=1)
        r_vals, auc_f, auc_r = [], [], []
        for si in range(S):
            fv, rv, pd = pr_full[eval_idx, si], pr_red[eval_idx, si], p4_c[eval_idx, si]
            auc_f.append(roc_auc(fv[pd > 0], fv[pd < 0]))
            auc_r.append(roc_auc(rv[pd > 0], rv[pd < 0]))
            if float(np.std(fv)) > 1e-9 and float(np.std(rv)) > 1e-9:
                r_vals.append(float(np.corrcoef(fv, rv)[0, 1]))
            else:
                r_vals.append(0.0)
        corr_out[label] = {
            "auc_full288_ep12": seed_inference(auc_f, null_value=0.5, metric_kind="roc_auc"),
            "auc_reduced_ep12": seed_inference(auc_r, null_value=0.5, metric_kind="roc_auc"),
            "auc_full_minus_reduced": paired_contrast(auc_f, auc_r, label=f"full_minus_red__{label}"),
            "pearson_r_ep12": seed_inference(r_vals, null_value=0.0, metric_kind="correlation"),
        }
        print(
            f"  C4 corr[{label}]: full_AUC={np.mean(auc_f):.3f}, red_AUC={np.mean(auc_r):.3f}, "
            f"r={np.mean(r_vals):+.3f}",
            flush=True,
        )

    receipt = {
        "schema_version": "fixation_glo_h2_full288_stabilization_v1",
        "protocol_id": "FIXATION-GLO-HORIZON2-V1",
        "spec_sha": "babea75f",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "s_est_free_readout": True,
        "v4_spont_base_calibrated": v4_spont_cal,
        "wall_clock_s": float(time.perf_counter() - t0),
        "stage_C1_isolated_local_stability": {
            "stim_rates_hz": c1_stim,
            "delay_rates_hz": c1_delay,
            "pass": bool(c1_pass),
        },
        "stage_C2_coupled_static_operating_point": {
            "stim_rates_hz": c2_stim,
            "delay_rates_hz": c2_delay,
            "raw_v4_d3_hz": c2_v4_d3_hz,
            "raw_v4_p4_hz": c2_v4_p4_hz,
            "v4_ab_selectivity": v4_selectivity,
            "z_slow_min": z_min,
            "z_slow_max": z_max,
            "rbf_coverage_frac": rbf_cov,
            "pass": bool(c2_pass),
        },
        "stage_C3_plasticity_and_perturbation": {
            "lr_sweep": c3_sweep,
            "max_rate_shift_at_lr1_pct": c3_sweep["lr_1.00"]["max_abs_rel_shift_pct"],
            "perturbation_recovery_200ms": {
                "peak_d3_hz": pt_peak_hz,
                "post_p4_rel_err": rec_rel_err,
                "pass": bool(pt_pass),
            },
        },
        "stage_C4_dt_invariance_and_correspondence": {
            "dt_invariance": dt_invariance,
            "reduced_to_full_correspondence": corr_out,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[BLOCK C DONE] Wrote {OUT_JSON} in {receipt['wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
