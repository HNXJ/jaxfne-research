#!/usr/bin/env python3
"""LANSA-P19: Mouse Allen V1 Composition vs. Macaque Chen 2023 Composition (Identical LANSA v6 Workflow).

Single principal delta: replace Macaque Chen 2023 12-population counts with Mouse Allen V1
(Billeh et al. 2020, docs/laminar_motif/data/allen_v1_blocks.json, source SHA bd25da66)
Hamilton-apportioned to exact N = 5,000 (S=28.3%, M=29.7%, D=42.1%, S/D=0.67x vs Macaque 1.42x).
All other parameters (Allen V1 EM connectivity, 3D delays, Neuropixels rate targets, AdEx params,
32-segment Kirchhoff-conserving Rall cables, LSA/Unipolar/Point observation operators, JaxFNE 0.5.17,
paired seeds [1001..1005]) are held strictly identical to LANSA v6.

Memory-safe architecture:
  - Runs each seed in an isolated child process (--seed <S>) routed strictly through
    /home/hamm/.cache/claude-tmp/gpu_queue_run.py (~/.claude/suite.lock + MemAvailable >= 60 GiB
    + systemd-run --user --scope 12 GiB cgroup).
  - Writes compact checkpoint JSON to ~/.cache/claude-tmp/jomission_p19/seed_<S>.json.

Outputs:
  - results/lansa_divergence/lansa_p19_mouse_allen_v1.json
  - paper/jomission_lansa_v6/figures/fig12_v6_p19_mouse_vs_macaque.png
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import resource
import subprocess
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

ALLEN_BLOCKS_PATH = ROOT / "docs" / "laminar_motif" / "data" / "allen_v1_blocks.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p19_mouse_allen_v1.json"
OUT_FIG = ROOT / "paper" / "jomission_lansa_v6" / "figures" / "fig12_v6_p19_mouse_vs_macaque.png"
CKPT_DIR = pathlib.Path("/home/hamm/.cache/claude-tmp/jomission_p19")
GPU_QUEUE_WRAPPER = pathlib.Path("/home/hamm/.cache/claude-tmp/gpu_queue_run.py")

SEEDS_N5 = [1001, 1002, 1003, 1004, 1005]
T_CRIT_DF4 = 2.776445105
GEOMS = ("LSA_Pia", "LSA_Unipolar", "Point_Pia")


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def compute_mouse_allen_counts(n_total: int = 5000) -> dict[tuple[str, str], int]:
    """Compute exact Hamilton-apportioned 12-population counts from allen_v1_blocks.json (L2-L6)."""
    raw = json.loads(ALLEN_BLOCKS_PATH.read_text(encoding="utf-8"))["pops"]
    raw_12 = {
        ("S", "E"): int(raw["L2/3_Exc"]["N"]),
        ("S", "PV"): int(raw["L2/3_PV"]["N"]),
        ("S", "SST"): int(raw["L2/3_SST"]["N"]),
        ("S", "VIP"): int(raw["L2/3_VIP"]["N"]),
        ("M", "E"): int(raw["L4_Exc"]["N"]),
        ("M", "PV"): int(raw["L4_PV"]["N"]),
        ("M", "SST"): int(raw["L4_SST"]["N"]),
        ("M", "VIP"): int(raw["L4_VIP"]["N"]),
        ("D", "E"): int(raw["L5_ET"]["N"]) + int(raw["L5_IT"]["N"]) + int(raw["L5_NP"]["N"]) + int(raw["L6_Exc"]["N"]),
        ("D", "PV"): int(raw["L5_PV"]["N"]) + int(raw["L6_PV"]["N"]),
        ("D", "SST"): int(raw["L5_SST"]["N"]) + int(raw["L6_SST"]["N"]),
        ("D", "VIP"): int(raw["L5_VIP"]["N"]) + int(raw["L6_VIP"]["N"]),
    }
    tot = float(sum(raw_12.values()))
    exact = {k: (float(v) * float(n_total) / tot) for k, v in raw_12.items()}
    floors = {k: int(math.floor(val)) for k, val in exact.items()}
    rem = int(n_total) - sum(floors.values())
    order = sorted(exact.keys(), key=lambda k: (exact[k] - floors[k]), reverse=True)
    for k in order[:rem]:
        floors[k] += 1
    assert sum(floors.values()) == int(n_total), f"Sum mismatch: {sum(floors.values())} != {n_total}"
    return floors


def build_mouse_allen_spec(
    *,
    n_total: int = 5000,
    sigma_xy_mm: float = 0.20,
    r_sheet_mm: float = 0.80,
    intralaminar_pv: bool = True,
    delay_mode: str = "3d",
    seed: int = 1001,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Identical to build_p6_spec except 12-population counts come from Mouse Allen V1."""
    from jomission.laminar import emergence_adex as em, source_geometry_factorial as sgf
    from jaxfne import emitters_adex as ea

    rng = np.random.default_rng(int(seed))
    rng_pos = np.random.default_rng(20261215 + int(seed))
    counts = compute_mouse_allen_counts(n_total)
    ctypes = ("E", "PV", "SST", "VIP")

    labels_adex: list[str] = []
    pop_names: list[str] = []
    pop_slices: dict[str, slice] = {}
    neuron_layer: list[str] = []
    neuron_ctype: list[str] = []
    idx = 0
    for lay in em.LAYERS:
        for ct in ctypes:
            cnt = int(counts[(lay, ct)])
            pname = f"{lay}_{ct}"
            pop_names.append(pname)
            pop_slices[pname] = slice(idx, idx + cnt)
            labels_adex.extend([em._adex_label(ct)] * cnt)
            neuron_layer.extend([lay] * cnt)
            neuron_ctype.extend([ct] * cnt)
            idx += cnt
    actual_n = idx
    params = ea.make_adex_params(labels_adex)

    r_cyl = float(r_sheet_mm) * np.sqrt(rng_pos.uniform(0.0, 1.0, size=actual_n))
    phi_cyl = rng_pos.uniform(0.0, 2.0 * math.pi, size=actual_n)
    x_pos = r_cyl * np.cos(phi_cyl)
    y_pos = r_cyl * np.sin(phi_cyl)
    z_pos = np.zeros(actual_n, dtype=np.float64)
    for lay in em.LAYERS:
        z_lo, z_hi = sgf.LAYER_DEPTH_BOUNDS_MM[lay]
        mask_l = np.array([nl == lay for nl in neuron_layer])
        z_pos[mask_l] = rng_pos.uniform(z_lo, z_hi, size=int(np.sum(mask_l)))

    q_ee = 2.0
    q_e_inh = 3.0
    q_vip_inh = 5.0
    receptor_tau = (2.0, 4.0, 15.0, 8.0, 2.0, 2.0, 8.0, 2.0)
    q_pv_e_sm = 5.0 * (8.0 / 4.0)
    q_pv_e_d = 5.0 * (8.0 / 8.0)
    q_pv_pv_sm = 5.0 * (8.0 / 4.0)
    q_pv_pv_d = 5.0 * (8.0 / 8.0)
    q_sst_inh = 5.0 * (8.0 / 15.0)
    receptor_rev = (0.0, -80.0, -80.0, -80.0, 0.0, 0.0, -80.0, 0.0)

    em_probs = em._allen_collapse_probs(include_vip=True)
    ee_mean = max(1e-6, float(np.mean([em_probs[(l, "E", l, "E")] for l in em.LAYERS])))
    scale_allen = 0.10 / ee_mean

    pre_list: list[np.ndarray] = []
    post_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    rec_list: list[np.ndarray] = []
    d3d_list: list[np.ndarray] = []

    for b_pre in pop_names:
        l_pre, ct_pre = b_pre.split("_")
        s_pre = pop_slices[b_pre]
        idx_pre = np.arange(s_pre.start, s_pre.stop, dtype=np.int32)
        sigma_z = 0.15 if ct_pre == "PV" else 0.50
        for b_post in pop_names:
            l_post, ct_post = b_post.split("_")
            if intralaminar_pv and ct_pre == "PV" and l_pre != l_post:
                continue
            s_post = pop_slices[b_post]
            idx_post = np.arange(s_post.start, s_post.stop, dtype=np.int32)
            p_raw = float(em_probs.get((l_pre, ct_pre, l_post, ct_post), 0.0))
            p_local = min(0.55, max(0.0, p_raw * scale_allen))
            if p_local <= 0.0:
                continue

            if ct_pre == "E":
                rec = 5 if (l_pre == "S" and l_post == "D") else 0
                w0 = q_ee if ct_post == "E" else q_e_inh
            elif ct_pre == "PV":
                rec = 6 if l_post == "D" else 1
                w0 = (q_pv_e_d if l_post == "D" else q_pv_e_sm) if ct_post == "E" else (q_pv_pv_d if l_post == "D" else q_pv_pv_sm)
            elif ct_pre == "SST":
                rec = 2
                w0 = q_sst_inh
            else:
                rec = 3
                w0 = q_vip_inh

            dx = x_pos[idx_pre][:, None] - x_pos[idx_post][None, :]
            dy = y_pos[idx_pre][:, None] - y_pos[idx_post][None, :]
            dz = z_pos[idx_pre][:, None] - z_pos[idx_post][None, :]
            dxy2 = dx * dx + dy * dy
            dz2 = dz * dz
            if math.isfinite(sigma_xy_mm):
                p_ij = np.minimum(0.55, p_local * np.exp(-dxy2 / (2.0 * float(sigma_xy_mm) ** 2) - dz2 / (2.0 * sigma_z ** 2)))
            else:
                p_ij = np.full((idx_pre.size, idx_post.size), p_local, dtype=np.float64)

            mat = rng.random(p_ij.shape) < p_ij
            if b_pre == b_post:
                np.fill_diagonal(mat, False)
            ii, jj = np.nonzero(mat)
            if ii.size == 0:
                continue
            pre_list.append(idx_pre[ii])
            post_list.append(idx_post[jj])
            w_list.append(np.full(ii.size, float(w0), dtype=np.float32))
            rec_list.append(np.full(ii.size, int(rec), dtype=np.int32))
            d_mm = np.sqrt(dxy2[ii, jj] + dz2[ii, jj])
            d3d_list.append(np.clip(1.0 + d_mm / 0.15 + rng.uniform(0.0, 1.5, size=ii.size), 1.0, 9.0).astype(np.float32))

    pre_all = np.concatenate(pre_list)
    post_all = np.concatenate(post_list)
    w_all = np.concatenate(w_list)
    rec_all = np.concatenate(rec_list)
    delay_all = np.concatenate(d3d_list)
    edge_delay_steps = np.maximum(1, np.rint(delay_all / 0.2).astype(np.int32))

    sp = {
        "n_total": actual_n,
        "counts": {f"{l}_{ct}": int(counts[(l, ct)]) for l in em.LAYERS for ct in ctypes},
        "seed": seed,
        "w_rec_scale": 1.0,
        "pop_names": pop_names,
        "pop_slices": pop_slices,
        "neuron_layer": neuron_layer,
        "neuron_ctype": neuron_ctype,
        "params": params,
        "edge_pre": pre_all,
        "edge_post": post_all,
        "edge_weight_nS": w_all,
        "edge_receptor": rec_all,
        "edge_delay_steps": edge_delay_steps,
        "receptor_tau_ms": receptor_tau,
        "receptor_reversal_mV": receptor_rev,
        "ext_targets": np.arange(actual_n, dtype=np.int32),
        "ext_weight_nS": 2.0,
        "n_edges": int(pre_all.size),
    }
    return sp, x_pos, y_pos, z_pos


def run_single_seed(seed: int, allow_cpu: bool = False) -> None:
    import jax
    from jomission.laminar import emergence_adex as em
    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive
    from run_lansa_p7_mechanistic_dissection import _exact_with_map_metrics
    from run_lansa_p8_scientific_closure import build_exact_lsa_4490_kernels
    from run_lansa_p12_interareal_theta import _verify_runtime_provenance
    from run_lansa_p17a_pairwise_phase_dipole import decompose_6pair_phase_dipole
    from run_lansa_p17b_phase_dipole_n5 import (
        build_three_geometry_kernels,
        compute_oscillation_peaks,
        compute_sst_vip_and_spike_phase_budget,
    )
    from run_lansa_p17c_causal_ablation import build_p17c_arm_spec
    from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS
    from run_scz_h0_h3_healthy_gamma import (
        DT_MS,
        DURATION_MS,
        FREQS_FINE,
        _make_nonoscillatory_stim,
        _run_sim,
    )

    t0 = time.time()
    prov = _verify_runtime_provenance(allow_cpu=allow_cpu)
    sp_base, x_pos, y_pos, z_pos = build_mouse_allen_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed)
    all_e_idx = np.concatenate([
        np.arange(sp_base["pop_slices"][f"{l}_E"].start, sp_base["pop_slices"][f"{l}_E"].stop, dtype=np.int32)
        for l in em.LAYERS
    ])
    n_e_layers = tuple(int(sp_base["pop_slices"][f"{l}_E"].stop - sp_base["pop_slices"][f"{l}_E"].start) for l in em.LAYERS)
    _, K_std, _, max_kcl_std = build_exact_lsa_4490_kernels(x_pos, y_pos, z_pos, sp_base, rho_excl_mm=0.030)
    K_geoms, max_kcl_fine = build_three_geometry_kernels(x_pos, y_pos, z_pos, sp_base, FREQS_FINE, rho_excl_mm=0.030)
    max_kcl = max(float(max_kcl_std), float(max_kcl_fine))

    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS], dtype=np.int64)
    idx_f_fine = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS_FINE], dtype=np.int64)
    stim_spont, _ = _make_nonoscillatory_stim(sp_base, "H0_Spontaneous", seed=seed, n_ms=int(round(DURATION_MS)))

    # 1. M1_Mouse_Baseline (sigma_xy=0.20)
    ext_m1 = calibrate_rate_matched_drive(sp_base, n_iters=6)
    i5_m1, sp_eval_m1, rates_m1 = _run_sim(sp_base, ext_m1, all_e_idx, seed, stim_spont)
    m1_std = _exact_with_map_metrics(i5_m1, K_std, n_e_layers, idx_f_proto)

    # M0_Mouse_PassiveShot (circular-shift self-only from M1 currents -> zero cross-cell covariance)
    rng_sh = np.random.default_rng(seed + 9991)
    i5_sh = i5_m1.copy()
    T_len = i5_sh.shape[0]
    shifts = rng_sh.integers(250, T_len - 250, size=i5_sh.shape[1])
    for ni in range(i5_sh.shape[1]):
        i5_sh[:, ni, :] = np.roll(i5_sh[:, ni, :], int(shifts[ni]), axis=0)
    m0_std = _exact_with_map_metrics(i5_sh, K_std, n_e_layers, idx_f_proto)
    del i5_sh

    geom_m1: dict[str, Any] = {}
    for gname in GEOMS:
        dec = decompose_6pair_phase_dipole(i5_m1, K_geoms[gname], idx_f_fine, FREQS_FINE, CHANNELS)
        geom_m1[gname] = {
            "max_closure_rel_err": dec["max_closure_rel_err"],
            "theta_pv_sst_frac": float(dec["bands"]["theta"]["pair_frac"]["PV__SST_VIP"]),
            "ab_pv_sst_frac": float(dec["bands"]["ab"]["pair_frac"]["PV__SST_VIP"]),
            "gamma_pv_sst_frac": float(dec["bands"]["gamma"]["pair_frac"]["PV__SST_VIP"]),
            "theta_cos_K": float(dec["bands"]["theta"]["dipole_cos_K"]["PV__SST_VIP"]),
        }
    sst_vip_m1 = compute_sst_vip_and_spike_phase_budget(sp_eval_m1, sp_base, idx_f_fine, FREQS_FINE, dt_ms=DT_MS)
    osc_m1 = compute_oscillation_peaks(i5_m1, K_geoms["LSA_Pia"], idx_f_fine, FREQS_FINE, CHANNELS)
    del i5_m1, sp_eval_m1
    _JIT_SCAN_P1_CACHE.clear()
    jax.clear_caches()
    gc.collect()

    # 2. M2_Mouse_Unrestricted (sigma_xy=inf)
    sp_unr, _, _, _ = build_mouse_allen_spec(sigma_xy_mm=float("inf"), intralaminar_pv=True, delay_mode="3d", seed=seed)
    ext_m2 = calibrate_rate_matched_drive(sp_unr, n_iters=6)
    i5_m2, _, rates_m2 = _run_sim(sp_unr, ext_m2, all_e_idx, seed, stim_spont)
    m2_std = _exact_with_map_metrics(i5_m2, K_std, n_e_layers, idx_f_proto)
    del i5_m2, sp_unr
    _JIT_SCAN_P1_CACHE.clear()
    jax.clear_caches()
    gc.collect()

    # 3. M3_Mouse_Cut_PV_SST (causal ablation of S_PV <-> S_SST)
    sp_cut, _ = build_p17c_arm_spec(sp_base, "I2_No_SST_PV_Mutual")
    ext_m3 = calibrate_rate_matched_drive(sp_cut, n_iters=6)
    i5_m3, sp_eval_m3, rates_m3 = _run_sim(sp_cut, ext_m3, all_e_idx, seed, stim_spont)
    dec_m3 = decompose_6pair_phase_dipole(i5_m3, K_geoms["LSA_Pia"], idx_f_fine, FREQS_FINE, CHANNELS)
    sst_vip_m3 = compute_sst_vip_and_spike_phase_budget(sp_eval_m3, sp_cut, idx_f_fine, FREQS_FINE, dt_ms=DT_MS)
    del i5_m3, sp_eval_m3, sp_cut
    _JIT_SCAN_P1_CACHE.clear()
    jax.clear_caches()
    gc.collect()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "seed": seed,
        "provenance": prov,
        "counts": sp_base["counts"],
        "n_edges_baseline": sp_base["n_edges"],
        "max_kcl_err": max_kcl,
        "M0_Mouse_Passive": {
            "r_ab": float(m0_std["scores_exact"]["r_ab"]),
            "r_gm40": float(m0_std["scores_exact"]["r_gm40"]),
            "ssim_100": float(m0_std["scores_exact"]["ssim_100"]),
        },
        "M1_Mouse_Baseline": {
            "r_ab": float(m1_std["scores_exact"]["r_ab"]),
            "r_gm40": float(m1_std["scores_exact"]["r_gm40"]),
            "ssim_100": float(m1_std["scores_exact"]["ssim_100"]),
            "geometries": geom_m1,
            "spk_cos_theta": float(sst_vip_m1["theta"]["spk_cos_PV_SST"]),
            "spk_cos_ab": float(sst_vip_m1["ab"]["spk_cos_PV_SST"]),
            "sst_share_theta": float(sst_vip_m1["theta"]["rec_sst_power_share"]),
            "sst_share_ab": float(sst_vip_m1["ab"]["rec_sst_power_share"]),
            "theta_peak_db": float(osc_m1["sup_theta_peak_db"]),
            "rates": {k: float(v) for k, v in rates_m1.items()},
        },
        "M2_Mouse_Unrestricted": {
            "r_ab": float(m2_std["scores_exact"]["r_ab"]),
            "r_gm40": float(m2_std["scores_exact"]["r_gm40"]),
            "ssim_100": float(m2_std["scores_exact"]["ssim_100"]),
            "rates": {k: float(v) for k, v in rates_m2.items()},
        },
        "M3_Mouse_Cut_PV_SST": {
            "theta_pv_sst_frac": float(dec_m3["bands"]["theta"]["pair_frac"]["PV__SST_VIP"]),
            "ab_pv_sst_frac": float(dec_m3["bands"]["ab"]["pair_frac"]["PV__SST_VIP"]),
            "spk_cos_theta": float(sst_vip_m3["theta"]["spk_cos_PV_SST"]),
            "max_closure_rel_err": float(dec_m3["max_closure_rel_err"]),
            "rates": {k: float(v) for k, v in rates_m3.items()},
        },
        "elapsed_s": time.time() - t0,
        "peak_rss_mib": _peak_rss_mib(),
    }
    (CKPT_DIR / f"seed_{seed}.json").write_text(json.dumps(ckpt, indent=2) + "\n", encoding="utf-8")
    print(
        f"[LANSA-P19 s{seed}] M1 r_ab={ckpt['M1_Mouse_Baseline']['r_ab']:+.3f} "
        f"r_gm40={ckpt['M1_Mouse_Baseline']['r_gm40']:+.3f} ssim={ckpt['M1_Mouse_Baseline']['ssim_100']:+.3f} | "
        f"PV-SST(LSA_Pia) th={geom_m1['LSA_Pia']['theta_pv_sst_frac']:+.3f} ab={geom_m1['LSA_Pia']['ab_pv_sst_frac']:+.3f} | "
        f"M3_cut th={ckpt['M3_Mouse_Cut_PV_SST']['theta_pv_sst_frac']:+.3f} | rss={ckpt['peak_rss_mib']:.0f}MiB",
        flush=True,
    )


def _mean_ci(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    sem = sd / math.sqrt(arr.size) if arr.size > 1 else 0.0
    return {"mean": m, "sd": sd, "sem": sem, "ci95": [m - T_CRIT_DF4 * sem, m + T_CRIT_DF4 * sem], "values": [float(x) for x in vals]}


def _paired(a: list[float], b: list[float]) -> dict[str, Any]:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    sem = sd / math.sqrt(d.size)
    dz = m / sd if sd > 1e-12 else 0.0
    return {"mean_diff": m, "sem": sem, "ci95": [m - T_CRIT_DF4 * sem, m + T_CRIT_DF4 * sem], "dz": dz}


def _plot_p19(payload: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)

    # Panel A: Macaque Chen 2023 vs Mouse Allen V1 laminar composition
    ax = axes[0, 0]
    layers = ["Superficial\n(L2/3)", "Middle\n(L4)", "Deep\n(L5/6)"]
    mac_pct = [34.66, 40.38, 24.96]
    mou_pct = [28.28, 29.66, 42.06]
    x = np.arange(3)
    w = 0.35
    ax.bar(x - w / 2, mac_pct, w, label="Macaque V1 (Chen 2023, S/D=1.39×)", color="#4c78a8")
    ax.bar(x + w / 2, mou_pct, w, label="Mouse V1 (Allen/Billeh 2020, S/D=0.67×)", color="#e45756")
    ax.set_xticks(x)
    ax.set_xticklabels(layers, fontsize=9)
    ax.set_ylabel("Share of L2–L6 Neurons (%)")
    ax.set_title("A. Opposite Laminar Density Gradient: Macaque vs. Mouse V1")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Spectrolaminar correspondence (Macaque vs Mouse Baseline, Unrestricted, Passive)
    ax = axes[0, 1]
    metrics = ["r_ab", "r_gm40", "ssim_100"]
    mlbls = [r"$r_{\alpha\beta}$", r"$r_{\gamma 40}$", r"$\mathrm{SSIM}_{100}$"]
    mac_b = [payload["macaque_ref"][k]["mean"] for k in metrics]
    mac_e = [payload["macaque_ref"][k]["sem"] for k in metrics]
    mou_b = [payload["summary"]["M1_Mouse_Baseline"][k]["mean"] for k in metrics]
    mou_e = [payload["summary"]["M1_Mouse_Baseline"][k]["sem"] for k in metrics]
    mou_u = [payload["summary"]["M2_Mouse_Unrestricted"][k]["mean"] for k in metrics]
    mou_ue = [payload["summary"]["M2_Mouse_Unrestricted"][k]["sem"] for k in metrics]
    mou_p = [payload["summary"]["M0_Mouse_Passive"][k]["mean"] for k in metrics]
    mou_pe = [payload["summary"]["M0_Mouse_Passive"][k]["sem"] for k in metrics]
    x = np.arange(3)
    w = 0.20
    ax.bar(x - 1.5 * w, mac_b, w, yerr=mac_e, capsize=3, label="Macaque Baseline", color="#4c78a8")
    ax.bar(x - 0.5 * w, mou_b, w, yerr=mou_e, capsize=3, label="Mouse Baseline", color="#e45756")
    ax.bar(x + 0.5 * w, mou_u, w, yerr=mou_ue, capsize=3, label="Mouse Unrestricted", color="#f58518")
    ax.bar(x + 1.5 * w, mou_p, w, yerr=mou_pe, capsize=3, label="Mouse Passive (Self)", color="#999999")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=9.5)
    ax.set_ylabel("Template Correspondence (mean ± SEM, n=5)")
    ax.set_title("B. Spectrolaminar Correspondence (Finite LSA)")
    ax.legend(fontsize=8, frameon=False, loc="best")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Channel-4 PV-SST dipolar phase interference across geometries (Mouse vs Macaque)
    ax = axes[1, 0]
    glbls = ["LSA Pia", "LSA Unipolar", "Point Pia"]
    x = np.arange(3)
    w = 0.20
    m_th = [payload["summary"]["M1_Mouse_Baseline"]["geometries"][g]["theta_pv_sst_frac"]["mean"] for g in GEOMS]
    m_th_e = [payload["summary"]["M1_Mouse_Baseline"]["geometries"][g]["theta_pv_sst_frac"]["sem"] for g in GEOMS]
    m_ab = [payload["summary"]["M1_Mouse_Baseline"]["geometries"][g]["ab_pv_sst_frac"]["mean"] for g in GEOMS]
    m_ab_e = [payload["summary"]["M1_Mouse_Baseline"]["geometries"][g]["ab_pv_sst_frac"]["sem"] for g in GEOMS]
    c_th = [payload["macaque_p17b_ref"][g]["theta_pv_sst_frac"]["mean"] for g in GEOMS]
    c_ab = [payload["macaque_p17b_ref"][g]["ab_pv_sst_frac"]["mean"] for g in GEOMS]
    ax.bar(x - 1.5 * w, c_th, w, label="Macaque θ (4–8 Hz)", color="#4c78a8", alpha=0.75)
    ax.bar(x - 0.5 * w, m_th, w, yerr=m_th_e, capsize=3, label="Mouse θ (4–8 Hz)", color="#e45756")
    ax.bar(x + 0.5 * w, c_ab, w, label="Macaque α/β (10–30 Hz)", color="#1f4e79", alpha=0.75)
    ax.bar(x + 1.5 * w, m_ab, w, yerr=m_ab_e, capsize=3, label="Mouse α/β (10–30 Hz)", color="#9e2a2b")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(glbls, fontsize=9)
    ax.set_ylabel("PV–SST Cross-Power Fraction (Ch. 4)")
    ax.set_title("C. Geometry-Invariant PV–SST Phase-Dipole Law")
    ax.legend(fontsize=8, frameon=False, loc="best")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Causal PV<->SST ablation in Mouse vs Macaque
    ax = axes[1, 1]
    labels = ["Macaque\nBaseline", "Macaque\nCut PV↔SST", "Mouse\nBaseline", "Mouse\nCut PV↔SST"]
    vals = [
        payload["macaque_p17b_ref"]["LSA_Pia"]["theta_pv_sst_frac"]["mean"],
        payload["macaque_p17c_ref"]["cut_pv_sst_theta_frac"]["mean"],
        payload["summary"]["M1_Mouse_Baseline"]["geometries"]["LSA_Pia"]["theta_pv_sst_frac"]["mean"],
        payload["summary"]["M3_Mouse_Cut_PV_SST"]["theta_pv_sst_frac"]["mean"],
    ]
    errs = [
        payload["macaque_p17b_ref"]["LSA_Pia"]["theta_pv_sst_frac"]["sem"],
        payload["macaque_p17c_ref"]["cut_pv_sst_theta_frac"]["sem"],
        payload["summary"]["M1_Mouse_Baseline"]["geometries"]["LSA_Pia"]["theta_pv_sst_frac"]["sem"],
        payload["summary"]["M3_Mouse_Cut_PV_SST"]["theta_pv_sst_frac"]["sem"],
    ]
    ax.bar(np.arange(4), vals, width=0.55, yerr=errs, capsize=4, color=["#4c78a8", "#9ecae1", "#e45756", "#f4a582"])
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("LSA Pia PV–SST θ Cross-Power Fraction")
    ax.set_title("D. Causal PV↔SST Ablation Replication (n=5)")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight")
    plt.close(fig)


def aggregate_checkpoints(seeds: list[int]) -> dict[str, Any]:
    ckpts = [json.loads((CKPT_DIR / f"seed_{s}.json").read_text(encoding="utf-8")) for s in seeds]
    p16 = json.loads((ROOT / "results/lansa_divergence/lansa_p16_ih_resonance_v1.json").read_text(encoding="utf-8"))
    p17b = json.loads((ROOT / "results/lansa_divergence/lansa_p17b_phase_dipole_n5_v1.json").read_text(encoding="utf-8"))
    p17c = json.loads((ROOT / "results/lansa_divergence/lansa_p17c_causal_ablation_v1.json").read_text(encoding="utf-8"))

    mac_ref = {
        k: _mean_ci(p16["arm_summary"]["R0_Baseline"][k]["values"])
        for k in ("r_ab", "r_gm40", "ssim_100")
    }
    mac_p17b_ref = {}
    for g in GEOMS:
        mac_p17b_ref[g] = {
            "theta_pv_sst_frac": _mean_ci(p17b["summary"]["R0_Baseline"]["geometries"][g]["theta"]["pv_sst_pair_frac"]["values"]),
            "ab_pv_sst_frac": _mean_ci(p17b["summary"]["R0_Baseline"]["geometries"][g]["ab"]["pv_sst_pair_frac"]["values"]),
        }
    mac_p17c_ref = {
        "cut_pv_sst_theta_frac": _mean_ci(p17c["arm_summary"]["I2_No_SST_PV_Mutual"]["pv_sst_pair_frac_theta"]["values"]),
    }

    summary = {
        "M0_Mouse_Passive": {k: _mean_ci([c["M0_Mouse_Passive"][k] for c in ckpts]) for k in ("r_ab", "r_gm40", "ssim_100")},
        "M1_Mouse_Baseline": {
            **{k: _mean_ci([c["M1_Mouse_Baseline"][k] for c in ckpts]) for k in ("r_ab", "r_gm40", "ssim_100", "spk_cos_theta", "spk_cos_ab", "sst_share_theta", "sst_share_ab", "theta_peak_db")},
            "geometries": {
                g: {
                    k: _mean_ci([c["M1_Mouse_Baseline"]["geometries"][g][k] for c in ckpts])
                    for k in ("theta_pv_sst_frac", "ab_pv_sst_frac", "gamma_pv_sst_frac", "theta_cos_K")
                }
                for g in GEOMS
            },
        },
        "M2_Mouse_Unrestricted": {k: _mean_ci([c["M2_Mouse_Unrestricted"][k] for c in ckpts]) for k in ("r_ab", "r_gm40", "ssim_100")},
        "M3_Mouse_Cut_PV_SST": {k: _mean_ci([c["M3_Mouse_Cut_PV_SST"][k] for c in ckpts]) for k in ("theta_pv_sst_frac", "ab_pv_sst_frac", "spk_cos_theta")},
    }
    contrasts = {
        "Mouse_minus_Macaque_Baseline": {
            k: _paired(summary["M1_Mouse_Baseline"][k]["values"], mac_ref[k]["values"])
            for k in ("r_ab", "r_gm40", "ssim_100")
        },
        "Mouse_CutPVSST_minus_Baseline": {
            "theta_pv_sst_frac": _paired(
                summary["M3_Mouse_Cut_PV_SST"]["theta_pv_sst_frac"]["values"],
                summary["M1_Mouse_Baseline"]["geometries"]["LSA_Pia"]["theta_pv_sst_frac"]["values"],
            ),
            "spk_cos_theta": _paired(
                summary["M3_Mouse_Cut_PV_SST"]["spk_cos_theta"]["values"],
                summary["M1_Mouse_Baseline"]["spk_cos_theta"]["values"],
            ),
        },
    }
    payload = {
        "study": "LANSA-P19-Mouse-Allen-V1-Comparison",
        "seeds": seeds,
        "mouse_source": "docs/laminar_motif/data/allen_v1_blocks.json (Billeh et al. 2020, sha bd25da66)",
        "mouse_counts": ckpts[0]["counts"],
        "provenance": ckpts[0]["provenance"],
        "max_kcl_err": max(c["max_kcl_err"] for c in ckpts),
        "max_closure_err": max(
            max(c["M1_Mouse_Baseline"]["geometries"][g]["max_closure_rel_err"] for g in GEOMS)
            for c in ckpts
        ),
        "max_peak_rss_mib": max(c["peak_rss_mib"] for c in ckpts),
        "macaque_ref": mac_ref,
        "macaque_p17b_ref": mac_p17b_ref,
        "macaque_p17c_ref": mac_p17c_ref,
        "summary": summary,
        "contrasts": contrasts,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _plot_p19(payload)
    print(
        f"[LANSA-P19] DONE | Mouse M1 r_ab={summary['M1_Mouse_Baseline']['r_ab']['mean']:+.3f} "
        f"r_gm40={summary['M1_Mouse_Baseline']['r_gm40']['mean']:+.3f} ssim={summary['M1_Mouse_Baseline']['ssim_100']['mean']:+.3f} | "
        f"Delta(Mouse-Macaque) r_gm40={contrasts['Mouse_minus_Macaque_Baseline']['r_gm40']['mean_diff']:+.3f} "
        f"ssim={contrasts['Mouse_minus_Macaque_Baseline']['ssim_100']['mean_diff']:+.3f} | "
        f"PV-SST(LSA_Pia) th={summary['M1_Mouse_Baseline']['geometries']['LSA_Pia']['theta_pv_sst_frac']['mean']:+.3f} "
        f"ab={summary['M1_Mouse_Baseline']['geometries']['LSA_Pia']['ab_pv_sst_frac']['mean']:+.3f} | "
        f"Cut_PV_SST d_th={contrasts['Mouse_CutPVSST_minus_Baseline']['theta_pv_sst_frac']['mean_diff']:+.3f}",
        flush=True,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.seed is not None:
        run_single_seed(args.seed, allow_cpu=args.allow_cpu)
        return
    for s in SEEDS_N5:
        if not args.force and (CKPT_DIR / f"seed_{s}.json").exists():
            print(f"[LANSA-P19] Using cached checkpoint for seed {s}", flush=True)
            continue
        cmd = [sys.executable, "-u", str(GPU_QUEUE_WRAPPER), sys.executable, "-u", str(__file__), "--seed", str(s)]
        if args.allow_cpu:
            cmd.append("--allow-cpu")
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"LANSA-P19 seed {s} failed with rc={res.returncode}")
    aggregate_checkpoints(SEEDS_N5)


if __name__ == "__main__":
    main()
