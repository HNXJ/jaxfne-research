#!/usr/bin/env python3
"""LANSA P2: Full Herrera Fig. 1-5 Experimental Battery on U4_LaminarSeparated_Macaque.

Pre-sealed specification: docs/programme/SPEC_P2_HERRERA_AND_MULTIAREA_GLO_2026-12-14.md
Outputs: results/lansa_divergence/lansa_p2_herrera_full_battery_v1.json

23 experimental conditions across 4 batteries (n=5 seeds [0..4]):
  - Battery 1 (Fig. 1 & 2, 4 conditions): Stimulus invariance (grating 0/45, natural scene, natural movie)
  - Battery 2 (Fig. 3, 6 conditions): Interneuron silencing (all PV/SST/VIP, S/M/D PV)
  - Battery 3 (Fig. 4, 10 conditions): Layer silencing, isolated layers, L4 fractional PV (25/50/75/100%)
  - Battery 4 (Fig. 5, 3 conditions): Isolated L4 <- L5/6 parameter swaps (tau_PV, M->M exc, both)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any

import jax
import numpy as np
from scipy import signal

ROOT = pathlib.Path(__file__).resolve().parents[1]
JAXFNE_REPO = pathlib.Path("/mnt/d/repos/jaxfne")
for _p in (str(ROOT), str(ROOT / "scripts"), str(JAXFNE_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jaxfne  # noqa: E402
from diagnose_phase7_negative_dprime import _build_tuned_w_tc  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.visual import build_lgn_filter_bank, generate_lgn_rates  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
    _mean_sem,
)
from run_lansa_herrera_phase6_kinetics_and_joint_lfp import _with_5th_ext_slot  # noqa: E402
from run_lansa_herrera_phase7_fable_p0_controls import (  # noqa: E402
    _e_layer_masks,
    _layer_band_powers,
    _null_surrogates_for_spikes,
)
from run_lansa_p1_unified_circuit_and_ephaptic import (  # noqa: E402
    _calibrate_8slot,
    _evaluate_4comp_lfp_forward,
    _score_lfp_full_with_proto,
    _simulate_cached_p1,
    _split_5comp_to_4comp,
)
from run_lansa_p1b_lfp_dipole_resolution import (  # noqa: E402
    _apply_ref_mode,
    _build_12ch_cable_operator_rm,
    _build_u4_laminar_separated,
)
from run_lansa_realizability_audit_and_spiking_transfer import FREQS, _pearson  # noqa: E402

SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P2_HERRERA_AND_MULTIAREA_GLO_2026-12-14.md"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p2_herrera_full_battery_v1.json"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_natural_stimulus_drive(bank: Any, W_tc: np.ndarray, *, duration_ms: float, mode: str, seed: int) -> np.ndarray:
    """Build 1/f natural scene (with slow fixational drift) or 1/f dynamic natural movie LGN drive."""
    rng = np.random.default_rng(int(seed))
    n_t = int(round(duration_ms / bank.dt_ms))
    t_s = np.arange(n_t, dtype=np.float64) * (bank.dt_ms * 1e-3)
    gx, gy = bank.grid_x_deg, bank.grid_y_deg
    frames = np.zeros((n_t, gx.size), dtype=np.float64)

    # 12 spatial 1/f modes
    for _ in range(12):
        sf = rng.uniform(0.02, 0.12)
        th = rng.uniform(0.0, 2.0 * math.pi)
        kx, ky = 2.0 * math.pi * sf * math.cos(th), 2.0 * math.pi * sf * math.sin(th)
        amp = 1.0 / max(sf, 0.02)
        ph0 = rng.uniform(0.0, 2.0 * math.pi)
        if mode == "natural_scene_static":
            drift = 0.25 * np.sin(2.0 * math.pi * 0.5 * t_s + ph0)
            frames += amp * np.cos(kx * gx[None, :] + ky * gy[None, :] + ph0 + drift[:, None])
        elif mode == "natural_movie_dynamic":
            tf = rng.uniform(1.0, 10.0)
            amp_t = amp / math.sqrt(tf)
            frames += amp_t * np.cos(kx * gx[None, :] + ky * gy[None, :] - 2.0 * math.pi * tf * t_s[:, None] + ph0)
        else:
            raise ValueError(mode)

    frames = 0.8 * frames / max(float(np.std(frames)), 1e-12)
    lgn_rates = generate_lgn_rates(bank, frames)
    return ((lgn_rates - bank.r_base_hz) @ W_tc).astype(np.float32)


def _apply_silencing(sp_base: dict[str, Any], lam_base: np.ndarray, sil_indices: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Return modified spec, lam_vec, and I_ext_pA clamping silenced neurons to 0 Hz and zeroing outgoing edges."""
    sp = copy.deepcopy(sp_base)
    lam = lam_base.copy()
    I_ext = np.zeros(sp["n_total"], dtype=np.float32)
    if sil_indices.size > 0:
        sil_mask = np.zeros(sp["n_total"], dtype=bool)
        sil_mask[sil_indices] = True
        lam[sil_mask] = 0.0
        I_ext[sil_mask] = -400.0
        pre_sil = sil_mask[sp["edge_pre"]]
        w = sp["edge_weight_nS"].copy()
        w[pre_sil] = 0.0
        sp["edge_weight_nS"] = w
    return sp, lam, I_ext


def _pop_rates_and_psds(sp_eval: np.ndarray, sp: dict[str, Any], dt_ms: float) -> dict[str, Any]:
    eval_s = sp_eval.shape[0] * (dt_ms * 1e-3)
    steps_per_ms = int(round(1.0 / dt_ms))
    n_ms = (sp_eval.shape[0] // steps_per_ms) * steps_per_ms
    sp_1ms = sp_eval[:n_ms].reshape(-1, steps_per_ms, sp["n_total"]).sum(axis=1)  # [T_ms, N]

    rates: dict[str, float] = {}
    layer_psds: dict[str, np.ndarray] = {}
    freqs_psd = None
    for lay in em.LAYERS:
        for ct in ("E", "PV", "SST", "VIP"):
            sl = sp["pop_slices"][f"{lay}_{ct}"]
            rates[f"{lay}_{ct}"] = float(np.mean(np.sum(sp_eval[:, sl], axis=0)) / eval_s)
        sl_e = sp["pop_slices"][f"{lay}_E"]
        sig = np.mean(sp_1ms[:, sl_e], axis=1) * 1000.0
        sig = sig - np.mean(sig)
        f_w, p_w = signal.welch(sig, fs=1000.0, nperseg=min(1024, sig.size), noverlap=512)
        freqs_psd = f_w
        layer_psds[lay] = p_w

    f_mask = (freqs_psd >= 4.0) & (freqs_psd <= 100.0)
    f_sub = freqs_psd[f_mask]
    ab_m = (f_sub >= 10.0) & (f_sub <= 30.0)
    gm_m = (f_sub >= 40.0) & (f_sub <= 100.0)

    psds_4_100 = np.stack([layer_psds[lay][f_mask] for lay in em.LAYERS], axis=0)  # [3, F]
    sl_spiking = psds_4_100 / np.maximum(np.max(psds_4_100, axis=0, keepdims=True), 1e-30)

    ab_pow = {lay: float(np.mean(psds_4_100[i, ab_m])) for i, lay in enumerate(em.LAYERS)}
    gm_pow = {lay: float(np.mean(psds_4_100[i, gm_m])) for i, lay in enumerate(em.LAYERS)}
    pk_ab = {lay: float(f_sub[ab_m][int(np.argmax(psds_4_100[i, ab_m]))]) for i, lay in enumerate(em.LAYERS)}
    pk_gm = {lay: float(f_sub[gm_m][int(np.argmax(psds_4_100[i, gm_m]))]) for i, lay in enumerate(em.LAYERS)}

    return {
        "rates_hz": rates,
        "freqs_4_100hz": f_sub.tolist(),
        "psds_4_100hz": {lay: psds_4_100[i].tolist() for i, lay in enumerate(em.LAYERS)},
        "sl_spiking_map": sl_spiking.tolist(),
        "ab_pow": ab_pow,
        "gm_pow": gm_pow,
        "peak_ab_hz": pk_ab,
        "peak_gm_hz": pk_gm,
    }


def _extract_1s_raster(spikes_eval: np.ndarray, sp: dict[str, Any], dt_ms: float) -> dict[str, Any]:
    """Extract compact 1-second (1000 ms) spike raster across 120 sampled neurons (40/layer)."""
    steps_per_ms = int(round(1.0 / dt_ms))
    start_step = int(round(500.0 / dt_ms))
    end_step = start_step + 1000 * steps_per_ms
    sp_1ms = spikes_eval[start_step:end_step].reshape(1000, steps_per_ms, sp["n_total"]).sum(axis=1) > 0
    sel_idx, sel_labels = [], []
    for lay in em.LAYERS:
        for ct, n_take in (("E", 25), ("PV", 6), ("SST", 5), ("VIP", 4)):
            sl = sp["pop_slices"][f"{lay}_{ct}"]
            take = min(n_take, sl.stop - sl.start)
            sel_idx.extend(range(sl.start, sl.start + take))
            sel_labels.extend([f"{lay}_{ct}"] * take)
    sub = sp_1ms[:, sel_idx]
    t_idx, n_idx = np.nonzero(sub)
    return {"n_neurons": len(sel_idx), "labels": sel_labels, "t_ms": t_idx.tolist(), "neuron_row": n_idx.tolist()}


def _run_condition(
    cname: str,
    sp: dict[str, Any],
    lam_vec: np.ndarray,
    I_ext: np.ndarray,
    stims: list[np.ndarray],
    seeds: list[int],
    op_bank: dict[str, np.ndarray],
    *,
    sil_indices: np.ndarray | None = None,
    compute_lfp: bool = True,
    save_raster: bool = False,
) -> dict[str, Any]:
    dt_ms = 0.2
    duration_ms = 4000.0
    discard_ms = 500.0
    n_steps = int(round(duration_ms / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])
    em_masks = _e_layer_masks(sp)
    eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)
    f_mask_100 = (FREQS >= 4.0) & (FREQS <= 100.0)

    per_seed = []
    raster_s0 = None
    for idx, s in enumerate(seeds):
        sim = _simulate_cached_p1(
            sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
            edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
            I_ext_pA=I_ext, ext_targets=sp["ext_targets"], ext_lambda=lam_vec,
            ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
            key=jax.random.PRNGKey(78000 + s), sample_e_idx=sample_e_idx,
            R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"],
            alpha_eph=1.0, q_replay=None, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=stims[idx],
        )
        sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
        if sil_indices is not None and sil_indices.size > 0:
            sil_r = float(np.mean(np.sum(sp_eval[:, sil_indices], axis=0)) / 3.5)
            if sil_r > 0.01:
                raise RuntimeError(f"STOP rule: silenced population in {cname} fired at {sil_r:.4f} Hz")
        if save_raster and idx == 0:
            raster_s0 = _extract_1s_raster(sp_eval, sp, dt_ms)

        pop = _pop_rates_and_psds(sp_eval, sp, dt_ms)
        mean_e = float(np.mean([pop["rates_hz"][f"{lay}_E"] for lay in em.LAYERS]))
        if not np.isfinite(mean_e) or mean_e >= 200.0:
            raise RuntimeError(f"STOP rule on {cname}: mean_e={mean_e}")

        bp = _layer_band_powers(sp_eval, sp, dt_ms=dt_ms)
        surr = _null_surrogates_for_spikes(bp["sp_b"], bp["layer_idx"], bp["ab_S_M_D"], bp["gm_S_M_D"], n_surr=20, jitter_ms=25.0, seed=82000 + s)

        lfp_res_seed: dict[str, Any] = {}
        if compute_lfp:
            for ft_val in (0.20, 0.50, 0.80):
                fk = f"ft_{ft_val:.2f}"
                lfp_res_seed[fk] = {}
                i4 = _split_5comp_to_4comp(sim["I_5comp_1ms"], f_tuft_ext=ft_val)
                for rmode, K_op in op_bank.items():
                    lf = _evaluate_4comp_lfp_forward(i4, K_op, 50, discard_ms=int(discard_ms))
                    sc = _score_lfp_full_with_proto(lf["P_endog"])
                    lfp_res_seed[fk][rmode] = {
                        "r_ab": float(sc["r_ab"]), "r_gm40": float(sc["r_gm40"]), "ssim": float(sc["sl_map_ssim_vs_proto"]),
                    }
                    if idx == 0 and ft_val == 0.80 and rmode == "pia_m0.50":
                        P_sub = np.maximum(lf["P_endog"][:, f_mask_100], 0.0)
                        lfp_res_seed["_sl_map_pia_ft80"] = (P_sub / np.maximum(np.max(P_sub, axis=0, keepdims=True), 1e-30)).tolist()

        per_seed.append({"seed": s, "mean_E_rate_hz": mean_e, **pop, **surr, "lfp": lfp_res_seed})

    summary = {
        "mean_E_rate_hz": _mean_sem([r["mean_E_rate_hz"] for r in per_seed]),
        "crossover_poisson": _mean_sem([r["band_specificity_crossover_poisson"] for r in per_seed]),
        "rates_hz": {k: _mean_sem([r["rates_hz"][k] for r in per_seed]) for k in per_seed[0]["rates_hz"]},
        "ab_pow": {lay: _mean_sem([r["ab_pow"][lay] for r in per_seed]) for lay in em.LAYERS},
        "gm_pow": {lay: _mean_sem([r["gm_pow"][lay] for r in per_seed]) for lay in em.LAYERS},
        "peak_ab_hz": {lay: _mean_sem([r["peak_ab_hz"][lay] for r in per_seed]) for lay in em.LAYERS},
        "peak_gm_hz": {lay: _mean_sem([r["peak_gm_hz"][lay] for r in per_seed]) for lay in em.LAYERS},
        "sl_spiking_map_mean": np.mean(np.stack([np.asarray(r["sl_spiking_map"]) for r in per_seed], axis=0), axis=0).tolist(),
        "psds_4_100hz_mean": {
            lay: np.mean(np.stack([np.asarray(r["psds_4_100hz"][lay]) for r in per_seed], axis=0), axis=0).tolist()
            for lay in em.LAYERS
        },
        "freqs_4_100hz": per_seed[0]["freqs_4_100hz"],
    }
    if compute_lfp:
        lfp_sum: dict[str, Any] = {}
        for fk in ("ft_0.20", "ft_0.50", "ft_0.80"):
            lfp_sum[fk] = {}
            for rmode in op_bank:
                lfp_sum[fk][rmode] = {
                    mk: _mean_sem([r["lfp"][fk][rmode][mk] for r in per_seed])
                    for mk in ("r_ab", "r_gm40", "ssim")
                }
        summary["lfp_summary"] = lfp_sum
        if "_sl_map_pia_ft80" in per_seed[0]["lfp"]:
            summary["lfp_sl_map_pia_ft80_seed0"] = per_seed[0]["lfp"].pop("_sl_map_pia_ft80")
    if raster_s0 is not None:
        summary["raster_1s_seed0"] = raster_s0
    print(
        f"  [P2 LANSA] {cname}: E={summary['mean_E_rate_hz']['mean']:.2f}Hz, xover={summary['crossover_poisson']['mean']:+.3f}, "
        f"M_gm={summary['gm_pow']['M']['mean']:.3f}, D_ab={summary['ab_pow']['D']['mean']:.3f}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="LANSA P2: Full Herrera Fig. 1-5 Experimental Battery")
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed smoke check without writing OUT_JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = [0] if args.smoke else list(range(5))
    print(f"[P2 LANSA] JAX backend: {jax.default_backend()}, n={len(seeds)} seeds", flush=True)

    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)
    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3 = _with_5th_ext_slot(_assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True), tau_ext_ms=2.0)
    sp_u4 = _build_u4_laminar_separated(spec_h3)
    lam_pop = _calibrate_8slot(sp_u4, alpha_eph=1.0)
    lam_vec = np.zeros(sp_u4["n_total"], dtype=np.float64)
    for pn, sl in sp_u4["pop_slices"].items():
        lam_vec[sl] = float(lam_pop[pn]) * (0.2 / 1000.0)
    I_ext0 = np.zeros(sp_u4["n_total"], dtype=np.float32)

    n_e_counts = {lay: float(spec_h3["pop_slices"][f"{lay}_E"].stop - spec_h3["pop_slices"][f"{lay}_E"].start) for lay in ("S", "M", "D")}
    mean_ne = float(np.mean(list(n_e_counts.values())))
    chen_w = {lay: n_e_counts[lay] / mean_ne for lay in ("S", "M", "D")}
    K_ih, K_gt_ih, kcl_ih = _build_12ch_cable_operator_rm(rm_by_layer={"S": 10.0, "M": 10.0, "D": 5.0}, layer_weights=chen_w)
    print(f"[P2 LANSA] Kirchhoff max err (in vivo Ih): {kcl_ih:.2e}", flush=True)
    op_bank = {
        "unipolar": _apply_ref_mode(K_ih, "unipolar", K_gt_ih),
        "guide_tube_m0.80": _apply_ref_mode(K_ih, "guide_tube_m0.80", K_gt_ih),
        "pia_m0.50": _apply_ref_mode(K_ih, "pia_m0.50", K_gt_ih),
    }

    W_tc = _build_tuned_w_tc(bank, spec_h3)
    stims_g0 = [_build_lgn_cortical_drive(bank, spec_h3, duration_ms=4000.0, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=2000 + s)[0] for s in seeds]
    stims_g45 = [_build_lgn_cortical_drive(bank, spec_h3, duration_ms=4000.0, theta_deg=45.0, contrast=0.8, tf_hz=2.0, seed=2100 + s)[0] for s in seeds]
    stims_nat_sc = [_build_natural_stimulus_drive(bank, W_tc, duration_ms=4000.0, mode="natural_scene_static", seed=2200 + s) for s in seeds]
    stims_nat_mv = [_build_natural_stimulus_drive(bank, W_tc, duration_ms=4000.0, mode="natural_movie_dynamic", seed=2300 + s) for s in seeds]

    # Battery 1: Herrera Fig. 1 & 2 (Stimulus invariance)
    b1: dict[str, Any] = {}
    for nm, st_list in (("grating_0deg", stims_g0), ("grating_45deg", stims_g45), ("natural_scene_static", stims_nat_sc), ("natural_movie_dynamic", stims_nat_mv)):
        b1[nm] = _run_condition(nm, sp_u4, lam_vec, I_ext0, st_list, seeds, op_bank, compute_lfp=True, save_raster=True)
    g0_map = np.asarray(b1["grating_0deg"]["sl_spiking_map_mean"]).ravel()
    b1_inv = {nm: _pearson(g0_map, np.asarray(b1[nm]["sl_spiking_map_mean"]).ravel()) for nm in b1}

    def _sl_idx(*keys: str) -> np.ndarray:
        return np.concatenate([np.arange(sp_u4["pop_slices"][k].start, sp_u4["pop_slices"][k].stop, dtype=np.int64) for k in keys])

    # Battery 2: Herrera Fig. 3 (Interneuron silencing)
    b2: dict[str, Any] = {}
    b2_specs = {
        "silence_all_PV": _sl_idx("S_PV", "M_PV", "D_PV"),
        "silence_all_SST": _sl_idx("S_SST", "M_SST", "D_SST"),
        "silence_all_VIP": _sl_idx("S_VIP", "M_VIP", "D_VIP"),
        "silence_S_PV": _sl_idx("S_PV"),
        "silence_M_PV": _sl_idx("M_PV"),
        "silence_D_PV": _sl_idx("D_PV"),
    }
    for nm, sidx in b2_specs.items():
        sp_p, lv_p, ie_p = _apply_silencing(sp_u4, lam_vec, sidx)
        b2[nm] = _run_condition(nm, sp_p, lv_p, ie_p, stims_g0, seeds, op_bank, sil_indices=sidx, compute_lfp=True)

    # Battery 3: Herrera Fig. 4 (Layer silencing, isolated layers, L4 fractional PV)
    b3: dict[str, Any] = {}
    lay_idx = {lay: _sl_idx(f"{lay}_E", f"{lay}_PV", f"{lay}_SST", f"{lay}_VIP") for lay in em.LAYERS}
    b3_specs = {
        "silence_S_all": lay_idx["S"],
        "silence_M_all": lay_idx["M"],
        "silence_D_all": lay_idx["D"],
        "isolate_S_only": np.concatenate([lay_idx["M"], lay_idx["D"]]),
        "isolate_M_only": np.concatenate([lay_idx["S"], lay_idx["D"]]),
        "isolate_D_only": np.concatenate([lay_idx["S"], lay_idx["M"]]),
    }
    m_pv_all = _sl_idx("M_PV")
    for pct in (25, 50, 75, 100):
        n_take = int(round(m_pv_all.size * (pct / 100.0)))
        b3_specs[f"M_PV_silence_{pct}pct"] = m_pv_all[:n_take]
    for nm, sidx in b3_specs.items():
        sp_p, lv_p, ie_p = _apply_silencing(sp_u4, lam_vec, sidx)
        b3[nm] = _run_condition(nm, sp_p, lv_p, ie_p, stims_g0, seeds, op_bank, sil_indices=sidx, compute_lfp=False)

    # Battery 4: Herrera Fig. 5 (Isolated M <- D parameter swaps)
    b4: dict[str, Any] = {}
    iso_m_sil = b3_specs["isolate_M_only"]
    sp_iso_m, lv_iso_m, ie_iso_m = _apply_silencing(sp_u4, lam_vec, iso_m_sil)
    pre_lay = np.asarray([sp_u4["neuron_layer"][i] for i in sp_u4["edge_pre"]])
    post_lay = np.asarray([sp_u4["neuron_layer"][i] for i in sp_u4["edge_post"]])
    rec = sp_u4["edge_receptor"]
    is_exc = (rec == 0) | (rec == 5) | (rec == 7)
    is_mm_exc = is_exc & (pre_lay == "M") & (post_lay == "M")

    # 4a: swap M PV tau (4.0 -> 8.0 ms, i.e., route M_PV->M onto slot 4 = D_PV tau 8 ms)
    sp_tau = copy.deepcopy(sp_iso_m)
    m_pv_edges = np.isin(sp_tau["edge_pre"], m_pv_all)
    sp_tau["edge_receptor"][m_pv_edges & (sp_tau["edge_receptor"] == 1)] = 4
    b4["swap_M_with_D_tau_PV"] = _run_condition("swap_M_with_D_tau_PV", sp_tau, lv_iso_m, ie_iso_m, stims_g0, seeds, op_bank, sil_indices=iso_m_sil, compute_lfp=False)

    # 4b: swap M->M exc weight (1.5x -> 3.0x, i.e., * 2.0)
    sp_wt = copy.deepcopy(sp_iso_m)
    sp_wt["edge_weight_nS"][is_mm_exc] *= 2.0
    b4["swap_M_with_D_rec_weight"] = _run_condition("swap_M_with_D_rec_weight", sp_wt, lv_iso_m, ie_iso_m, stims_g0, seeds, op_bank, sil_indices=iso_m_sil, compute_lfp=False)

    # 4c: swap both
    sp_both = copy.deepcopy(sp_tau)
    sp_both["edge_weight_nS"][is_mm_exc] *= 2.0
    b4["swap_M_with_D_both"] = _run_condition("swap_M_with_D_both", sp_both, lv_iso_m, ie_iso_m, stims_g0, seeds, op_bank, sil_indices=iso_m_sil, compute_lfp=False)

    if args.smoke:
        print(f"[P2 LANSA] Smoke PASS in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).")
        return

    out = {
        "schema_version": "lansa_p2_herrera_full_battery_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "runtime_s": float(time.perf_counter() - t0),
        "kirchhoff_max_err_in_vivo_Ih": float(kcl_ih),
        "battery1_fig1_fig2_stimuli": b1,
        "battery1_sl_map_corr_vs_grating0": b1_inv,
        "battery2_fig3_interneuron_silencing": b2,
        "battery3_fig4_layer_and_fractional_pv": b3,
        "battery4_fig5_isolated_m_to_d_swaps": b4,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[P2 LANSA] Complete in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
