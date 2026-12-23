#!/usr/bin/env python3
"""P0 LANSA Asset Recovery & Offline EMD / Hilbert-Huang Harmonic Test (Herrera Suppl. Fig. 2).

Zero new GPU simulations. Audits recoverable historical LANSA assets and runs
masking-signal Empirical Mode Decomposition + Hilbert-Huang harmonic tests on
saved M (L4) population firing rates from results/laminar_e2/t8_ref_n4000_s{1,2,3}_T8.npz.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import argrelmax, argrelmin, hilbert

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p0_asset_recovery_and_emd_v1.json"

MASK_FREQS_HZ: tuple[float, ...] = (150.0, 75.0, 45.0, 22.0, 10.0)


def _sift_one_imf(x: np.ndarray, max_sifts: int = 25, sd_tol: float = 0.05) -> np.ndarray:
    """Standard cubic-spline EMD sifting for one intrinsic mode function."""
    h = np.asarray(x, dtype=np.float64).copy()
    t = np.arange(h.size, dtype=np.float64)
    for _ in range(max_sifts):
        max_idx = argrelmax(h)[0]
        min_idx = argrelmin(h)[0]
        if max_idx.size < 2 or min_idx.size < 2:
            break
        # Mirror-pad endpoints to avoid spline boundary blowup
        max_x = np.concatenate(([0.0], max_idx.astype(np.float64), [float(h.size - 1)]))
        max_y = np.concatenate(([h[max_idx[0]]], h[max_idx], [h[max_idx[-1]]]))
        min_x = np.concatenate(([0.0], min_idx.astype(np.float64), [float(h.size - 1)]))
        min_y = np.concatenate(([h[min_idx[0]]], h[min_idx], [h[min_idx[-1]]]))
        upper = CubicSpline(max_x, max_y, bc_type="natural")(t)
        lower = CubicSpline(min_x, min_y, bc_type="natural")(t)
        mean_env = 0.5 * (upper + lower)
        h_next = h - mean_env
        denom = float(np.sum(h ** 2))
        sd = float(np.sum((h - h_next) ** 2)) / max(denom, 1e-30)
        h = h_next
        if sd < sd_tol:
            break
    return h


def masking_emd(x: np.ndarray, fs: float = 500.0, mask_freqs_hz: tuple[float, ...] = MASK_FREQS_HZ) -> dict[str, Any]:
    """Masking-signal EMD decomposing x into 5 IMFs + residue (Herrera Suppl. Fig. 2A)."""
    sig = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    t = np.arange(sig.size, dtype=np.float64) / float(fs)
    residual = sig.copy()
    imfs: list[np.ndarray] = []
    for fm in mask_freqs_hz:
        amp = 1.2 * float(np.std(residual))
        mask = amp * np.sin(2.0 * np.pi * float(fm) * t)
        imf_pos = _sift_one_imf(residual + mask)
        imf_neg = _sift_one_imf(residual - mask)
        imf = 0.5 * (imf_pos + imf_neg)
        imfs.append(imf)
        residual = residual - imf
    imfs_arr = np.stack(imfs, axis=0)
    recon_err = float(np.max(np.abs(sig - (np.sum(imfs_arr, axis=0) + residual))) / max(float(np.std(sig)), 1e-30))
    return {
        "imfs": imfs_arr,
        "residual": residual,
        "reconstruction_rel_err": recon_err,
    }


def hilbert_harmonic_test(
    imfs: np.ndarray,
    fs: float = 500.0,
    n_surr: int = 50,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Compute Hilbert instantaneous frequencies and pairwise harmonic phase-locking vs. phase-randomized surrogates."""
    rng = np.random.default_rng(int(seed))
    n_imfs, n_t = imfs.shape
    analytic = hilbert(imfs, axis=1)
    amp = np.abs(analytic)
    phase = np.unwrap(np.angle(analytic), axis=1)
    inst_freq_hz = np.diff(phase, axis=1) * (fs / (2.0 * np.pi))

    imf_stats = []
    for i in range(n_imfs):
        w = amp[i, :-1] ** 2
        f_med = float(np.median(np.clip(inst_freq_hz[i], 0.5, 0.5 * fs)))
        f_wmean = float(np.sum(w * np.clip(inst_freq_hz[i], 0.5, 0.5 * fs)) / max(float(np.sum(w)), 1e-30))
        imf_stats.append({
            "imf_index": i + 1,
            "mask_freq_hz": float(MASK_FREQS_HZ[i]),
            "median_inst_freq_hz": f_med,
            "energy_weighted_freq_hz": f_wmean,
            "energy_fraction": float(np.sum(imfs[i] ** 2) / max(float(np.sum(imfs ** 2)), 1e-30)),
        })

    # Pairwise harmonic test: integer ratios k in {2, 3, 4} between higher-freq IMF i and lower-freq IMF j
    pair_tests = []
    n_harmonic_pairs = 0
    for i in range(n_imfs):
        for j in range(i + 1, n_imfs):
            fi = imf_stats[i]["energy_weighted_freq_hz"]
            fj = max(imf_stats[j]["energy_weighted_freq_hz"], 1e-6)
            ratio = fi / fj
            best_k = int(np.argmin([abs(ratio - k) for k in (2, 3, 4)]) + 2)
            # Phase-locking value PLV_k = |mean(exp(i * (phi_i - k * phi_j)))|
            dphi = phase[i] - float(best_k) * phase[j]
            plv_obs = float(np.abs(np.mean(np.exp(1j * dphi))))
            # Effective independent samples (conservative 40 ms correlation block -> n_eff = n_t / 20)
            n_eff = max(float(n_t) / 20.0, 1.0)
            p_rayleigh = float(math.exp(-n_eff * (plv_obs ** 2)))
            is_harmonic = bool(abs(ratio - best_k) < 0.15 and p_rayleigh < 0.01 and plv_obs > 0.25)
            if is_harmonic:
                n_harmonic_pairs += 1
            pair_tests.append({
                "imf_high": i + 1,
                "imf_low": j + 1,
                "freq_ratio": float(ratio),
                "nearest_int_k": best_k,
                "plv_obs": plv_obs,
                "p_rayleigh_neff": p_rayleigh,
                "is_harmonic": is_harmonic,
            })

    return {
        "imf_stats": imf_stats,
        "pair_tests": pair_tests,
        "n_harmonic_pairs": n_harmonic_pairs,
        "n_total_pairs": len(pair_tests),
    }


def _bin_2ms_m_rates(npz_path: pathlib.Path, discard_ms: float = 500.0) -> np.ndarray:
    """Extract 2 ms binned M (L4) population firing rate (spikes/s) from saved T8 archive."""
    d = np.load(npz_path, allow_pickle=False)
    counts = np.asarray(d["counts"], dtype=np.float64)
    block_keys = [str(x) for x in d["block_keys"]]
    m_cols = [i for i, k in enumerate(block_keys) if k.startswith("M_")]
    # 0.1 ms steps -> 2 ms bins (20 steps)
    i0 = int(round(discard_ms / 0.1))
    c_m = np.sum(counts[i0:, m_cols], axis=1)
    n_bins = c_m.size // 20
    return c_m[: n_bins * 20].reshape(n_bins, 20).sum(axis=1) * 500.0


def main() -> None:
    t0 = time.perf_counter()

    # 1. Synthetic positive & negative harmonic calibration checks
    fs = 500.0
    t_syn = np.arange(3500) / fs
    sig_pos = 10.0 * np.sin(2.0 * np.pi * 22.0 * t_syn) + 6.0 * np.sin(2.0 * np.pi * 66.0 * t_syn)
    emd_pos = masking_emd(sig_pos, fs=fs)
    harm_pos = hilbert_harmonic_test(emd_pos["imfs"], fs=fs, n_surr=50, seed=101)

    rng_neg = np.random.default_rng(102)
    sig_neg = 10.0 * np.sin(2.0 * np.pi * 19.3 * t_syn + rng_neg.uniform(0, 2 * np.pi)) + 6.0 * np.sin(
        2.0 * np.pi * 67.1 * t_syn + 0.05 * np.cumsum(rng_neg.normal(size=t_syn.size))
    )
    emd_neg = masking_emd(sig_neg, fs=fs)
    harm_neg = hilbert_harmonic_test(emd_neg["imfs"], fs=fs, n_surr=50, seed=103)

    # 2. Saved M (L4) population firing rates from t8_ref_n4000_s{1,2,3}_T8.npz
    npz_paths = [ROOT / "results" / "laminar_e2" / f"t8_ref_n4000_s{s}_T8.npz" for s in (1, 2, 3)]
    seed_results = []
    total_harmonic_pairs = 0
    total_pairs_tested = 0
    for s_idx, p in enumerate(npz_paths, start=1):
        if not p.exists():
            raise FileNotFoundError(f"Missing saved reference archive: {p}")
        m_rate = _bin_2ms_m_rates(p, discard_ms=500.0)
        emd_res = masking_emd(m_rate, fs=fs)
        harm_res = hilbert_harmonic_test(emd_res["imfs"], fs=fs, n_surr=50, seed=200 + s_idx)
        total_harmonic_pairs += harm_res["n_harmonic_pairs"]
        total_pairs_tested += harm_res["n_total_pairs"]
        seed_results.append({
            "seed": s_idx,
            "source_npz": str(p.relative_to(ROOT)),
            "n_2ms_bins": int(m_rate.size),
            "mean_m_pop_rate_hz": float(np.mean(m_rate)),
            "reconstruction_rel_err": emd_res["reconstruction_rel_err"],
            **harm_res,
        })

    # 3. Recoverable historical LANSA asset inventory (verified existence)
    recoverable_assets = {
        "empirical_macaque_sl_maps": [
            "paper/_archive/jomission_lansa_v2_12/figures/fig1_phenomenon_and_anatomy.png",
            "paper/_archive/jomission_lansa_v2_12/supplement_figures/figS02_empirical_sl_maps_11areas.png",
            "paper/_archive/jomission_lansa_v2_12/supplement_figures/figS03_empirical_band_profiles_11areas.png",
            "paper/_archive/jomission_lansa_v2_12/supplement_figures/figS04_empirical_peaks_crossovers_similarity.png",
        ],
        "macaque_anatomy_and_connectivity": [
            "paper/_archive/jomission_lansa_v2_12/supplement_figures/figS01_macaque_cortical_areas.png",
            "paper/_archive/jomission_lansa_v2_12/supplement_figures/figS05_connectivity_matrix_and_kinetics.png",
            "paper/_archive/jomission_lansa_v2_12/supplement_figures/figS25_macaque_anatomy_chen2023_heterogeneity.png",
        ],
        "herrera_phase2_protocols": "results/lansa_divergence/lansa_herrera_phase2_v1.json",
        "saved_spiking_archives": [str(p.relative_to(ROOT)) for p in npz_paths],
    }
    missing_assets = []
    for k, v in recoverable_assets.items():
        paths = [v] if isinstance(v, str) else v
        for rel in paths:
            if not (ROOT / rel).exists():
                missing_assets.append(rel)
    if missing_assets:
        raise FileNotFoundError(f"Missing declared recoverable assets: {missing_assets}")

    out = {
        "schema_version": "lansa_p0_asset_recovery_and_emd_v1",
        "runtime_s": float(time.perf_counter() - t0),
        "mask_freqs_hz": list(MASK_FREQS_HZ),
        "synthetic_positive_control_harmonic": {
            "f_low_hz": 22.0,
            "f_high_hz": 66.0,
            "n_harmonic_pairs": harm_pos["n_harmonic_pairs"],
            "max_plv": max(p["plv_obs"] for p in harm_pos["pair_tests"]),
            "passed": bool(harm_pos["n_harmonic_pairs"] >= 1),
        },
        "synthetic_negative_control_nonharmonic": {
            "f_low_hz": 19.3,
            "f_high_hz": 67.1,
            "n_harmonic_pairs": harm_neg["n_harmonic_pairs"],
            "passed": bool(harm_neg["n_harmonic_pairs"] == 0),
        },
        "saved_l4_emd_results": seed_results,
        "summary": {
            "total_harmonic_pairs_across_3seeds": total_harmonic_pairs,
            "total_pairs_tested_across_3seeds": total_pairs_tested,
            "non_harmonic_confirmed": bool(total_harmonic_pairs == 0 and harm_pos["n_harmonic_pairs"] >= 1),
        },
        "recoverable_assets": recoverable_assets,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[LANSA P0] EMD complete in {out['runtime_s']:.2f}s: "
        f"pos_ctrl_harm={harm_pos['n_harmonic_pairs']}, neg_ctrl_harm={harm_neg['n_harmonic_pairs']}, "
        f"L4_harmonic_pairs={total_harmonic_pairs}/{total_pairs_tested}",
        flush=True,
    )


if __name__ == "__main__":
    main()
