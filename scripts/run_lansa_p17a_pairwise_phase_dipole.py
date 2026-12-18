#!/usr/bin/env python3
"""LANSA-P17a: Exact 6-Pair Channel Cross-Spectrum & Spatial-Dipole Phase Diagnostic (1-seed).

Tests the Dipolar Two-Channel Phase-Interference Law (LansaLean T9-T12) directly on
R0_Baseline and R3_Sup_Ih_Plus_SST (single 5,000-neuron macaque V1 column, O1_LSA_excl0.030,
jaxfne==0.5.17, seed 1001) routed strictly through /home/hamm/.cache/claude-tmp/gpu_queue_run.py.

Decomposes superficial LFP power P_exact(c, f) into the exact 4x4 Hermitian channel matrix:
  C_ab(c, f) = E[Phi_a(c, f) * conj(Phi_b(c, f))],  Phi_a(c, f) = sum_n K_{n,c,f,a} Q_{n,f,a}
yielding 4 diagonal terms (AMPA_local, AMPA_S2D, PV, SST_VIP) and 6 off-diagonal pairwise
interference terms 2*Re(C_ab) (a < b), with exact algebraic closure < 1e-12.
Also measures spatial dipole overlap D_ab(c, f) = Re(sum_n K_{n,c,f,a} conj(K_{n,c,f,b}))
and population current cross-spectral phase cos(phi_ab(f)) across 2-90 Hz.

Outputs:
  - results/lansa_divergence/lansa_p17a_pairwise_phase_dipole_v1.json
  - results/lansa_divergence/fig_lansa_p17a_pairwise_phase_dipole.png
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

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p17a_pairwise_phase_dipole_v1.json"
OUT_FIG = ROOT / "results" / "lansa_divergence" / "fig_lansa_p17a_pairwise_phase_dipole.png"
GPU_QUEUE_WRAPPER = pathlib.Path("/home/hamm/.cache/claude-tmp/gpu_queue_run.py")

CH_NAMES = ("AMPA_local", "AMPA_S2D", "PV", "SST_VIP")
PAIRS = [
    (0, 1, "AMPA_local__AMPA_S2D"),
    (0, 2, "AMPA_local__PV"),
    (0, 3, "AMPA_local__SST_VIP"),
    (1, 2, "AMPA_S2D__PV"),
    (1, 3, "AMPA_S2D__SST_VIP"),
    (2, 3, "PV__SST_VIP"),
]
ARMS = ("R0_Baseline", "R3_Sup_Ih_Plus_SST")


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def decompose_6pair_phase_dipole(
    i5_all: np.ndarray,
    K_fine: np.ndarray,
    idx_f_fine: np.ndarray,
    freqs_fine: np.ndarray,
    channels: np.ndarray,
) -> dict[str, Any]:
    """Exact 4-diag + 6-pair cross-spectral decomposition, dipole overlap, and current phase."""
    from scipy.signal.windows import dpss

    x_cells = i5_all[:, :, [0, 1, 3, 4]]  # [T, N_E, 4]
    T = x_cells.shape[0]
    C, F = K_fine.shape[1], K_fine.shape[2]
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = T // 1000
    n_real = float(n_win * tapers.shape[0])

    P_exact = np.zeros((C, F), dtype=np.float64)
    C_mat = np.zeros((C, F, 4, 4), dtype=np.complex128)
    S_curr = np.zeros((F, 4, 4), dtype=np.complex128)

    # Population-summed currents per synaptic channel for temporal phase cos(phi_ab)
    I_pop = np.sum(x_cells, axis=1)  # [T, 4]

    for wi in range(n_win):
        seg = x_cells[wi * 1000 : (wi + 1) * 1000]
        seg_c = seg - seg.mean(axis=0, keepdims=True)
        seg_p = I_pop[wi * 1000 : (wi + 1) * 1000]
        seg_p_c = seg_p - seg_p.mean(axis=0, keepdims=True)
        for ki in range(tapers.shape[0]):
            Q = np.fft.rfft(tapers[ki, :, None, None] * seg_c, axis=0)[idx_f_fine].transpose(1, 0, 2)
            phi_c = np.einsum("ncfr,nfr->cfr", K_fine, Q)  # [C, F, 4]
            phi_tot = np.sum(phi_c, axis=2)
            P_exact += phi_tot.real ** 2 + phi_tot.imag ** 2
            C_mat += phi_c[:, :, :, None] * np.conj(phi_c[:, :, None, :])

            Qp = np.fft.rfft(tapers[ki, :, None] * seg_p_c, axis=0)[idx_f_fine]  # [F, 4]
            S_curr += Qp[:, :, None] * np.conj(Qp[:, None, :])

    P_exact /= n_real
    C_mat /= n_real
    S_curr /= n_real

    # Spatial-dipole kernel overlap: D_ab(c, f) = Re(sum_n K_{n,c,f,a} conj(K_{n,c,f,b}))
    # Normalized cosine of spatial kernels: cos_K_ab = Re(<K_a, K_b>) / (||K_a|| ||K_b||)
    K_gram = np.einsum("ncfa,ncfb->cfab", K_fine, np.conj(K_fine))  # [C, F, 4, 4]
    K_norm = np.sqrt(np.maximum(np.diagonal(K_gram.real, axis1=2, axis2=3), 1e-30))  # [C, F, 4]
    K_cos = K_gram.real / np.maximum(K_norm[:, :, :, None] * K_norm[:, :, None, :], 1e-30)

    # Current cross-spectral phase cosine: cos(phi_ab(f)) = Re(S_ab) / sqrt(S_aa * S_bb)
    S_diag = np.sqrt(np.maximum(np.diagonal(S_curr.real, axis1=1, axis2=2), 1e-30))  # [F, 4]
    curr_cos = S_curr.real / np.maximum(S_diag[:, :, None] * S_diag[:, None, :], 1e-30)
    curr_coh = np.abs(S_curr) / np.maximum(S_diag[:, :, None] * S_diag[:, None, :], 1e-30)

    ch_s = (channels >= -0.55) & (channels <= -0.15)
    bands = {
        "theta": (freqs_fine >= 4.0) & (freqs_fine <= 8.0),
        "ab": (freqs_fine >= 10.0) & (freqs_fine <= 30.0),
        "gamma": (freqs_fine >= 30.0) & (freqs_fine <= 90.0),
    }

    band_summary: dict[str, Any] = {}
    max_closure_rel = 0.0
    for bname, fmask in bands.items():
        p_tot = float(np.mean(P_exact[ch_s][:, fmask]))
        diag_abs = {CH_NAMES[a]: float(np.mean(C_mat[ch_s][:, fmask, a, a].real)) for a in range(4)}
        pair_abs = {
            pname: float(2.0 * np.mean(C_mat[ch_s][:, fmask, a, b].real))
            for a, b, pname in PAIRS
        }
        sum_all = sum(diag_abs.values()) + sum(pair_abs.values())
        rel_err = abs(sum_all - p_tot) / max(p_tot, 1e-30)
        max_closure_rel = max(max_closure_rel, rel_err)
        if rel_err >= 1e-12:
            raise RuntimeError(f"6-pair closure error {rel_err:.3e} >= 1e-12 in {bname}")

        pair_frac = {k: float(v / max(p_tot, 1e-30)) for k, v in pair_abs.items()}
        diag_frac = {k: float(v / max(p_tot, 1e-30)) for k, v in diag_abs.items()}
        dipole_cos = {
            pname: float(np.mean(K_cos[ch_s][:, fmask, a, b]))
            for a, b, pname in PAIRS
        }
        phase_cos = {
            pname: float(np.mean(curr_cos[fmask, a, b]))
            for a, b, pname in PAIRS
        }
        coh_mag = {
            pname: float(np.mean(curr_coh[fmask, a, b]))
            for a, b, pname in PAIRS
        }
        band_summary[bname] = {
            "total_power": p_tot,
            "diag_frac": diag_frac,
            "pair_frac": pair_frac,
            "cross_total_frac": float(sum(pair_frac.values())),
            "dipole_cos_K": dipole_cos,
            "current_phase_cos": phase_cos,
            "current_coherence": coh_mag,
            "closure_rel_err": float(rel_err),
        }

    # Frequency-resolved PV__SST_VIP trace (2-90 Hz) for plotting
    p_s_f = np.mean(P_exact[ch_s], axis=0)
    pv_sst_cross_f = (2.0 * np.mean(C_mat[ch_s, :, 2, 3].real, axis=0)) / np.maximum(p_s_f, 1e-30)
    pv_sst_phase_f = curr_cos[:, 2, 3]
    pv_sst_dipole_f = np.mean(K_cos[ch_s, :, 2, 3], axis=0)

    return {
        "max_closure_rel_err": float(max_closure_rel),
        "bands": band_summary,
        "traces": {
            "freqs_hz": [float(x) for x in freqs_fine],
            "pv_sst_cross_frac": [float(x) for x in pv_sst_cross_f],
            "pv_sst_phase_cos": [float(x) for x in pv_sst_phase_f],
            "pv_sst_dipole_cos": [float(x) for x in pv_sst_dipole_f],
        },
    }


def _plot_p17a(payload: dict[str, Any]) -> None:
    r0 = payload["arms"]["R0_Baseline"]
    pnames = [p[2] for p in PAIRS]
    short = ["AMPA_l–S2D", "AMPA_l–PV", "AMPA_l–SST", "S2D–PV", "S2D–SST", "PV–SST"]
    y = np.arange(len(pnames))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)

    # Panel A: 6-pair cross-component fractions in theta vs alpha/beta (R0_Baseline)
    ax = axes[0]
    th_v = [r0["bands"]["theta"]["pair_frac"][k] for k in pnames]
    ab_v = [r0["bands"]["ab"]["pair_frac"][k] for k in pnames]
    h = 0.35
    ax.barh(y - h / 2, th_v, h, label="Superficial theta (4-8 Hz)", color="#4c78a8")
    ax.barh(y + h / 2, ab_v, h, label="Superficial alpha/beta (10-30 Hz)", color="#e45756")
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(short, fontsize=8.5)
    ax.set_xlabel("Pairwise interference fraction of P_exact")
    ax.set_title("A. Exact 6-Pair Cross-Component Breakdown (R0)")
    ax.legend(fontsize=8, loc="best", frameon=False)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Spatial dipole cosine cos(K_a, K_b) vs current phase cosine cos(phi_ab)
    ax = axes[1]
    dip_th = [r0["bands"]["theta"]["dipole_cos_K"][k] for k in pnames]
    ph_th = [r0["bands"]["theta"]["current_phase_cos"][k] for k in pnames]
    ph_ab = [r0["bands"]["ab"]["current_phase_cos"][k] for k in pnames]
    h = 0.25
    ax.barh(y - h, dip_th, h, label="Spatial dipole cos(K_a, K_b)", color="#54a24b")
    ax.barh(y, ph_th, h, label="Current phase cos(phi) theta", color="#4c78a8")
    ax.barh(y + h, ph_ab, h, label="Current phase cos(phi) alpha/beta", color="#e45756")
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(short, fontsize=8.5)
    ax.set_xlabel("Cosine (-1 opposite/anti-phase, +1 same/in-phase)")
    ax.set_title("B. Spatial Dipole vs Temporal Phase (R0)")
    ax.legend(fontsize=7.5, loc="best", frameon=False)
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Frequency-resolved PV-SST cross fraction & current phase (R0)
    ax = axes[2]
    f = np.asarray(r0["traces"]["freqs_hz"])
    m = f <= 50.0
    ax.plot(f[m], np.asarray(r0["traces"]["pv_sst_cross_frac"])[m], lw=1.8, color="#e45756", label="PV-SST cross frac")
    ax.plot(f[m], np.asarray(r0["traces"]["pv_sst_phase_cos"])[m], lw=1.5, ls="--", color="#4c78a8", label="PV-SST cos(phi)")
    ax.plot(f[m], np.asarray(r0["traces"]["pv_sst_dipole_cos"])[m], lw=1.3, ls=":", color="#54a24b", label="PV-SST cos(K)")
    ax.axvspan(4.0, 8.0, color="#4c78a8", alpha=0.10)
    ax.axvspan(10.0, 30.0, color="#e45756", alpha=0.08)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Fraction / Cosine")
    ax.set_title("C. PV-SST Phase-Dipole Spectrum (R0, 2-50 Hz)")
    ax.legend(fontsize=7.5, loc="best", frameon=False)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_worker(seed: int, allow_cpu: bool = False) -> None:
    import jax
    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive
    from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec
    from run_lansa_p12_interareal_theta import _verify_runtime_provenance
    from run_lansa_p16_ih_resonance import build_p16_arm_spec
    from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS
    from run_scz_h0_h3_healthy_gamma import (
        DURATION_MS,
        FREQS_FINE,
        _build_lsa_kernels_for_freqs,
        _make_nonoscillatory_stim,
        _run_sim,
    )

    t0 = time.time()
    prov = _verify_runtime_provenance(allow_cpu=allow_cpu)
    sp_base, x_pos, y_pos, z_pos = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed)
    all_e_idx = np.concatenate([
        np.arange(sp_base["pop_slices"][f"{l}_E"].start, sp_base["pop_slices"][f"{l}_E"].stop, dtype=np.int32)
        for l in ("S", "M", "D")
    ])
    K_fine, max_kcl = _build_lsa_kernels_for_freqs(x_pos, y_pos, z_pos, sp_base, FREQS_FINE, rho_excl_mm=0.030)
    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f_fine = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS_FINE], dtype=np.int64)
    stim_spont, _ = _make_nonoscillatory_stim(sp_base, "H0_Spontaneous", seed=seed, n_ms=int(round(DURATION_MS)))

    arms_out: dict[str, Any] = {}
    for arm in ARMS:
        sp_arm, _ = build_p16_arm_spec(sp_base, arm)
        ext_hz = calibrate_rate_matched_drive(sp_arm, n_iters=6)
        i5_all, _, rates = _run_sim(sp_arm, ext_hz, all_e_idx, seed, stim_spont)
        dec = decompose_6pair_phase_dipole(i5_all, K_fine, idx_f_fine, FREQS_FINE, CHANNELS)
        dec["rates"] = {k: float(v) for k, v in rates.items()}
        arms_out[arm] = dec
        del i5_all, sp_arm
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
        gc.collect()
        th_pvsst = dec["bands"]["theta"]["pair_frac"]["PV__SST_VIP"]
        ab_pvsst = dec["bands"]["ab"]["pair_frac"]["PV__SST_VIP"]
        dip_pvsst = dec["bands"]["theta"]["dipole_cos_K"]["PV__SST_VIP"]
        ph_th = dec["bands"]["theta"]["current_phase_cos"]["PV__SST_VIP"]
        ph_ab = dec["bands"]["ab"]["current_phase_cos"]["PV__SST_VIP"]
        print(
            f"[LANSA-P17a s{seed}] {arm:20s} PV-SST: th={th_pvsst:+.3f} ab={ab_pvsst:+.3f} "
            f"cosK={dip_pvsst:+.3f} cosPhi(th)={ph_th:+.3f} cosPhi(ab)={ph_ab:+.3f} "
            f"closure={dec['max_closure_rel_err']:.2e} | rss={_peak_rss_mib():.0f}MiB",
            flush=True,
        )

    payload = {
        "study": "LANSA-P17a",
        "spec": "docs/programme/SPEC_LANSA_P17_PHASE_DIPOLE.md",
        "seed": int(seed),
        "provenance": prov,
        "max_kcl_err": float(max_kcl),
        "max_closure_rel_err": float(max(v["max_closure_rel_err"] for v in arms_out.values())),
        "elapsed_s": float(time.time() - t0),
        "peak_rss_mib": _peak_rss_mib(),
        "arms": arms_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    _plot_p17a(payload)
    print(f"[LANSA-P17a] DONE in {payload['elapsed_s']:.1f}s | peak_rss={payload['peak_rss_mib']:.0f} MiB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="LANSA-P17a: Exact 6-Pair Phase-Dipole Diagnostic")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--worker", action="store_true", help="Run inside gpu_queue_run.py child process")
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()

    if args.worker:
        run_worker(args.seed, allow_cpu=args.allow_cpu)
        return
    cmd = [
        sys.executable,
        str(GPU_QUEUE_WRAPPER),
        "--",
        sys.executable,
        str(pathlib.Path(__file__).resolve()),
        "--worker",
        "--seed",
        str(args.seed),
    ]
    if args.allow_cpu:
        cmd.append("--allow-cpu")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"LANSA-P17a worker failed with exit code {res.returncode}")


if __name__ == "__main__":
    main()
