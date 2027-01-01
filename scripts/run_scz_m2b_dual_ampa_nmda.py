#!/usr/bin/env python3
"""SCZ-M2b: Dual-Component AMPA+NMDA Excitatory-to-PV Hypofunction Discrimination.

Specification: docs/programme/SPEC_SCZ_M2B_DUAL_AMPA_NMDA.md
Execution authority: jaxfne==0.5.17, finite LSA O1_LSA_excl0.030, GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import jaxfne  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar.adex_nmda import (  # noqa: E402
    build_scz_m2b_arm_spec,
    simulate_adex_with_nmda,
)
from run_lansa_p12_interareal_theta import _verify_runtime_provenance  # noqa: E402
from run_lansa_p5_full_programme import calibrate_rate_matched_drive  # noqa: E402
from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec  # noqa: E402
from run_lansa_p7_mechanistic_dissection import _exact_with_map_metrics  # noqa: E402
from run_lansa_p8_scientific_closure import build_exact_lsa_4490_kernels  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import FREQS  # noqa: E402
from run_scz_h0_h3_healthy_gamma import (  # noqa: E402
    DISCARD_MS,
    DT_MS,
    DURATION_MS,
    FREQS_FINE,
    _build_lsa_kernels_for_freqs,
    _compute_epv_lag_and_coherence,
    _compute_fine_lfp_decomposition,
    _make_nonoscillatory_stim,
)

OUT_JSON = ROOT / "results" / "lansa_scz" / "scz_m2b_dual_ampa_nmda_v1.json"
OUT_FIG = ROOT / "results" / "lansa_scz" / "fig_scz_m2b_dual_ampa_nmda.png"
PAPER_FIG = ROOT / "works" / "lansa-scz" / "paper" / "figures" / "fig4_scz_m2b_dual_ampa_nmda.png"

SEEDS_M2B = [1001, 1002, 1003, 1004, 1005]
PRIMARY_ARMS = [
    "N0a_AMPA_Only",
    "N0b_Dual_AMPA_NMDA",
    "N1_NMDA_50pct",
    "N2_AMPA_50pct",
    "N3_Nonspecific_Gain_75pct",
    "N4_PV_Output_50pct",
]
SENS75_ARMS = [
    "N0b_75_25",
    "N1_75_25_NMDA_50pct",
    "N2_75_25_AMPA_50pct",
]


def _run_sim_nmda(
    sp: dict[str, Any],
    ext_hz: dict[str, float],
    all_e_idx: np.ndarray,
    seed: int,
    stim_1ms_pA: np.ndarray,
    *,
    duration_ms: float = DURATION_MS,
    discard_ms: int = DISCARD_MS,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    n_steps = int(round(duration_ms / DT_MS))
    bin_steps = int(round(1.0 / DT_MS))
    disc_steps = discard_ms * bin_steps
    ext_delay_steps = int(round(2.0 / DT_MS))
    delays = np.asarray(sp["edge_delay_steps"], dtype=np.int32)
    lv = np.zeros(sp["n_total"], dtype=np.float64)
    for pn, sl in sp["pop_slices"].items():
        lv[sl] = float(ext_hz[pn]) * (DT_MS / 1000.0)
    eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)
    em_masks = np.zeros((3, sp["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        em_masks[li, sp["pop_slices"][f"{lay}_E"]] = 1.0

    sim = simulate_adex_with_nmda(
        sp["params"], n_steps=n_steps, dt_ms=DT_MS, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
        edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
        receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
        I_ext_pA=np.zeros(sp["n_total"], dtype=np.float32), ext_targets=sp["ext_targets"],
        ext_lambda=lv, ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
        key=jax.random.PRNGKey(71000 + int(seed)), sample_e_idx=all_e_idx,
        R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"], alpha_eph=1.0,
        e_layer_masks=em_masks, I_stim_1ms_pA=stim_1ms_pA.astype(np.float32),
    )
    sp_eval = np.asarray(sim["spikes"][disc_steps:], dtype=np.float64)
    eval_s = sp_eval.shape[0] * (DT_MS / 1000.0)
    rates = {pn: float(np.sum(sp_eval[:, sl]) / ((sl.stop - sl.start) * eval_s)) for pn, sl in sp["pop_slices"].items()}
    i5_all = np.asarray(sim["I_5comp_1ms"][discard_ms:], dtype=np.float64)
    return i5_all, sp_eval, rates


def calibrate_rate_matched_drive_nmda(
    sp: dict[str, Any],
    target_rates: dict[str, float],
    base_ext_hz: dict[str, float],
    all_e_idx: np.ndarray,
    *,
    n_iters: int = 6,
) -> dict[str, float]:
    """6-iteration homeostatic external-Poisson calibration matching healthy spontaneous rates."""
    ext_hz = {k: float(v) for k, v in base_ext_hz.items()}
    zero_stim = np.zeros((1500, sp["n_total"]), dtype=np.float32)
    for it in range(n_iters):
        _, _, rates = _run_sim_nmda(sp, ext_hz, all_e_idx, 900 + it, zero_stim, duration_ms=1500.0, discard_ms=500)
        for pn, tgt in target_rates.items():
            r_cur = max(rates[pn], 0.05)
            ratio = np.clip((tgt / r_cur) ** 0.35, 0.75, 1.33)
            ext_hz[pn] = float(np.clip(ext_hz[pn] * ratio, 50.0, 8000.0))
    return ext_hz


def _paired_contrast(vals_a: list[float], vals_b: list[float]) -> dict[str, float]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b
    n = int(d.size)
    mean_d = float(np.mean(d))
    if n < 2:
        return {"mean_diff": mean_d, "sem": 0.0, "ci95_lo": mean_d, "ci95_hi": mean_d, "cohens_dz": 0.0, "n": n, "excludes_zero": False}
    sd = float(np.std(d, ddof=1))
    sem = sd / math.sqrt(n)
    t_crit = float(student_t.ppf(0.975, n - 1))
    lo = mean_d - t_crit * sem
    hi = mean_d + t_crit * sem
    return {
        "mean_diff": mean_d,
        "sem": sem,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "cohens_dz": float(mean_d / sd) if sd > 1e-12 else 0.0,
        "n": n,
        "excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
    }


def _plot_m2b_figure(summary: dict[str, Any], contrasts: dict[str, Any], out_path: pathlib.Path) -> None:
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=180)
    colors = ["#2b5c8f", "#3a9a6c", "#d94f3d", "#e08b26", "#7a5195", "#555555"]
    short = ["N0a\nAMPA", "N0b\nDual", "N1\nNMDA50", "N2\nAMPA50", "N3\nGain75", "N4\nPV50"]
    x = np.arange(len(PRIMARY_ARMS))

    ax = axes[0]
    r_m = [summary[a]["StimDC"]["r_gm40"]["mean"] for a in PRIMARY_ARMS]
    r_s = [summary[a]["StimDC"]["r_gm40"]["sem"] for a in PRIMARY_ARMS]
    s_m = [summary[a]["StimDC"]["ssim_100"]["mean"] for a in PRIMARY_ARMS]
    s_s = [summary[a]["StimDC"]["ssim_100"]["sem"] for a in PRIMARY_ARMS]
    ax.bar(x - 0.18, r_m, 0.34, yerr=r_s, color=colors, alpha=0.9, capsize=3, label=r"$r_{\gamma 40}$")
    ax.bar(x + 0.18, s_m, 0.34, yerr=s_s, color=colors, alpha=0.45, edgecolor="k", lw=0.6, capsize=3, label=r"$\mathrm{SSIM}_{100}$")
    ax.axhline(0.0, color="k", lw=0.7, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8)
    ax.set_ylabel("Spatial-Spectral Correspondence")
    ax.set_title("A. Dual AMPA+NMDA Laminar Gamma")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    coh_m = [summary[a]["StimDC"]["S_epv_gamma_coh"]["mean"] for a in PRIMARY_ARMS]
    coh_s = [summary[a]["StimDC"]["S_epv_gamma_coh"]["sem"] for a in PRIMARY_ARMS]
    ax.bar(x, coh_m, 0.55, yerr=coh_s, color=colors, alpha=0.9, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8)
    ax.set_ylabel(r"Superficial E-PV $\gamma$ Coherence")
    ax.set_title("B. E-PV Gamma Coherence (30-90 Hz)")

    ax = axes[2]
    c_keys = ["C0_N0b_minus_N0a", "C1_N1_minus_N0b", "C2_N2_minus_N0b", "C3_N1_minus_N2", "C4_N1_minus_N3", "C5_N1_minus_N4"]
    c_lbls = ["C0: N0b-N0a", "C1: N1-N0b", "C2: N2-N0b", "C3: N1-N2", "C4: N1-N3", "C5: N1-N4"]
    y_pos = np.arange(len(c_keys))
    means = [contrasts[k]["S_epv_gamma_coh"]["mean_diff"] for k in c_keys]
    lo = [contrasts[k]["S_epv_gamma_coh"]["mean_diff"] - contrasts[k]["S_epv_gamma_coh"]["ci95_lo"] for k in c_keys]
    hi = [contrasts[k]["S_epv_gamma_coh"]["ci95_hi"] - contrasts[k]["S_epv_gamma_coh"]["mean_diff"] for k in c_keys]
    ax.errorbar(means, y_pos, xerr=[lo, hi], fmt="o", color="#222222", ecolor="#d94f3d", elinewidth=2.0, capsize=4)
    ax.axvline(0.0, color="k", lw=0.8, ls="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(c_lbls, fontsize=8.5)
    ax.set_xlabel(r"Paired $\Delta$ E-PV $\gamma$ Coherence (95% t-CI)")
    ax.set_title("C. Receptor-Specificity Contrasts")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed smoke verification")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU backend explicitly")
    args = parser.parse_args()

    t0 = time.perf_counter()
    prov = _verify_runtime_provenance(allow_cpu=args.allow_cpu)
    seeds = [SEEDS_M2B[0]] if args.smoke else list(SEEDS_M2B)
    all_arms = PRIMARY_ARMS + ([] if args.smoke else SENS75_ARMS)
    print(f"[SCZ-M2b] Starting ({'SMOKE 1-seed' if args.smoke else 'FULL 5-seed + 75/25'}) | backend={prov['jax_backend']} | jaxfne={prov['jaxfne_version']}", flush=True)

    per_seed: dict[str, dict[str, dict[str, Any]]] = {a: {"Spont": {}, "StimDC": {}} for a in all_arms}
    arm_meta: dict[str, Any] = {}
    kh_err = 0.0

    for s in seeds:
        sp_base, x_pos, y_pos, z_pos = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=s)
        all_e_idx, K_std, _, _ = build_exact_lsa_4490_kernels(x_pos, y_pos, z_pos, sp_base, rho_excl_mm=0.030)
        K_fine, max_kcl = _build_lsa_kernels_for_freqs(x_pos, y_pos, z_pos, sp_base, FREQS_FINE, rho_excl_mm=0.030)
        kh_err = max(kh_err, float(max_kcl))
        n_e_layers = tuple(
            int(sp_base["pop_slices"][f"{l}_E"].stop - sp_base["pop_slices"][f"{l}_E"].start) for l in em.LAYERS
        )
        f_w = np.fft.rfftfreq(1000, d=0.001)
        idx_f_proto = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS], dtype=np.int64)
        idx_f_fine = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS_FINE], dtype=np.int64)
        n_ms = int(round(DURATION_MS))
        stim_spont, _ = _make_nonoscillatory_stim(sp_base, "H0_Spontaneous", seed=s, n_ms=n_ms)
        stim_dc, stim_audit = _make_nonoscillatory_stim(sp_base, "H1_DC_Step", seed=s, n_ms=n_ms)
        if stim_audit["input_gamma_peak_db"] > 0.1:
            raise RuntimeError(f"Non-zero gamma peak in DC step input: {stim_audit}")

        ext_base = calibrate_rate_matched_drive(sp_base, n_iters=6)
        # Measure healthy N0a spontaneous rates as rate-matching targets for NMDA arms
        sp_n0a, _ = build_scz_m2b_arm_spec(sp_base, "N0a_AMPA_Only", f_nmda_eff=0.50)
        _, _, target_rates = _run_sim_nmda(sp_n0a, ext_base, all_e_idx, s, stim_spont)

        for arm in all_arms:
            f_nmda = 0.25 if "_75_25" in arm else 0.50
            sp_arm, meta = build_scz_m2b_arm_spec(sp_base, arm, f_nmda_eff=f_nmda)
            ext_arm = ext_base if arm == "N0a_AMPA_Only" else calibrate_rate_matched_drive_nmda(sp_arm, target_rates, ext_base, all_e_idx)
            arm_meta[arm] = meta
            for cond_name, stim_arr in (("Spont", stim_spont), ("StimDC", stim_dc)):
                i5, spk, rates = _run_sim_nmda(sp_arm, ext_arm, all_e_idx, s, stim_arr)
                std_m = _exact_with_map_metrics(i5, K_std, n_e_layers, idx_f_proto)
                fine = _compute_fine_lfp_decomposition(i5, K_fine, n_e_layers, idx_f_fine)
                epv = _compute_epv_lag_and_coherence(spk, sp_arm["pop_slices"], DT_MS)
                # Exact 30-90 Hz cross-spectral phase lag (radians, negative => PV lags E under rfft)
                bin_s = int(round(1.0 / DT_MS))
                n_ms_ev = spk.shape[0] // bin_s
                sp_1ms = spk[: n_ms_ev * bin_s].reshape(n_ms_ev, bin_s, spk.shape[1]).sum(axis=1)
                re_t = sp_1ms[:, sp_arm["pop_slices"]["S_E"]].mean(axis=1)
                rp_t = sp_1ms[:, sp_arm["pop_slices"]["S_PV"]].mean(axis=1)
                re_f = np.fft.rfft(re_t - re_t.mean())
                rp_f = np.fft.rfft(rp_t - rp_t.mean())
                f_ev = np.fft.rfftfreq(n_ms_ev, d=0.001)
                gm_ev = (f_ev >= 30.0) & (f_ev <= 90.0)
                gamma_phase_rad = float(np.angle(np.mean(np.conj(re_f[gm_ev]) * rp_f[gm_ev])))
                per_seed[arm][cond_name][str(s)] = {
                    "rates_hz": rates,
                    "r_gm40": float(std_m["scores_exact"]["r_gm40"]),
                    "ssim_100": float(std_m["scores_exact"]["ssim_100"]),
                    "comp_PV": float(fine["sup_gamma_components"]["PV"]),
                    "chi_12_140": float(fine["fit_sup"]["chi_exponent"]),
                    "S_epv_gamma_coh": float(epv["S_epv_gamma_coherence"]),
                    "S_epv_gamma_phase_rad": gamma_phase_rad,
                    "S_epv_xcorr_lag_ms": float(epv["S_epv_xcorr_lag_ms"]),
                }
            rec_dc = per_seed[arm]["StimDC"][str(s)]
            print(
                f"  [{arm:25s} s{s}] r_gm40={rec_dc['r_gm40']:+.3f} ssim={rec_dc['ssim_100']:.3f} "
                f"coh={rec_dc['S_epv_gamma_coh']:.3f} S_E={rec_dc['rates_hz']['S_E']:.2f} S_PV={rec_dc['rates_hz']['S_PV']:.2f}",
                flush=True,
            )

    metrics = ["r_gm40", "ssim_100", "S_epv_gamma_coh", "S_epv_gamma_phase_rad", "comp_PV", "chi_12_140"]
    summary: dict[str, Any] = {}
    for arm in all_arms:
        summary[arm] = {}
        for cond in ("Spont", "StimDC"):
            summary[arm][cond] = {}
            for m in metrics:
                vals = [per_seed[arm][cond][str(s)][m] for s in seeds]
                arr = np.asarray(vals, dtype=np.float64)
                summary[arm][cond][m] = {
                    "mean": float(np.mean(arr)),
                    "sem": float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0,
                }
            summary[arm][cond]["rates_hz_mean"] = {
                pn: float(np.mean([per_seed[arm][cond][str(s)]["rates_hz"][pn] for s in seeds]))
                for pn in sp_base["pop_slices"].keys()
            }

    contrast_defs = [
        ("C0_N0b_minus_N0a", "N0b_Dual_AMPA_NMDA", "N0a_AMPA_Only"),
        ("C1_N1_minus_N0b", "N1_NMDA_50pct", "N0b_Dual_AMPA_NMDA"),
        ("C2_N2_minus_N0b", "N2_AMPA_50pct", "N0b_Dual_AMPA_NMDA"),
        ("C3_N1_minus_N2", "N1_NMDA_50pct", "N2_AMPA_50pct"),
        ("C4_N1_minus_N3", "N1_NMDA_50pct", "N3_Nonspecific_Gain_75pct"),
        ("C5_N1_minus_N4", "N1_NMDA_50pct", "N4_PV_Output_50pct"),
    ]
    if not args.smoke:
        contrast_defs += [
            ("S1_N1_75_25_minus_N0b_75_25", "N1_75_25_NMDA_50pct", "N0b_75_25"),
            ("S2_N2_75_25_minus_N0b_75_25", "N2_75_25_AMPA_50pct", "N0b_75_25"),
            ("S3_N1_75_25_minus_N2_75_25", "N1_75_25_NMDA_50pct", "N2_75_25_AMPA_50pct"),
            ("N3_minus_N0b", "N3_Nonspecific_Gain_75pct", "N0b_Dual_AMPA_NMDA"),
        ]

    contrasts: dict[str, Any] = {}
    for cname, a, b in contrast_defs:
        contrasts[cname] = {
            m: _paired_contrast([per_seed[a]["StimDC"][str(s)][m] for s in seeds], [per_seed[b]["StimDC"][str(s)][m] for s in seeds])
            for m in metrics
        }

    # Automated frozen verdict rule (SPEC_SCZ_M2B Section 3)
    verdict = "NULL_OR_INCONCLUSIVE"
    if not args.smoke:
        spec_metrics = ("S_epv_gamma_coh", "S_epv_gamma_phase_rad", "r_gm40")
        c3_excl = any(contrasts["C3_N1_minus_N2"][m]["excludes_zero"] for m in spec_metrics)
        c4_excl = any(contrasts["C4_N1_minus_N3"][m]["excludes_zero"] for m in spec_metrics)
        if c3_excl and c4_excl:
            verdict = "NMDA_KINETIC_AND_VOLTAGE_SPECIFICITY"
        else:
            for m in spec_metrics:
                c1, c2, cn3 = contrasts["C1_N1_minus_N0b"][m], contrasts["C2_N2_minus_N0b"][m], contrasts["N3_minus_N0b"][m]
                same_sign = (c1["mean_diff"] * c2["mean_diff"] > 0) and (c1["mean_diff"] * cn3["mean_diff"] > 0)
                if c1["excludes_zero"] and c2["excludes_zero"] and cn3["excludes_zero"] and same_sign and (not c3_excl) and (not c4_excl):
                    verdict = "CHARGE_EQUIVALENT_EXCITATORY_DRIVE_LOSS"
                    break

    receipt = {
        "protocol_id": "SCZ-M2b-Dual-AMPA-NMDA",
        "smoke": bool(args.smoke),
        "provenance": prov,
        "kirchhoff_err": float(kh_err),
        "seeds": seeds,
        "n_seeds": len(seeds),
        "arm_meta": arm_meta,
        "summary": summary,
        "contrasts_StimDC": contrasts,
        "per_seed": per_seed,
        "verdict": verdict,
        "wall_clock_s": float(time.perf_counter() - t0),
    }

    if not args.smoke:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        _plot_m2b_figure(summary, contrasts, OUT_FIG)
        PAPER_FIG.parent.mkdir(parents=True, exist_ok=True)
        PAPER_FIG.write_bytes(OUT_FIG.read_bytes())
        print(f"[SCZ-M2b] COMPLETE in {receipt['wall_clock_s']:.1f}s | verdict={verdict} -> {OUT_JSON}", flush=True)
    else:
        print(f"[SCZ-M2b] SMOKE OK in {receipt['wall_clock_s']:.1f}s | kirchhoff_err={kh_err:.2e}", flush=True)


if __name__ == "__main__":
    main()
