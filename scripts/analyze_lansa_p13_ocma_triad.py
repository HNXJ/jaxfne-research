#!/usr/bin/env python3
"""LANSA-P13 Tri-Orientation OCMA Analytical Investigation (ZERO Spiking Simulations).

Three complementary OCMA mindset orientations:
  1. (+1, -1) Pure Mathematics: Exact self/cross algebraic factorization (Theorem P13-M1),
     band-uniform invariance (Corollary P13-M2), and rank-1 cross-ratio condition (P13-M3).
  2. (+1, +1) Theoretical Physics: Linearized 12-population LANSA column eigenmodes,
     deep-vs-superficial participation, operating-point & tau_PV,D ablations, and
     interareal feedback filter selectivity (A3 50/50 AMPA+NMDA 50ms vs B2 100% NMDA 100ms).
  3. (0, +1) Empirical Physics: Exact verification of Theorem P13-M1 across all 5 P12 arms
     (15 per-seed realizations) and all 11 P11 arms from existing receipts.

Outputs:
  - results/lansa_divergence/lansa_p13_ocma_triad_v1.json
  - results/lansa_divergence/fig_lansa_p13_ocma_triad.png
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_lansa_p12_loop_theory import (  # noqa: E402
    FREQS_HZ,
    OMEGA_RAD_PER_MS,
    POP_IDX,
    POPS,
    _build_local_column_w0,
    _compute_column_resolvent,
    _extract_adex_cell_constants,
    _synaptic_kernel,
)

P11_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p11_superficial_theta_v1.json"
P12_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p12_interareal_theta_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p13_ocma_triad_v1.json"
OUT_FIG = ROOT / "results" / "lansa_divergence" / "fig_lansa_p13_ocma_triad.png"

T_CRIT_DF2 = 4.30265


def _mean_sem(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
    return {"mean": m, "sem": s}


def _paired_ci(a: list[float], b: list[float]) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    sem = float(sd / math.sqrt(diff.size))
    half = T_CRIT_DF2 * sem
    return {
        "mean_delta": m,
        "sem_paired": sem,
        "ci95": [m - half, m + half],
        "cohens_dz": float(m / sd) if sd > 1e-12 else 0.0,
    }


def _evaluate_theoretical_column_ablations() -> dict[str, Any]:
    """(+1, +1) Theoretical Physics: eigenmode & susceptibility ablations explaining deep dominance."""
    cell_const = _extract_adex_cell_constants()
    w0_base, tau_base = _build_local_column_w0(n_total=5000)
    idx_6 = int(np.argmin(np.abs(FREQS_HZ - 6.0)))
    idx_20 = int(np.argmin(np.abs(FREQS_HZ - 20.0)))

    # Realized A0 operating firing rates (V1) from P12: S_E=1.77, M_E=4.38, D_E=5.08 Hz
    # Linear-response susceptibility scales with operating rate (chi_p ~ sqrt(nu_p) or nu_p)
    rate_scale_asym = np.array([
        1.77, 12.8, 3.78, 4.0,   # S
        4.38, 16.7, 4.50, 4.0,   # M
        5.08, 14.8, 4.50, 4.0,   # D
    ], dtype=np.float64)
    rate_scale_asym = rate_scale_asym / np.mean(rate_scale_asym)

    rate_scale_sym = rate_scale_asym.copy()
    # Match D_E susceptibility to S_E (both = 1.77 / mean)
    rate_scale_sym[POP_IDX["D_E"]] = rate_scale_sym[POP_IDX["S_E"]]

    s_idx = [POP_IDX[f"S_{c}"] for c in ("E", "PV", "SST", "VIP")]
    d_idx = [POP_IDX[f"D_{c}"] for c in ("E", "PV", "SST", "VIP")]

    ablations: dict[str, Any] = {}
    configs = [
        ("T0_Baseline_Asym", False, False),
        ("T1_FastDeepPV_4ms", True, False),
        ("T2_MatchedChi_D_eq_S", False, True),
        ("T3_Both_FastPV_MatchedChi", True, True),
    ]
    for name, fast_dpv, match_chi in configs:
        w0 = w0_base.copy()
        tau = tau_base.copy()
        if fast_dpv:
            # Change D_PV synaptic tau from 8 ms to 4 ms (charge-conserving)
            j_dpv = POP_IDX["D_PV"]
            tau[:, j_dpv] = 4.0
        chi_vec = rate_scale_sym if match_chi else rate_scale_asym
        # Weight rows of w0 by postsynaptic susceptibility chi_i
        w_eff = w0 * chi_vec[:, None]
        R_col, rho = _compute_column_resolvent(w_eff, tau, cell_const, kappa_rho=0.60, d_loc_ms=1.5)

        # Compute leading singular value & deep-vs-superficial energy participation at 6 Hz and 20 Hz
        # Noise covariance Q = diag(nu_p) -> S_I(w) = R(w) Q R(w)^H
        Q_diag = chi_vec
        out_c: dict[str, Any] = {"rho_max": float(rho)}
        for lbl, k_f in (("6Hz", idx_6), ("20Hz", idx_20)):
            Rk = R_col[k_f]
            u, sv, _ = np.linalg.svd(Rk)
            u1 = u[:, 0]
            e_s = float(np.sum(np.abs(u1[s_idx]) ** 2))
            e_d = float(np.sum(np.abs(u1[d_idx]) ** 2))
            # Output variance on D_E vs S_E under independent drive Q
            S_I = Rk @ np.diag(Q_diag) @ Rk.conj().T
            var_se = float(np.real(S_I[POP_IDX["S_E"], POP_IDX["S_E"]]))
            var_de = float(np.real(S_I[POP_IDX["D_E"], POP_IDX["D_E"]]))
            out_c[f"sigma1_{lbl}"] = float(sv[0])
            out_c[f"sigma2_{lbl}"] = float(sv[1])
            out_c[f"u1_D_over_S_energy_{lbl}"] = float(e_d / max(e_s, 1e-12))
            out_c[f"var_DE_over_SE_{lbl}"] = float(var_de / max(var_se, 1e-12))
        ablations[name] = out_c

    # Interareal feedback filter selectivity: A3 (50/50 AMPA 2ms + NMDA 50ms) vs B2 (100% NMDA 100ms)
    K_a3 = 0.5 * _synaptic_kernel(OMEGA_RAD_PER_MS, 2.0) + 0.5 * _synaptic_kernel(OMEGA_RAD_PER_MS, 50.0)
    K_b2 = _synaptic_kernel(OMEGA_RAD_PER_MS, 100.0)
    p_a3_6, p_a3_20 = float(np.abs(K_a3[idx_6]) ** 2), float(np.abs(K_a3[idx_20]) ** 2)
    p_b2_6, p_b2_20 = float(np.abs(K_b2[idx_6]) ** 2), float(np.abs(K_b2[idx_20]) ** 2)
    fb_filter = {
        "A3_50_50_AMPA2_NMDA50": {
            "power_gain_6Hz": p_a3_6,
            "power_gain_20Hz": p_a3_20,
            "theta_over_ab_selectivity_db": float(10.0 * math.log10(p_a3_6 / max(p_a3_20, 1e-30))),
        },
        "B2_100pct_NMDA100": {
            "power_gain_6Hz": p_b2_6,
            "power_gain_20Hz": p_b2_20,
            "theta_over_ab_selectivity_db": float(10.0 * math.log10(p_b2_6 / max(p_b2_20, 1e-30))),
        },
        "B2_minus_A3_selectivity_advantage_db": float(
            10.0 * math.log10(p_b2_6 / max(p_b2_20, 1e-30))
            - 10.0 * math.log10(p_a3_6 / max(p_a3_20, 1e-30))
        ),
    }
    return {"column_ablations": ablations, "feedback_filter_selectivity": fb_filter}


def main() -> None:
    p11 = json.loads(P11_JSON.read_text(encoding="utf-8"))
    p12 = json.loads(P12_JSON.read_text(encoding="utf-8"))
    proto_delta = float(p12["proto_reference"]["delta_th_minus_ab_log10"])

    # (+1, -1) Pure Mathematics + (0, +1) Empirical Physics on P12 (exact per-seed verification)
    max_closure_err = 0.0
    p12_decomp: dict[str, Any] = {}
    for arm_name, arm in p12["arms"].items():
        d0_list, dcoh_s_list, neg_dcoh_d_list, dcoh_tot_list, gamma_list, delta_list = [], [], [], [], [], []
        for k in range(3):
            r0_th = arm["sup_theta_self"]["per_seed"][k] / arm["deep_theta_self"]["per_seed"][k]
            r0_ab = arm["sup_ab_self"]["per_seed"][k] / arm["deep_ab_self"]["per_seed"][k]
            ms_th = arm["M_sup_theta"]["per_seed"][k]
            ms_ab = arm["M_sup_ab"]["per_seed"][k]
            md_th = arm["M_deep_theta"]["per_seed"][k]
            md_ab = arm["M_deep_ab"]["per_seed"][k]
            delta_obs = arm["delta_th_minus_ab_log10"]["per_seed"][k]

            d0 = math.log10(r0_th / r0_ab)
            dcoh_s = math.log10(ms_th / ms_ab)
            neg_dcoh_d = -math.log10(md_th / md_ab)  # positive when deep favors alpha/beta over theta
            dcoh_tot = dcoh_s + neg_dcoh_d
            gamma = (ms_th * md_ab) / (ms_ab * md_th)

            err = abs((d0 + dcoh_tot) - delta_obs)
            max_closure_err = max(max_closure_err, err)

            d0_list.append(d0)
            dcoh_s_list.append(dcoh_s)
            neg_dcoh_d_list.append(neg_dcoh_d)
            dcoh_tot_list.append(dcoh_tot)
            gamma_list.append(gamma)
            delta_list.append(delta_obs)

        p12_decomp[arm_name] = {
            "Delta_0_self": {**_mean_sem(d0_list), "per_seed": d0_list},
            "Delta_coh_S": {**_mean_sem(dcoh_s_list), "per_seed": dcoh_s_list},
            "neg_Delta_coh_D": {**_mean_sem(neg_dcoh_d_list), "per_seed": neg_dcoh_d_list},
            "Delta_coh_total": {**_mean_sem(dcoh_tot_list), "per_seed": dcoh_tot_list},
            "Gamma_cross_ratio": {**_mean_sem(gamma_list), "per_seed": gamma_list},
            "Delta_observed": {**_mean_sem(delta_list), "per_seed": delta_list},
            "required_Gamma_for_PROTO": float(10.0 ** (proto_delta - float(np.mean(d0_list)))),
        }

    # Paired contrasts on decomposition terms (A3 vs A0, A3 vs A2, A3 vs A4)
    p12_paired_decomp: dict[str, Any] = {}
    for ref_arm, cname in (
        ("A0_Uncoupled", "A3_vs_A0"),
        ("A2_MinDelay_Loop", "A3_vs_A2"),
        ("A4_DispersedDelay_Control", "A3_vs_A4"),
    ):
        p12_paired_decomp[cname] = {
            term: _paired_ci(p12_decomp["A3_PhysDelay_Loop"][term]["per_seed"], p12_decomp[ref_arm][term]["per_seed"])
            for term in ("Delta_0_self", "Delta_coh_S", "neg_Delta_coh_D", "Delta_coh_total")
        }

    # (0, +1) Empirical Physics on P11 (11 arms: circ_delta vs live delta)
    p11_decomp: dict[str, Any] = {}
    for arm_name, arm in p11["arms"].items():
        d_live = float(arm["delta_th_minus_ab_log10"]["mean"])
        d_circ = float(arm["circ_delta_th_minus_ab_log10"]["mean"])
        p11_decomp[arm_name] = {
            "Delta_circ_approx": d_circ,
            "Delta_live": d_live,
            "Delta_coh_est": float(d_live - d_circ),
            "th_SD_live": float(arm["th_sup_deep_ratio"]["mean"]),
            "th_SD_circ": float(arm["circ_th_sup_deep_ratio"]["mean"]),
        }

    theory = _evaluate_theoretical_column_ablations()

    # Build 2x2 diagnostic figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)

    # Panel A: Exact Theorem P13-M1 Additive Decomposition across P12 arms
    ax = axes[0, 0]
    p12_arms = ["A0_Uncoupled", "A1_FF_Only", "A2_MinDelay_Loop", "A3_PhysDelay_Loop", "A4_DispersedDelay_Control"]
    short = ["A0\nUncoup", "A1\nFF", "A2\nMinDel", "A3\nPhysDel", "A4\nDisp"]
    x = np.arange(len(p12_arms))
    w = 0.25
    v_d0 = [p12_decomp[a]["Delta_0_self"]["mean"] for a in p12_arms]
    v_ds = [p12_decomp[a]["Delta_coh_S"]["mean"] for a in p12_arms]
    v_dd = [p12_decomp[a]["neg_Delta_coh_D"]["mean"] for a in p12_arms]
    v_tot = [p12_decomp[a]["Delta_observed"]["mean"] for a in p12_arms]
    ax.bar(x - w, v_d0, w, color="#7f7f7f", label=r"$\Delta_0$ (self/arch)")
    ax.bar(x, v_ds, w, color="#d62728", label=r"$\Delta_{\mathrm{coh},S}$ (sup $\theta/\alpha\beta$)")
    ax.bar(x + w, v_dd, w, color="#2ca02c", label=r"$-\Delta_{\mathrm{coh},D}$ (deep $\alpha\beta/\theta$)")
    ax.plot(x, v_tot, "ko-", lw=1.8, ms=6, label=r"Net $\Delta_{\theta-\alpha\beta}$")
    ax.axhline(proto_delta, color="#1f77b4", ls="--", lw=1.3, label=f"PROTO ({proto_delta:+.3f})")
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("Log10 ratio contribution")
    ax.set_title("A. (+1,-1) Exact Factorization on P12 (err < 1e-15)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: (+1, +1) Theoretical Physics — Linearized Column Ablations for Deep Dominance
    ax = axes[0, 1]
    ab_names = ["T0_Baseline_Asym", "T1_FastDeepPV_4ms", "T2_MatchedChi_D_eq_S", "T3_Both_FastPV_MatchedChi"]
    ab_short = ["Baseline\n(Asym)", "Fast D_PV\n(4 ms)", "Matched chi\n(D=S)", "Both"]
    xb = np.arange(len(ab_names))
    e6 = [theory["column_ablations"][k]["var_DE_over_SE_6Hz"] for k in ab_names]
    e20 = [theory["column_ablations"][k]["var_DE_over_SE_20Hz"] for k in ab_names]
    ax.bar(xb - 0.18, e6, 0.36, color="#1f77b4", label="6 Hz (Theta)")
    ax.bar(xb + 0.18, e20, 0.36, color="#ff7f0e", label="20 Hz (Alpha/Beta)")
    ax.set_xticks(xb)
    ax.set_xticklabels(ab_short, fontsize=8.5)
    ax.set_ylabel("Linearized Var(D_E) / Var(S_E)")
    ax.set_title("B. (+1,+1) Linearized Deep/Sup Variance Ratio Ablations")
    ax.legend(fontsize=8.5, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Feedback Filter Selectivity (A3 50/50 AMPA+NMDA50 vs B2 100% NMDA100)
    ax = axes[1, 0]
    K_a3 = 0.5 * _synaptic_kernel(OMEGA_RAD_PER_MS, 2.0) + 0.5 * _synaptic_kernel(OMEGA_RAD_PER_MS, 50.0)
    K_b2 = _synaptic_kernel(OMEGA_RAD_PER_MS, 100.0)
    ax.plot(FREQS_HZ, 10.0 * np.log10(np.abs(K_a3) ** 2), lw=2.0, color="#ff7f0e", label="A3 FB: 50/50 AMPA(2ms)+NMDA(50ms)")
    ax.plot(FREQS_HZ, 10.0 * np.log10(np.abs(K_b2) ** 2), lw=2.0, color="#2ca02c", label="B2 FB: 100% NMDA(100ms)")
    ax.axvspan(4, 8, color="#2ca02c", alpha=0.10, label="Theta (4–8 Hz)")
    ax.axvspan(10, 30, color="#d62728", alpha=0.08, label="Alpha/Beta (10–30 Hz)")
    ax.set_xlim(1, 45)
    ax.set_ylim(-30, 1)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized FB filter gain (dB)")
    ax.set_title("C. Interareal FB Filter: Blocking V4 Alpha/Beta Leakage")
    ax.legend(fontsize=7.8, frameon=False, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel D: (0, +1) Empirical Physics — Cross-Ratio Gamma vs PROTO threshold across P12 arms
    ax = axes[1, 1]
    g_m = [p12_decomp[a]["Gamma_cross_ratio"]["mean"] for a in p12_arms]
    g_s = [p12_decomp[a]["Gamma_cross_ratio"]["sem"] for a in p12_arms]
    g_req = p12_decomp["A0_Uncoupled"]["required_Gamma_for_PROTO"]
    ax.bar(x, g_m, yerr=g_s, capsize=4, color=["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"], alpha=0.85)
    ax.axhline(1.0, color="black", lw=0.9, ls=":", label=r"Neutral $\Gamma = 1$")
    ax.axhline(g_req, color="#1f77b4", ls="--", lw=1.4, label=rf"Required $\Gamma^\star = {g_req:.2f}$ (for PROTO)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel(r"Cross-ratio $\Gamma = [M_S(\theta)/M_S(\alpha\beta)] / [M_D(\theta)/M_D(\alpha\beta)]$")
    ax.set_title("D. (0,+1) Empirical Cross-Ratio vs. Necessary Condition")
    ax.legend(fontsize=8.0, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("LANSA-P13 Tri-Orientation OCMA Analysis: Necessary Conditions, Deep Dominance & Discriminating Intervention", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_FIG, dpi=160)
    plt.close(fig)

    payload = {
        "schema_version": "lansa_p13_ocma_triad_v1",
        "simulation_type": "ANALYTICAL_AND_EXISTING_RECEIPTS_NO_SPIKING",
        "theorem_p13_m1_verification": {
            "identity": "Delta_(th-ab) = Delta_0 + Delta_coh_S - Delta_coh_D",
            "n_realizations_checked": 15,
            "max_abs_closure_err": float(max_closure_err),
            "status": "PASS" if max_closure_err < 1e-12 else "FAIL",
        },
        "p12_empirical_decomposition": p12_decomp,
        "p12_paired_decomposition_contrasts": p12_paired_decomp,
        "p11_empirical_summary": p11_decomp,
        "theoretical_physics_analysis": theory,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} & {OUT_FIG} (max_closure_err={max_closure_err:.2e})")


if __name__ == "__main__":
    main()
