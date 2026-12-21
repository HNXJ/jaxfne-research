#!/usr/bin/env python3
"""Build Figures 9 and 10 for SCI-PROPOFOL-MULTISCALE v2 (residual-driven discovery)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results" / "propofol"
PAPER_FIG_DIR = REPO_ROOT / "paper" / "jomission_propofol_multiscale" / "figures"

plt.rcParams.update({
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def build_fig9() -> None:
    v1 = json.loads((RES_DIR / "propofol_empirical_calibration_v1.json").read_text())
    v2 = json.loads((RES_DIR / "propofol_v2_mechanistic_discovery_v1.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8))
    fig.subplots_adjust(hspace=0.36, wspace=0.30, left=0.07, right=0.97, top=0.93, bottom=0.09)

    # Panel A: Held-out Part C area-mean firing-rate trajectory (obs vs v1 vs v2)
    ax = axes[0, 0]
    v2_ho = v2["action1_silencing_repair"]["partition_c_chrono_70_30"]["heldout_metrics"]
    v1_ho = v1["partition_c_chrono_70_30"]["heldout_metrics"]
    tv = np.asarray(v2_ho["timevec_s"], dtype=np.float64) / 60.0
    obs_m = np.nanmean(np.asarray(v2_ho["mean_obs_traj"], dtype=np.float64), axis=1)
    obs_sd = np.nanmean(np.asarray(v2_ho["sd_obs_traj"], dtype=np.float64), axis=1)
    v1_m = np.nanmean(np.asarray(v1_ho["mean_pred_traj"], dtype=np.float64), axis=1)
    v2_m = np.nanmean(np.asarray(v2_ho["mean_pred_traj"], dtype=np.float64), axis=1)

    ax.fill_between(tv, np.maximum(0.0, obs_m - obs_sd), obs_m + obs_sd, color="#9aa0a6", alpha=0.25, label="Empirical ±1 SD")
    ax.plot(tv, obs_m, color="#202124", lw=1.8, label="Bastos (2021) held-out")
    ax.plot(tv, v1_m, color="#d95f02", lw=1.6, ls="--", label="v1 sigmoid (R²=0.598)")
    ax.plot(tv, v2_m, color="#1b9e77", lw=2.0, label="v2 tonic GABA_A (R²=0.757)")
    ax.axvline(0.0, color="#666666", lw=0.9, ls=":")
    ax.set_xlabel("Time relative to LOC (min)")
    ax.set_ylabel("Mean cortical firing rate (Hz)")
    ax.set_title("A. Held-Out 4-Area Firing-Rate Trajectory (70/30 Split)")
    ax.legend(frameon=False, loc="upper right")

    # Panel B: Regional silencing depth (dB)
    ax = axes[0, 1]
    areas = ("PFC", "FEF", "PPC", "STG")
    x = np.arange(len(areas))
    w = 0.26
    obs_db = [v2_ho["per_area"][a]["obs_suppression_dB"] for a in areas]
    v1_db = [v1_ho["per_area"][a]["pred_suppression_dB"] for a in areas]
    v2_db = [v2_ho["per_area"][a]["pred_suppression_dB"] for a in areas]
    ax.bar(x - w, obs_db, w, color="#202124", label="Empirical")
    ax.bar(x, v1_db, w, color="#d95f02", label="v1 sigmoid floor")
    ax.bar(x + w, v2_db, w, color="#1b9e77", label="v2 tonic GABA_A")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(areas)
    ax.set_ylabel("LOC / Awake suppression (dB)")
    ax.set_title("B. Regional Silencing Floor Repair")
    ax.set_ylim(-14.5, 1.0)
    ax.legend(frameon=False, loc="lower left")

    # Panel C: DBS audit — Full [120,900] vs strictly pre-DBS coherence delta across 5 bands
    ax = axes[1, 0]
    bands = ("slow_0p5_4", "theta_4_8", "alpha_8_14", "beta_14_30", "gamma_40_80")
    blabels = ("Slow\n0.5–4", "Theta\n4–8", "Alpha\n8–14", "Beta\n14–30", "Gamma\n40–80")
    xb = np.arange(len(bands))
    wb = 0.34
    full_t = v2["dbs_coherence_audit_21_sessions"]["full_loc_120_900_targets"]["bands"]
    pre_t = v2["dbs_coherence_audit_21_sessions"]["pre_dbs_loc_targets"]["bands"]
    f_vals = [full_t[b]["delta_mean"] for b in bands]
    f_sem = [full_t[b]["delta_sem"] for b in bands]
    p_vals = [pre_t[b]["delta_mean"] for b in bands]
    p_sem = [pre_t[b]["delta_sem"] for b in bands]
    ax.bar(xb - wb / 2, f_vals, wb, yerr=f_sem, capsize=2.5, color="#377eb8", label="Full LOC [120, 900] s")
    ax.bar(xb + wb / 2, p_vals, wb, yerr=p_sem, capsize=2.5, color="#4daf4a", label="Strictly pre-DBS")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels(blabels)
    ax.set_ylabel("LOC − Awake coherence (Δ)")
    ax.set_title("C. DBS Timing Audit (21 Coherence Sessions)")
    ax.legend(frameon=False, loc="upper right")

    # Panel D: Competing M0..M4 model ladder (held-out slow-wave coherence delta vs empirical)
    ax = axes[1, 1]
    ladder = v2["actions2_4_m0_m4_ladder"]["models"]
    mids = ("M0", "M1", "M2", "M3", "M4")
    xm = np.arange(len(mids))
    dsw = [ladder[m]["heldout_delta_slow_wave_mean"] for m in mids]
    dsw_sd = [ladder[m]["heldout_delta_slow_wave_sd"] for m in mids]
    colors = ["#7f7f7f", "#e6ab02", "#7570b3", "#2b8cbe", "#d95f02"]
    bars = ax.bar(xm, dsw, 0.56, yerr=dsw_sd, capsize=3.0, color=colors)
    emp_sw = pre_t["slow_0p5_4"]["delta_mean"]
    ax.axhline(emp_sw, color="#202124", lw=1.4, ls="--", label=f"Empirical pre-DBS (+{emp_sw:.4f})")
    ax.axhline(0.0, color="#666666", lw=0.8)
    for idx, m in enumerate(mids):
        sse = ladder[m]["heldout_sse_norm_mean"]
        y_txt = max(dsw[idx], 0.0) + dsw_sd[idx] + 0.012
        ax.text(xm[idx], y_txt, f"SSE\n{sse:.0f}", ha="center", va="bottom", fontsize=7.0, color="#333333")
    ax.set_xticks(xm)
    ax.set_xticklabels(("M0\nIndep.", "M1\nShared OU", "M2\nCort. rec.", "M3\nOpen TC", "M4\nClosed TC"))
    ax.set_ylabel("Held-out slow-wave Δ coherence")
    ax.set_title("D. Competing M0–M4 Ladder (5 Unseen Seeds)")
    y_hi = max(max(dsw[idx], 0.0) + dsw_sd[idx] for idx in range(len(mids))) + 0.085
    ax.set_ylim(-0.08, max(0.22, y_hi))
    ax.legend(frameon=False, loc="upper right", fontsize=7.2)

    fig.suptitle("SCI-PROPOFOL-MULTISCALE v2: Tonic GABA_A Silencing Repair & M0–M4 Coherence Ladder", fontsize=11.0, fontweight="bold")
    out1 = RES_DIR / "fig9_v2_silencing_and_m0_m4_coherence_ladder.png"
    fig.savefig(out1)
    shutil.copy2(out1, PAPER_FIG_DIR / out1.name)
    plt.close(fig)
    print(f"WROTE {out1}")


def build_fig10() -> None:
    bd = json.loads((RES_DIR / "propofol_v2_bootstrap_and_dosing_v1.json").read_text())
    wf = json.loads((RES_DIR / "propofol_v2_agentic_workflow_comparison_v1.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8))
    fig.subplots_adjust(hspace=0.38, wspace=0.32, left=0.09, right=0.97, top=0.93, bottom=0.10)

    # Panel A: Profile likelihood curves for key params (identifiable vs flat)
    ax = axes[0, 0]
    prof = bd["profile_likelihood_1d"]["parameters"]
    for k, lbl, col in (
        ("ec50_ug_ml", "EC50 (identifiable)", "#1b9e77"),
        ("nmm_lambda_max_add", "λ_max^add (flat / non-ident.)", "#d95f02"),
        ("g_tonic_max", "g_tonic,max (1-sided bound)", "#7570b3"),
        ("hill_n", "Hill n (upper bound)", "#377eb8"),
    ):
        g = np.asarray(prof[k]["grid"], dtype=np.float64)
        gn = (g - g.min()) / max(g.max() - g.min(), 1e-12)
        dn = np.asarray(prof[k]["delta_nll"], dtype=np.float64)
        ax.plot(gn, np.minimum(dn, 25.0), lw=2.0, marker="o", ms=3.5, color=col, label=lbl)
    ax.axhline(1.9207, color="#202124", lw=1.1, ls="--", label="95% PL threshold (ΔNLL=1.92)")
    ax.set_xlabel("Normalized parameter grid position [0, 1]")
    ax.set_ylabel("Profile ΔNLL (capped at 25)")
    ax.set_title("A. 1D Profile-Likelihood Practical Identifiability")
    ax.set_ylim(-0.8, 26.8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", framealpha=0.92, loc="center left", bbox_to_anchor=(0.02, 0.46), fontsize=6.8)

    # Panel B: 3-way uncertainty variance shares across P1..P6 (max suppression dB)
    ax = axes[0, 1]
    protos = list(bd["dosing_p1_p6_3way_decomposition"]["protocols"].keys())
    plbls = [p.split("_")[0] for p in protos]
    vp = np.array([bd["dosing_p1_p6_3way_decomposition"]["protocols"][p]["max_suppression_dB"]["variance_shares"]["param"] for p in protos])
    vs = np.array([bd["dosing_p1_p6_3way_decomposition"]["protocols"][p]["max_suppression_dB"]["variance_shares"]["structural"] for p in protos])
    vk = np.array([bd["dosing_p1_p6_3way_decomposition"]["protocols"][p]["max_suppression_dB"]["variance_shares"]["pk_schedule"] for p in protos])
    xp = np.arange(len(protos))
    ax.bar(xp, vp * 100.0, 0.62, color="#1b9e77", label="Parameter (B=50 L-BFGS-B)")
    ax.bar(xp, vs * 100.0, 0.62, bottom=vp * 100.0, color="#7570b3", label="Structural (M0–M4)")
    ax.bar(xp, vk * 100.0, 0.62, bottom=(vp + vs) * 100.0, color="#d95f02", label="PK / nominal schedule (±25%)")
    ax.set_xticks(xp)
    ax.set_xticklabels(plbls)
    ax.set_ylabel("Variance share (%)")
    ax.set_ylim(0, 128)
    ax.set_title("B. P1–P6 Suppression Uncertainty Decomposition")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.9, bbox_to_anchor=(0.5, 0.995))

    # Panel C: 3-arm workflow comparison (held-out RMSE & R^2)
    ax = axes[1, 0]
    arms = wf["arms"]
    albls = ("Arm 1\nLegacy proto", "Arm 2\nv1 uncriticized", "Arm 3\nv2 dual-gate")
    xa = np.arange(3)
    rmses = [a["heldout_fr_rmse_hz"] for a in arms]
    r2s = [a["heldout_fr_r2"] for a in arms]
    wa = 0.34
    b1 = ax.bar(xa - wa / 2, rmses, wa, color="#e7298a", label="Held-out RMSE (Hz)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar(xa + wa / 2, r2s, wa, color="#1b9e77", label="Held-out R²")
    ax.set_xticks(xa)
    ax.set_xticklabels(albls)
    ax.set_ylabel("RMSE (Hz)", color="#e7298a")
    ax2.set_ylabel("R²", color="#1b9e77")
    ax.set_ylim(0, 3.6)
    ax2.set_ylim(0, 1.0)
    ax.set_title("C. 3-Arm Workflow Held-Out Accuracy")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper right", fontsize=7.2)

    # Panel D: 9-defect detection ledger heatmap
    ax = axes[1, 1]
    ledger = wf["defect_ledger"]
    mat = np.array([[1 if row["arm1"] else 0, 1 if row["arm2"] else 0, 1 if row["arm3"] else 0] for row in ledger], dtype=np.float64)
    im = ax.imshow(mat, cmap="YlGn", vmin=0.0, vmax=1.2, aspect="auto")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(("Arm 1\n(0/9)", "Arm 2\n(3/9)", "Arm 3\n(9/9)"))
    ax.set_yticks(np.arange(len(ledger)))
    ax.set_yticklabels([f"{row['id']}" for row in ledger])
    for r in range(len(ledger)):
        for c in range(3):
            txt = "✓" if mat[r, c] > 0.5 else "✗"
            ax.text(c, r, txt, ha="center", va="center", fontsize=9.0, color="#111111" if mat[r, c] > 0.5 else "#888888")
    ax.set_title("D. Scientific & Numerical Defect Ledger (D1–D9)")

    fig.suptitle("SCI-PROPOFOL-MULTISCALE v2: Identifiability, Decomposed Dosing & Workflow Benchmark", fontsize=11.0, fontweight="bold")
    out2 = RES_DIR / "fig10_v2_decomposed_dosing_and_workflow.png"
    fig.savefig(out2)
    shutil.copy2(out2, PAPER_FIG_DIR / out2.name)
    plt.close(fig)
    print(f"WROTE {out2}")


if __name__ == "__main__":
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_fig9()
    build_fig10()
