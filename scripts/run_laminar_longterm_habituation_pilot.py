"""CPU dev pilot for laminar-longterm-habituation (SPEC_v0.1.md).

Runs:
  1. 20-trial smoke check (timing + stationarity).
  2. 60-trial (4 alternating blocks x 15 trials) continuous non-reset pilot across
     LT_HAB_DEV_SEEDS_3 = [12301, 12302, 12303] and all 4 arms:
       Full, C0_FastOnly, C1_NoPlasticity, C2_RandomOnly.
  3. Repeat-run determinism check on seed=12301 (max_rel_diff == 0.0).
  4. Saves JSON receipt + V0-V3 Okabe-Ito diagnostic PNGs.

Confirmatory seeds LT_HAB_CONF_SEEDS_8_LOCKED = [12327..12334] are NEVER executed.
"""
from __future__ import annotations

import json
import os
import pathlib
import resource
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import jaxfne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jomission.fixation_oglo.longterm_habituation import (
    LAYER_NAMES,
    LT_HAB_CONF_SEEDS_8_LOCKED,
    LT_HAB_DEV_SEEDS_3,
    LongTermHabConfig,
    generate_multiblock_stream,
    run_continuous_lthab_stream,
    run_lthab_arm_metrics,
    validate_lthab_dev_seeds,
)

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERM = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_GREY = "#555555"

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "works" / "fixation-oglo" / "data" / "laminar_longterm_habituation_pilot_v1.json"
FIG_DIR = ROOT / "docs" / "subprojects" / "laminar-longterm-habituation" / "figures"


def _make_v0_schematic(out_path: pathlib.Path, cfg: LongTermHabConfig) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 3.6), dpi=150)
    tiers = [
        ("Tier 4: Homeostatic (HDP)", cfg.tau_hdp_s, cfg.tau_hdp_s, OI_PURPLE),
        ("Tier 4: Predictive plasticity (w_slow)", cfg.tau_plast_s, cfg.tau_plast_s, OI_VERM),
        ("Tier 3: SFA / block habituation (h_hab)", cfg.tau_hab_s, cfg.tau_hab_s, OI_ORANGE),
        ("Tier 2: Contextual / IOI cascade", cfg.tau_ctx_ms * 1e-3, cfg.tau_ctx_ms * 1e-3, OI_GREEN),
        ("Tier 1: Fast STD", cfg.tau_std_ms * 1e-3, cfg.tau_std_ms * 1e-3, OI_BLUE),
        ("Fast membrane / PV", cfg.tau_pv_ms * 1e-3, cfg.tau_e_ms * 1e-3, OI_GREY),
    ]
    ys = np.arange(len(tiers))
    for i, (label, lo, hi, color) in enumerate(tiers):
        if abs(hi - lo) < 1e-6:
            ax.plot([lo], [i], "o", color=color, markersize=10, zorder=4)
            ax.hlines(i, lo * 0.65, lo * 1.5, color=color, linewidth=3.5, alpha=0.35)
        else:
            ax.hlines(i, lo, hi, color=color, linewidth=7, zorder=3)
            ax.plot([lo, hi], [i, i], "o", color=color, markersize=6, zorder=4)
        ax.text(hi * 1.25 if hi < 90 else hi * 0.58, i, f"{hi:.3g} s" if hi >= 0.5 else f"{lo*1e3:.0f}–{hi*1e3:.0f} ms",
                va="center", ha="left" if hi < 90 else "right", fontsize=8, color=color, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(5e-3, 300.0)
    ax.set_yticks(ys)
    ax.set_yticklabels([t[0] for t in tiers], fontsize=8.5)
    ax.set_xlabel("Time constant (s, log scale)", fontsize=9)
    ax.set_title("V0: Four-Timescale Continuous Laminar Hierarchy", fontsize=10, fontweight="bold", pad=10)
    ax.grid(True, which="major", axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _make_v1_initial_1s(out_path: pathlib.Path, res_full: dict, cfg: LongTermHabConfig) -> None:
    dt_s = cfg.dt_ms * 1e-3
    n_1s = int(round(1.0 / dt_s))
    t_ms = np.arange(n_1s) * cfg.dt_ms
    r_e_1s = res_full["r_e"][:n_1s]  # (200, 7, 3)

    fig, axes = plt.subplots(2, 1, figsize=(8.0, 4.8), dpi=150, sharex=True)
    # Top: heatmap of area x time mean E rate (all 7 areas)
    area_mean = np.mean(r_e_1s, axis=2).T  # (7, 200)
    im = axes[0].imshow(area_mean, aspect="auto", origin="lower", extent=[0, 1000, -0.5, 6.5], cmap="viridis")
    axes[0].axvline(500.0, color="white", linestyle="--", linewidth=1.2)
    axes[0].set_yticks(range(7))
    axes[0].set_yticklabels(cfg.areas, fontsize=8.5)
    axes[0].set_title("V1: Initial 1 s Laminar Activity (seed 12301, Full, 500 ms fixation -> p1 onset)", fontsize=10, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes[0], pad=0.015)
    cbar.set_label("Mean E rate (Hz)", fontsize=8)

    # Bottom: V1 and PFC layer traces (M, S, D)
    for li, (ln, col, ls) in enumerate(zip(LAYER_NAMES, (OI_BLUE, OI_VERM, OI_GREEN), ("-", "--", ":"))):
        axes[1].plot(t_ms, r_e_1s[:, 0, li], color=col, linestyle=ls, linewidth=1.3, label=f"V1 {ln}")
    axes[1].plot(t_ms, np.mean(r_e_1s[:, -1, :], axis=1), color=OI_ORANGE, linewidth=1.8, label="PFC mean")
    axes[1].axvline(500.0, color=OI_GREY, linestyle="--", linewidth=1.0, label="p1 onset")
    axes[1].set_xlabel("Time (ms)", fontsize=9)
    axes[1].set_ylabel("Firing rate (Hz)", fontsize=9)
    axes[1].legend(loc="upper left", ncol=5, fontsize=7.5, frameon=False)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _make_v2_snapshots(out_path: pathlib.Path, res_full: dict, meta: dict, cfg: LongTermHabConfig) -> None:
    trials = meta["trials"]
    snap_idxs = [0, len(trials) // 2, len(trials) - 1]
    snap_labels = ["Early (trial 1, AAAB)", f"Mid (trial {snap_idxs[1]+1}, {trials[snap_idxs[1]]['block_type']})", f"Late (trial {snap_idxs[2]+1}, {trials[snap_idxs[2]]['block_type']})"]

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), dpi=150, sharey=True)
    for ax, ti, title in zip(axes, snap_idxs, snap_labels):
        tr = trials[ti]
        seg = np.mean(res_full["r_e"][tr["t_start"] : tr["t_end"]], axis=2).T  # (7, n_trial)
        dur_s = seg.shape[1] * cfg.dt_ms * 1e-3
        im = ax.imshow(seg, aspect="auto", origin="lower", extent=[0, dur_s, -0.5, 6.5], vmin=3.0, vmax=14.0, cmap="viridis")
        if tr["omit_slot"] is not None:
            om_s = (tr["slot_spans"][tr["omit_slot"]][0] - tr["t_start"]) * cfg.dt_ms * 1e-3
            ax.axvline(om_s, color="#FFFFFF", linestyle="--", linewidth=1.2)
            ax.text(om_s + 0.08, 6.1, "omit", color="white", fontsize=7, fontweight="bold")
        ax.set_title(title, fontsize=8.8, fontweight="bold")
        ax.set_xlabel("Trial time (s)", fontsize=8.5)
    axes[0].set_yticks(range(7))
    axes[0].set_yticklabels(cfg.areas, fontsize=8.5)
    fig.subplots_adjust(left=0.06, right=0.89, bottom=0.15, top=0.83, wspace=0.12)
    cax = fig.add_axes([0.91, 0.15, 0.016, 0.68])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Mean E rate (Hz)", fontsize=8)
    fig.suptitle("V2: Multi-Block Continuous Laminar Snapshots (seed 12301, Full arm, zero resets)", fontsize=10, fontweight="bold", y=0.97)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _make_v3_atlas(out_path: pathlib.Path, res_by_arm_seed1: dict, summary_by_arm: dict, meta: dict) -> None:
    trials = meta["trials"]
    tr_x = np.arange(1, len(trials) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), dpi=150)

    # Panel A: Per-trial mean E rate across Full vs C0_FastOnly vs C2_RandomOnly
    ax = axes[0, 0]
    for arm, col, ls in [("Full", OI_BLUE, "-"), ("C0_FastOnly", OI_GREY, "--"), ("C1_NoPlasticity", OI_ORANGE, ":"), ("C2_RandomOnly", OI_GREEN, "-.")]:
        r_e = res_by_arm_seed1[arm]["r_e"]
        tr_r = np.array([float(np.mean(r_e[tr["t_start"] : tr["t_end"]])) for tr in trials])
        ax.plot(tr_x, tr_r, color=col, linestyle=ls, linewidth=1.5, label=arm)
    for b_edge in range(meta["trials_per_block"], len(trials), meta["trials_per_block"]):
        ax.axvline(b_edge + 0.5, color=OI_GREY, linestyle=":", alpha=0.5)
    ax.set_title("A. Continuous mean rate across blocks (seed 12301)", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Trial index", fontsize=8.5)
    ax.set_ylabel("Mean E rate (Hz)", fontsize=8.5)
    ax.legend(fontsize=7.5, frameon=False, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Slow habituation state h_hab & predictive weight norm
    ax = axes[0, 1]
    h_full = np.array([float(np.mean(res_by_arm_seed1["Full"]["h_hab"][tr["t_start"] : tr["t_end"]])) for tr in trials])
    h_c0 = np.array([float(np.mean(res_by_arm_seed1["C0_FastOnly"]["h_hab"][tr["t_start"] : tr["t_end"]])) for tr in trials])
    w_full = np.array([float(np.mean(np.diag(res_by_arm_seed1["Full"]["w_slow"][tr["t_end"] - 1]))) for tr in trials])
    ax.plot(tr_x, h_full, color=OI_VERM, linewidth=1.7, label="h_hab (Full)")
    ax.plot(tr_x, h_c0, color=OI_GREY, linestyle="--", linewidth=1.2, label="h_hab (C0)")
    ax2 = ax.twinx()
    ax2.plot(tr_x, w_full, color=OI_BLUE, linestyle="-.", linewidth=1.5, label="diag(w_slow) Full")
    ax.set_title("B. Slow tier trajectories (h_hab & w_slow)", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Trial index", fontsize=8.5)
    ax.set_ylabel("Mean h_hab state", fontsize=8.5, color=OI_VERM)
    ax2.set_ylabel("Mean diag(w_slow)", fontsize=8.5, color=OI_BLUE)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, frameon=False, loc="upper left")

    # Panel C: Mean within-block habituation slope across arms (3 dev seeds)
    ax = axes[1, 0]
    arms = ["Full", "C0_FastOnly", "C1_NoPlasticity", "C2_RandomOnly"]
    cols = [OI_BLUE, OI_GREY, OI_ORANGE, OI_GREEN]
    means = [summary_by_arm[a]["hab_slope_mean"] for a in arms]
    sds = [summary_by_arm[a]["hab_slope_sd"] for a in arms]
    xp = np.arange(len(arms))
    ax.bar(xp, means, yerr=sds, color=cols, capsize=4, width=0.62, edgecolor="white")
    ax.axhline(0.0, color=OI_GREY, linewidth=0.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(["Full", "C0\nFastOnly", "C1\nNoPlast", "C2\nRandOnly"], fontsize=8)
    ax.set_ylabel("Slope (Hz / block trial)", fontsize=8.5)
    ax.set_title("C. Within-block habituation slope (mean +/- SD, n=3)", fontsize=9.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel D: T8B constant-gain share (habituation & struct vs rand)
    ax = axes[1, 1]
    t8b_hab = [summary_by_arm[a]["t8b_hab_gain_share_mean"] for a in arms]
    t8b_sr = [summary_by_arm[a]["t8b_sr_gain_share_mean"] for a in arms]
    w = 0.34
    ax.bar(xp - w / 2, t8b_hab, width=w, color=OI_VERM, label="Early->Late hab.")
    ax.bar(xp + w / 2, t8b_sr, width=w, color=OI_PURPLE, label="Struct. vs. Rand.")
    ax.axhline(0.90, color=OI_GREY, linestyle="--", linewidth=1.1, label="Falsifier (0.90)")
    ax.set_xticks(xp)
    ax.set_xticklabels(["Full", "C0\nFastOnly", "C1\nNoPlast", "C2\nRandOnly"], fontsize=8)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Constant-gain share (T8B)", fontsize=8.5)
    ax.set_title("D. LANSA T8B gain-share decomposition (n=3)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.0, frameon=False, loc="upper center", ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("V3: Continuous Multi-Block Habituation Atlas (60 trials, 248 s/seed, dev seeds 12301-12303)", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    validate_lthab_dev_seeds(LT_HAB_DEV_SEEDS_3)
    cfg = LongTermHabConfig(dt_ms=5.0, tau_hab_s=25.0, tau_plast_s=60.0, tau_hdp_s=120.0)

    # 1. Smoke run (20 trials)
    s_smoke, m_smoke = generate_multiblock_stream(
        seed=LT_HAB_DEV_SEEDS_3[0], n_trials=20, block_mode="alternating", trials_per_block=10, dt_ms=5.0
    )
    t_sm = time.perf_counter()
    r_smoke = run_continuous_lthab_stream(LT_HAB_DEV_SEEDS_3[0], s_smoke, cfg, arm="Full")
    smoke_elapsed = time.perf_counter() - t_sm
    smoke_metrics = run_lthab_arm_metrics(r_smoke, m_smoke, cfg)
    print(f"[smoke] 20 trials ({m_smoke['duration_s']:.1f} s sim) in {smoke_elapsed:.2f} s; stationarity_pass={smoke_metrics['stationarity']['stationarity_pass']}")

    # 2. Full 60-trial 3-seed pilot across 4 arms
    n_trials = 60
    trials_per_block = 15
    arms = ("Full", "C0_FastOnly", "C1_NoPlasticity", "C2_RandomOnly")
    per_arm_runs: dict[str, list[dict]] = {a: [] for a in arms}
    res_seed1: dict[str, dict] = {}
    meta_seed1: dict | None = None

    for si, seed in enumerate(LT_HAB_DEV_SEEDS_3):
        st_alt, m_alt = generate_multiblock_stream(
            seed=seed, n_trials=n_trials, block_mode="alternating", trials_per_block=trials_per_block, dt_ms=5.0
        )
        st_rnd, m_rnd = generate_multiblock_stream(
            seed=seed, n_trials=n_trials, block_mode="random_only", trials_per_block=trials_per_block, dt_ms=5.0
        )
        if si == 0:
            meta_seed1 = m_alt
        for arm in arms:
            st, meta = (st_rnd, m_rnd) if arm == "C2_RandomOnly" else (st_alt, m_alt)
            res = run_continuous_lthab_stream(seed, st, cfg, arm=arm)
            met = run_lthab_arm_metrics(res, meta, cfg)
            per_arm_runs[arm].append(met)
            if si == 0:
                res_seed1[arm] = res

    # 3. Bit-exact determinism check (seed 12301, Full)
    st_det, _ = generate_multiblock_stream(
        seed=LT_HAB_DEV_SEEDS_3[0], n_trials=n_trials, block_mode="alternating", trials_per_block=trials_per_block, dt_ms=5.0
    )
    res_det = run_continuous_lthab_stream(LT_HAB_DEV_SEEDS_3[0], st_det, cfg, arm="Full")
    max_abs_diff = float(np.max(np.abs(res_det["r_e"] - res_seed1["Full"]["r_e"])))
    max_rel_diff = float(max_abs_diff / max(1e-9, float(np.max(np.abs(res_seed1["Full"]["r_e"])))))

    summary_by_arm: dict[str, dict] = {}
    for arm in arms:
        runs = per_arm_runs[arm]
        slopes = [r["habituation"]["overall_slope_hz_per_trial"] for r in runs]
        t8b_hab = [r["t8b_habituation"]["gain_share"] for r in runs]
        t8b_sr = [r["block_divergence"]["t8b"]["gain_share"] for r in runs]
        sr_hz = [r["block_divergence"]["struct_minus_rand_hz"] for r in runs]
        ratios = [r["stationarity"]["rate_ratio_late_over_early"] for r in runs]
        summary_by_arm[arm] = {
            "hab_slope_mean": float(np.mean(slopes)),
            "hab_slope_sd": float(np.std(slopes, ddof=1)),
            "struct_minus_rand_hz_mean": float(np.mean(sr_hz)),
            "struct_minus_rand_hz_sd": float(np.std(sr_hz, ddof=1)),
            "t8b_hab_gain_share_mean": float(np.mean(t8b_hab)),
            "t8b_sr_gain_share_mean": float(np.mean(t8b_sr)),
            "t8b_hab_gt_090_flag": bool(np.mean(t8b_hab) > 0.90),
            "t8b_sr_gt_090_flag": bool(np.mean(t8b_sr) > 0.90),
            "rate_ratio_mean": float(np.mean(ratios)),
            "all_stationarity_pass": bool(all(r["stationarity"]["stationarity_pass"] for r in runs)),
            "omit_gate_sel_mean": float(np.mean([r["perturbation"]["omit_gate_selectivity"] for r in runs])),
            "pfc_s_omit_minus_intact_hz_mean": float(np.mean([r["perturbation"]["pfc_s_omit_minus_intact_hz"] for r in runs])),
        }

    # Falsifiers evaluation (SPEC_v0.1.md §4)
    falsifiers = {
        "stationarity_all_pass": bool(all(summary_by_arm[a]["all_stationarity_pass"] for a in arms)),
        "c0_eliminates_slow_hab": bool(
            abs(summary_by_arm["C0_FastOnly"]["hab_slope_mean"]) < abs(summary_by_arm["Full"]["hab_slope_mean"])
        ),
        "t8b_hab_amplitude_modulation_gt_090": bool(summary_by_arm["Full"]["t8b_hab_gt_090_flag"]),
        "t8b_struct_vs_rand_amplitude_modulation_gt_090": bool(summary_by_arm["Full"]["t8b_sr_gt_090_flag"]),
        "repeat_run_bit_exact": bool(max_rel_diff == 0.0),
    }

    # 4. Generate V0-V3 figures
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _make_v0_schematic(FIG_DIR / "V0_timescale_schematic.png", cfg)
    _make_v1_initial_1s(FIG_DIR / "V1_initial_1s_laminar.png", res_seed1["Full"], cfg)
    assert meta_seed1 is not None
    _make_v2_snapshots(FIG_DIR / "V2_multiblock_snapshots.png", res_seed1["Full"], meta_seed1, cfg)
    _make_v3_atlas(FIG_DIR / "V3_continuous_session_atlas.png", res_seed1, summary_by_arm, meta_seed1)

    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    receipt = {
        "schema": "jaxfne_research.laminar_longterm_habituation_pilot.v1",
        "spec": "docs/subprojects/laminar-longterm-habituation/SPEC_v0.1.md",
        "jaxfne_version": jaxfne.__version__,
        "dev_seeds": LT_HAB_DEV_SEEDS_3,
        "lt_hab_conf_seeds_8_locked": LT_HAB_CONF_SEEDS_8_LOCKED,
        "lt_hab_conf_seeds_8_status": "LOCKED_UNEXECUTED",
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
        "config": {
            "dt_ms": cfg.dt_ms,
            "tau_std_ms": cfg.tau_std_ms,
            "tau_ctx_ms": cfg.tau_ctx_ms,
            "tau_hab_s": cfg.tau_hab_s,
            "tau_plast_s": cfg.tau_plast_s,
            "tau_hdp_s": cfg.tau_hdp_s,
            "hab_gain": cfg.hab_gain,
            "eta_plast": cfg.eta_plast,
            "w_max": cfg.w_max,
            "n_trials": n_trials,
            "trials_per_block": trials_per_block,
            "duration_s_per_run": meta_seed1["duration_s"],
        },
        "smoke_20_trials": {
            "elapsed_s": smoke_elapsed,
            "duration_s": m_smoke["duration_s"],
            "stationarity_pass": smoke_metrics["stationarity"]["stationarity_pass"],
        },
        "determinism_repeat_seed_12301": {
            "max_abs_diff": max_abs_diff,
            "max_rel_diff": max_rel_diff,
        },
        "summary_by_arm": summary_by_arm,
        "falsifiers": falsifiers,
        "per_arm_runs": per_arm_runs,
        "elapsed_total_s": float(time.perf_counter() - t_all),
        "peak_rss_mb": peak_rss_mb,
        "figures": [
            "docs/subprojects/laminar-longterm-habituation/figures/V0_timescale_schematic.png",
            "docs/subprojects/laminar-longterm-habituation/figures/V1_initial_1s_laminar.png",
            "docs/subprojects/laminar-longterm-habituation/figures/V2_multiblock_snapshots.png",
            "docs/subprojects/laminar-longterm-habituation/figures/V3_continuous_session_atlas.png",
        ],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[done] wrote {OUT_JSON} in {receipt['elapsed_total_s']:.2f} s; peak_rss={peak_rss_mb:.1f} MB")
    print(json.dumps({"summary_by_arm": summary_by_arm, "falsifiers": falsifiers}, indent=2))


if __name__ == "__main__":
    main()
