"""Single-shot prospective confirmatory runner for laminar-longterm-habituation.

Authorized: HN 2026-12-27.
Protocol sealed prior to execution at HNXJ/jaxfne-research@dev@c79fa037.
Seeds: LT_HAB_CONF_SEEDS_8_LOCKED = [12327..12334] (SINGLE-SHOT; retired after run).
Design: 100 continuous non-reset trials (412.5 s simulated, 4 blocks x 25 trials:
        AAAB / RRRR / BBBA / RRRR; zero state resets, zero oracle flags),
        decouple_surprise_baseline=True (rectified excess over 20 s causal EMA).
"""
from __future__ import annotations

import itertools
import json
import math
import os
import pathlib
import resource
import time
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import jaxfne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

from jomission.fixation_oglo.longterm_habituation import (
    LT_HAB_CONF_SEEDS_8_LOCKED,
    LongTermHabConfig,
    generate_multiblock_stream,
    run_continuous_lthab_stream,
    run_lthab_arm_metrics,
    validate_lthab_conf_seeds,
)

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERM = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_GREY = "#555555"

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "works" / "fixation-oglo" / "data" / "laminar_longterm_habituation_conf_v1.json"
FIG_DIR = ROOT / "docs" / "subprojects" / "laminar-longterm-habituation" / "figures"


def _paired_exact_stats(diffs: np.ndarray, *, alpha: float = 0.05, power: float = 0.80) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    df = n - 1
    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1))
    se_d = float(sd_d / math.sqrt(n)) if sd_d > 0 else 0.0
    t_crit = float(stats.t.isf(alpha / 2.0, df))
    ci95 = [float(mean_d - t_crit * se_d), float(mean_d + t_crit * se_d)]
    if se_d > 0.0:
        t_stat = float(mean_d / se_d)
        p_t = float(2.0 * stats.t.sf(abs(t_stat), df))
        dz = float(mean_d / sd_d)
        t_tost = float(stats.t.isf(0.05, df))
        tost_90 = float(abs(mean_d) + t_tost * se_d)

        def _obj(ncp: float) -> float:
            return float(stats.nct.sf(t_crit, df, ncp) + stats.nct.cdf(-t_crit, df, ncp) - power)

        hi = max(t_crit + 4.0, 2.0)
        while _obj(hi) < 0.0:
            hi *= 2.0
        ncp_star = float(optimize.brentq(_obj, 0.0, hi, xtol=1e-12, rtol=1e-12))
        mde_80 = float(ncp_star * se_d)
    else:
        t_stat = 0.0
        p_t = 1.0
        dz = 0.0
        tost_90 = abs(mean_d)
        mde_80 = 0.0

    # Exact two-sided sign-flip test over all 2^n sign assignments (n=8 -> 256)
    obs_abs = abs(mean_d)
    extreme = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        m = abs(float(np.mean(arr * np.asarray(signs, dtype=np.float64))))
        if m >= obs_abs - 1e-15:
            extreme += 1
        total += 1
    p_sf = float(extreme / total)
    return {
        "n": n,
        "df": df,
        "values": [float(x) for x in arr],
        "mean": mean_d,
        "sd": sd_d,
        "se": se_d,
        "ci95": ci95,
        "t_stat": t_stat,
        "p_t_two_sided": p_t,
        "p_sf_exact": p_sf,
        "cohens_dz": dz,
        "mde_80": mde_80,
        "tost_90_bound": tost_90,
        "n_positive": int(np.sum(arr > 0.0)),
    }


def _holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def _make_v2_conf_snapshots(out_path: pathlib.Path, res_full: dict, meta: dict, cfg: LongTermHabConfig) -> None:
    trials = meta["trials"]
    snap_idxs = [0, len(trials) // 2, len(trials) - 1]
    snap_labels = [
        "Early (trial 1, AAAB)",
        f"Mid (trial {snap_idxs[1]+1}, {trials[snap_idxs[1]]['block_type']})",
        f"Late (trial {snap_idxs[2]+1}, {trials[snap_idxs[2]]['block_type']})",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), dpi=150, sharey=True)
    for ax, ti, title in zip(axes, snap_idxs, snap_labels):
        tr = trials[ti]
        seg = np.mean(res_full["r_e"][tr["t_start"] : tr["t_end"]], axis=2).T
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
    fig.suptitle("V2 (Confirmatory): 100-Trial Continuous Laminar Snapshots (seed 12327, Full)", fontsize=10, fontweight="bold", y=0.97)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _make_v3_conf_atlas(
    out_path: pathlib.Path,
    res_seed1: dict[str, dict],
    summary_by_arm: dict[str, dict],
    contrasts: dict[str, dict],
    holm: dict[str, float],
    meta: dict,
) -> None:
    trials = meta["trials"]
    tr_x = np.arange(1, len(trials) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.0), dpi=150)

    # Panel A: 100-trial continuous mean E rate (seed 12327)
    ax = axes[0, 0]
    for arm, col, ls in [("Full", OI_BLUE, "-"), ("C0_FastOnly", OI_GREY, "--"), ("C1_NoPlasticity", OI_ORANGE, ":"), ("C2_RandomOnly", OI_GREEN, "-.")]:
        r_e = res_seed1[arm]["r_e"]
        tr_r = np.array([float(np.mean(r_e[tr["t_start"] : tr["t_end"]])) for tr in trials])
        ax.plot(tr_x, tr_r, color=col, linestyle=ls, linewidth=1.35, label=arm)
    for b_edge in range(meta["trials_per_block"], len(trials), meta["trials_per_block"]):
        ax.axvline(b_edge + 0.5, color=OI_GREY, linestyle=":", alpha=0.5)
    ax.set_title("A. 100-trial continuous rate (seed 12327, 412.5 s)", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Trial index", fontsize=8.5)
    ax.set_ylabel("Mean E rate (Hz)", fontsize=8.5)
    ax.legend(fontsize=7.3, frameon=False, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Paired n=8 contrast summary (standardized Cohen's dz with direction)
    ax = axes[0, 1]
    labels = [
        ("H1_slope_full_minus_c0", "H1: Slope\n(Full−C0)"),
        ("H2_sr_full_minus_c0", "H2: S−R div.\n(Full−C0)"),
        ("H3_slope_full_minus_c2", "H3: Slope\n(Full−C2)"),
        ("H4_pfc_omit_full_vs_0", "H4: PFC omit\n(Full vs 0)"),
        ("H5_t8b_sr_full_minus_c1", "H5: T8B S−R\n(Full−C1)"),
    ]
    yp = np.arange(len(labels))[::-1]
    for y_i, (key, lbl) in zip(yp, labels):
        c = contrasts[key]
        col = OI_BLUE if holm[key] < 0.05 else OI_VERM
        dz = c["cohens_dz"]
        ax.barh(y_i, dz, height=0.56, color=col, alpha=0.88)
        if dz >= 0:
            x_txt, ha = dz + 0.8, "left"
        elif abs(dz) > 10.0:
            x_txt, ha = 0.8, "left"
        else:
            x_txt, ha = dz - 0.8, "right"
        ax.text(x_txt, y_i, f"dz={dz:+.2f} (pH={holm[key]:.3f})", va="center", ha=ha, fontsize=6.7, color=col, fontweight="bold")
    ax.axvline(0.0, color=OI_GREY, linewidth=0.9)
    ax.set_yticks(yp)
    ax.set_yticklabels([l[1] for l in labels], fontsize=7.6)
    ax.set_xlabel("Paired Cohen's dz (n = 8 seeds)", fontsize=8.5)
    lim = max(abs(contrasts[k]["cohens_dz"]) for k, _ in labels) + 16.0
    ax.set_xlim(-lim, lim)
    ax.set_title("B. Confirmatory contrasts (blue: p_Holm<0.05)", fontsize=9.2, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Within-block habituation slope across arms (n=8)
    ax = axes[1, 0]
    arms = ["Full", "C0_FastOnly", "C1_NoPlasticity", "C2_RandomOnly"]
    cols = [OI_BLUE, OI_GREY, OI_ORANGE, OI_GREEN]
    xp = np.arange(len(arms))
    means = [summary_by_arm[a]["hab_slope_mean"] for a in arms]
    sds = [summary_by_arm[a]["hab_slope_sd"] for a in arms]
    ax.bar(xp, means, yerr=sds, color=cols, capsize=4, width=0.62, edgecolor="white")
    ax.axhline(0.0, color=OI_GREY, linewidth=0.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(["Full", "C0\nFastOnly", "C1\nNoPlast", "C2\nRandOnly"], fontsize=8)
    ax.set_ylabel("Slope (Hz / block trial)", fontsize=8.5)
    ax.set_title("C. Within-block habituation slope (mean ± SD, n=8)", fontsize=9.2, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel D: T8B gain-share decomposition (n=8)
    ax = axes[1, 1]
    t8b_hab = [summary_by_arm[a]["t8b_hab_gain_share_mean"] for a in arms]
    t8b_sr = [summary_by_arm[a]["t8b_sr_gain_share_mean"] for a in arms]
    w = 0.34
    ax.bar(xp - w / 2, t8b_hab, width=w, color=OI_VERM, label="Early→Late hab.")
    ax.bar(xp + w / 2, t8b_sr, width=w, color=OI_PURPLE, label="Struct. vs. Rand.")
    ax.axhline(0.90, color=OI_GREY, linestyle="--", linewidth=1.1, label="Falsifier (0.90)")
    ax.set_xticks(xp)
    ax.set_xticklabels(["Full", "C0\nFastOnly", "C1\nNoPlast", "C2\nRandOnly"], fontsize=8)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Constant-gain share (T8B)", fontsize=8.5)
    ax.set_title("D. LANSA T8B gain-share decomposition (n=8)", fontsize=9.2, fontweight="bold")
    ax.legend(fontsize=7.0, frameon=False, loc="upper center", ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("V3 (Confirmatory): 4-Timescale Continuous Habituation Atlas (n=8 seeds 12327–12334, 412.5 s/seed)", fontsize=10.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    seeds = list(LT_HAB_CONF_SEEDS_8_LOCKED)
    validate_lthab_conf_seeds(seeds)

    cfg = LongTermHabConfig(
        dt_ms=5.0,
        tau_hab_s=25.0,
        tau_plast_s=60.0,
        tau_hdp_s=120.0,
        decouple_surprise_baseline=True,
        tau_surp_base_s=20.0,
    )
    n_trials = 100
    trials_per_block = 25
    arms = ("Full", "C0_FastOnly", "C1_NoPlasticity", "C2_RandomOnly")
    per_arm_runs: dict[str, list[dict]] = {a: [] for a in arms}
    res_seed1: dict[str, dict] = {}
    meta_seed1: dict | None = None

    for si, seed in enumerate(seeds):
        st_alt, m_alt = generate_multiblock_stream(
            seed=seed,
            n_trials=n_trials,
            block_mode="alternating",
            trials_per_block=trials_per_block,
            dt_ms=5.0,
            allow_confirmatory=True,
        )
        st_rnd, m_rnd = generate_multiblock_stream(
            seed=seed,
            n_trials=n_trials,
            block_mode="random_only",
            trials_per_block=trials_per_block,
            dt_ms=5.0,
            allow_confirmatory=True,
        )
        if si == 0:
            meta_seed1 = m_alt
        for arm in arms:
            st, meta = (st_rnd, m_rnd) if arm == "C2_RandomOnly" else (st_alt, m_alt)
            res = run_continuous_lthab_stream(seed, st, cfg, arm=arm, allow_confirmatory=True)
            met = run_lthab_arm_metrics(res, meta, cfg)
            per_arm_runs[arm].append(met)
            if si == 0:
                res_seed1[arm] = res

    # Bit-exact determinism check on seed=12327 (Full)
    st_det, _ = generate_multiblock_stream(
        seed=seeds[0],
        n_trials=n_trials,
        block_mode="alternating",
        trials_per_block=trials_per_block,
        dt_ms=5.0,
        allow_confirmatory=True,
    )
    res_det = run_continuous_lthab_stream(seeds[0], st_det, cfg, arm="Full", allow_confirmatory=True)
    max_abs_diff = float(np.max(np.abs(res_det["r_e"] - res_seed1["Full"]["r_e"])))
    max_rel_diff = float(max_abs_diff / max(1e-9, float(np.max(np.abs(res_seed1["Full"]["r_e"])))))

    summary_by_arm: dict[str, dict] = {}
    for arm in arms:
        runs = per_arm_runs[arm]
        slopes = [r["habituation"]["overall_slope_hz_per_trial"] for r in runs]
        sr_hz = [r["block_divergence"]["struct_minus_rand_hz"] for r in runs]
        t8b_hab = [r["t8b_habituation"]["gain_share"] for r in runs]
        t8b_sr = [r["block_divergence"]["t8b"]["gain_share"] for r in runs]
        ratios = [r["stationarity"]["rate_ratio_late_over_early"] for r in runs]
        omit_pfc = [r["perturbation"]["pfc_s_omit_minus_intact_hz"] for r in runs]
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
            "pfc_s_omit_minus_intact_hz_mean": float(np.mean(omit_pfc)),
            "pfc_s_omit_minus_intact_hz_sd": float(np.std(omit_pfc, ddof=1)),
        }

    # Exact paired n=8 confirmatory contrasts (H1..H5)
    f_sl = np.array([r["habituation"]["overall_slope_hz_per_trial"] for r in per_arm_runs["Full"]])
    c0_sl = np.array([r["habituation"]["overall_slope_hz_per_trial"] for r in per_arm_runs["C0_FastOnly"]])
    c2_sl = np.array([r["habituation"]["overall_slope_hz_per_trial"] for r in per_arm_runs["C2_RandomOnly"]])
    f_sr = np.array([r["block_divergence"]["struct_minus_rand_hz"] for r in per_arm_runs["Full"]])
    c0_sr = np.array([r["block_divergence"]["struct_minus_rand_hz"] for r in per_arm_runs["C0_FastOnly"]])
    f_omit = np.array([r["perturbation"]["pfc_s_omit_minus_intact_hz"] for r in per_arm_runs["Full"]])
    f_t8b_sr = np.array([r["block_divergence"]["t8b"]["gain_share"] for r in per_arm_runs["Full"]])
    c1_t8b_sr = np.array([r["block_divergence"]["t8b"]["gain_share"] for r in per_arm_runs["C1_NoPlasticity"]])

    contrasts = {
        "H1_slope_full_minus_c0": _paired_exact_stats(f_sl - c0_sl),
        "H2_sr_full_minus_c0": _paired_exact_stats(f_sr - c0_sr),
        "H3_slope_full_minus_c2": _paired_exact_stats(f_sl - c2_sl),
        "H4_pfc_omit_full_vs_0": _paired_exact_stats(f_omit),
        "H5_t8b_sr_full_minus_c1": _paired_exact_stats(f_t8b_sr - c1_t8b_sr),
    }
    holm_sf = _holm_bonferroni({k: v["p_sf_exact"] for k, v in contrasts.items()})
    holm_t = _holm_bonferroni({k: v["p_t_two_sided"] for k, v in contrasts.items()})
    for k in contrasts:
        contrasts[k]["p_sf_holm"] = holm_sf[k]
        contrasts[k]["p_t_holm"] = holm_t[k]

    falsifiers = {
        "stationarity_all_pass": bool(all(summary_by_arm[a]["all_stationarity_pass"] for a in arms)),
        "c0_eliminates_slow_hab": bool(
            abs(summary_by_arm["C0_FastOnly"]["hab_slope_mean"]) < abs(summary_by_arm["Full"]["hab_slope_mean"])
        ),
        "h1_slope_full_vs_c0_holm_lt_005": bool(holm_sf["H1_slope_full_minus_c0"] < 0.05),
        "h2_sr_full_vs_c0_holm_lt_005": bool(holm_sf["H2_sr_full_minus_c0"] < 0.05),
        "h3_slope_full_vs_c2_holm_lt_005": bool(holm_sf["H3_slope_full_minus_c2"] < 0.05),
        "h4_pfc_omit_full_vs_0_holm_lt_005": bool(holm_sf["H4_pfc_omit_full_vs_0"] < 0.05),
        "h5_t8b_sr_full_vs_c1_holm_lt_005": bool(holm_sf["H5_t8b_sr_full_minus_c1"] < 0.05),
        "t8b_hab_amplitude_modulation_gt_090": bool(summary_by_arm["Full"]["t8b_hab_gt_090_flag"]),
        "t8b_struct_vs_rand_amplitude_modulation_gt_090": bool(summary_by_arm["Full"]["t8b_sr_gt_090_flag"]),
        "repeat_run_bit_exact": bool(max_rel_diff == 0.0),
    }

    assert meta_seed1 is not None
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _make_v2_conf_snapshots(FIG_DIR / "V2_conf_multiblock_snapshots.png", res_seed1["Full"], meta_seed1, cfg)
    _make_v3_conf_atlas(FIG_DIR / "V3_conf_session_atlas.png", res_seed1, summary_by_arm, contrasts, holm_sf, meta_seed1)

    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    receipt = {
        "schema": "jaxfne_research.laminar_longterm_habituation_conf.v1",
        "spec": "docs/subprojects/laminar-longterm-habituation/SPEC_v0.1.md",
        "protocol_sealed_commit": "c79fa037a07d2ce6752440e54ed7c402751a3f66",
        "owner_authorization": "HN 2026-12-27",
        "jaxfne_version": jaxfne.__version__,
        "conf_seeds": seeds,
        "lt_hab_conf_seeds_8_status": "EXECUTED_RETIRED_SINGLE_SHOT",
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
        "config": {
            "dt_ms": cfg.dt_ms,
            "tau_std_ms": cfg.tau_std_ms,
            "tau_ctx_ms": cfg.tau_ctx_ms,
            "tau_hab_s": cfg.tau_hab_s,
            "tau_plast_s": cfg.tau_plast_s,
            "tau_hdp_s": cfg.tau_hdp_s,
            "decouple_surprise_baseline": cfg.decouple_surprise_baseline,
            "tau_surp_base_s": cfg.tau_surp_base_s,
            "n_trials": n_trials,
            "trials_per_block": trials_per_block,
            "duration_s_per_run": meta_seed1["duration_s"],
        },
        "determinism_repeat_seed_12327": {
            "max_abs_diff": max_abs_diff,
            "max_rel_diff": max_rel_diff,
        },
        "summary_by_arm": summary_by_arm,
        "paired_contrasts_n8": contrasts,
        "falsifiers": falsifiers,
        "elapsed_total_s": float(time.perf_counter() - t_all),
        "peak_rss_mb": peak_rss_mb,
        "figures": [
            "docs/subprojects/laminar-longterm-habituation/figures/V2_conf_multiblock_snapshots.png",
            "docs/subprojects/laminar-longterm-habituation/figures/V3_conf_session_atlas.png",
        ],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[done] wrote {OUT_JSON} in {receipt['elapsed_total_s']:.2f} s; peak_rss={peak_rss_mb:.1f} MB")
    print(json.dumps({"summary_by_arm": summary_by_arm, "contrasts": contrasts, "falsifiers": falsifiers}, indent=2))


if __name__ == "__main__":
    main()
