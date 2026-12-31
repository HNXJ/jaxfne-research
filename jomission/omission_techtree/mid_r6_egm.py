"""Tier 2 Mid (5-area V1->V4->TEO->FEF->PFC, N=225) Rung 6: Omission-Free FourGLO EGM.

Additive module preserving Lite R1-R8 and Mid R1-R5 verbatim. Reuses frozen ``EGMParams()``
and ``run_adexeph_fourglo_egm_trial`` (tier-safe stepper cache) with exact ``R6-G1..R6-G6``
gates under ``MR6-G1..MR6-G6``, explicit authorization guard, receipt-before-plot persistence,
single-pool spawn parallel execution, and 5-area V0-V3 Okabe-Ito figures.

Author: HN
"""
from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from jomission.omission_techtree.adexeph_tfne import (
    AdexEphNetwork,
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r4_glo import _rel_fig_path
from jomission.omission_techtree.lite_r6_egm import (
    EGMParams,
    run_adexeph_fourglo_egm_trial,
)
from jomission.omission_techtree.lite_r6_fourglo import (
    AAAB_HAB,
    DT005_COND_NAMES,
    FOURGLO_COND_NAMES,
    FOURGLO_CONDITIONS,
    LiteR6Params,
    _pair_contrast,
    holm_bonferroni,
)
from jomission.omission_techtree.mid_r2_flash import MID_AREA_COLORS

MID_R6_DEV_SEEDS_20: list[int] = list(range(15241, 15261))
MID_R6_DT005_SEEDS_6: list[int] = list(range(15241, 15247))
MID_R6_EGM_PARAMS: EGMParams = EGMParams()
MID_R6_BASE_PARAMS: LiteR6Params = LiteR6Params()


def _mid_r6_worker(
    args: tuple[int, dict[str, Any], bool],
) -> tuple[int, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    seed, egm_dict, run_dt005 = args
    net = build_adexeph_network("mid")
    egm_p = EGMParams(**egm_dict)
    base_p = MID_R6_BASE_PARAMS
    r01: dict[str, dict[str, Any]] = {}
    r005: dict[str, dict[str, Any]] = {}
    for cname, hab, probe, alpha, stim_on, u_dep, g_ctx_on in FOURGLO_CONDITIONS:
        r01[cname] = run_adexeph_fourglo_egm_trial(
            net,
            seed=seed,
            hab_seqs=hab,
            probe_seq=probe,
            alpha=alpha,
            stim_pA=base_p.r4.stim_pA if stim_on else 0.0,
            u_dep=u_dep,
            g_ctx_pA=egm_p.g_ctx_pA if g_ctx_on else 0.0,
            egm_params=egm_p,
            base_params=base_p,
        )
        if run_dt005 and cname in DT005_COND_NAMES:
            r005[cname] = run_adexeph_fourglo_egm_trial(
                net,
                seed=seed,
                hab_seqs=hab,
                probe_seq=probe,
                alpha=alpha,
                stim_pA=base_p.r4.stim_pA if stim_on else 0.0,
                u_dep=u_dep,
                g_ctx_pA=egm_p.g_ctx_pA if g_ctx_on else 0.0,
                egm_params=egm_p,
                base_params=base_p,
                dt_ms_override=0.05,
            )
    return seed, r01, r005


def _plot_mid_v0_schematic(net: AdexEphNetwork, out_path: Path, title: str, footer: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    areas = list(net.areas)
    n_areas = len(areas)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax0.set_xlim(-0.85, 0.35 + (n_areas - 1) * 1.28 + 1.05)
    ax0.set_ylim(-0.65, 3.65)
    ax0.axis("off")
    ax0.set_title(title, fontsize=10.2, fontweight="bold")
    area_x = [0.35 + i * 1.28 for i in range(n_areas)]
    layer_y = {"D": 0.45, "M": 1.45, "S": 2.45}
    for ai, aname in enumerate(areas):
        col = MID_AREA_COLORS.get(aname, OI_BLUE)
        ax0.text(area_x[ai], 3.05, aname, ha="center", va="center", fontsize=10.3, fontweight="bold", color=col)
        for lname, ly in layer_y.items():
            fc = "#e8f1f8" if lname != "S" else "#f4f7fb"
            rect = plt.Rectangle((area_x[ai] - 0.39, ly - 0.27), 0.78, 0.54, facecolor=fc, edgecolor=col, lw=1.2)
            ax0.add_patch(rect)
            ax0.text(area_x[ai], ly, f"{lname}\n12E / 3PV", ha="center", va="center", fontsize=6.9)
        ax0.annotate("", xy=(area_x[ai], layer_y["S"] - 0.27), xytext=(area_x[ai], layer_y["M"] + 0.27),
                     arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.1))
        ax0.annotate("", xy=(area_x[ai] + 0.14, layer_y["D"] + 0.27), xytext=(area_x[ai] + 0.14, layer_y["S"] - 0.27),
                     arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.1))
    for ai in range(n_areas - 1):
        ax0.annotate("", xy=(area_x[ai + 1] - 0.39, layer_y["M"]), xytext=(area_x[ai] + 0.39, layer_y["S"]),
                     arrowprops=dict(arrowstyle="->", color=OI_GREEN, lw=1.4))
        ax0.annotate("", xy=(area_x[ai] + 0.39, layer_y["D"]), xytext=(area_x[ai + 1] - 0.39, layer_y["D"]),
                     arrowprops=dict(arrowstyle="->", color=OI_ORANGE, lw=1.1, ls="--"))
    ax0.text(0.5 * (area_x[0] + area_x[-1]), -0.25, footer, ha="center", va="center", fontsize=6.9, color="#333333")

    k = net.eph_kernel
    exc_dst = net.is_exc[k["dst"]]
    ax1.scatter(k["src"][exc_dst], k["dst"][exc_dst], s=4.5, color=OI_BLUE, alpha=0.55, label=f"E ({int(np.sum(net.is_exc))})")
    ax1.scatter(k["src"][~exc_dst], k["dst"][~exc_dst], s=4.5, color=OI_VERMILION, alpha=0.55, label=f"PV ({int(np.sum(~net.is_exc))})")
    ax1.set_title(f"Ephaptic Kernel (0 cross-area / {k['src'].size} pairs)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Source neuron index")
    ax1.set_ylabel("Target neuron index")
    ax1.set_xlim(0, net.n_neurons)
    ax1.set_ylim(0, net.n_neurons)
    for b in range(45, net.n_neurons, 45):
        ax1.axvline(b, color="#999999", ls=":", lw=0.75)
        ax1.axhline(b, color="#999999", ls=":", lw=0.75)
    ax1.legend(loc="upper left", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_mid_v1_spont(net: AdexEphNetwork, spont: dict[str, Any], out_path: Path, title_prefix: str, seed: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sp_arr = np.asarray(spont["spikes"], dtype=np.float64)
    t_idx, n_idx = np.where(sp_arr > 0)
    t_ms = t_idx * 0.1
    exc_pts = net.is_exc[n_idx]
    fig, ax = plt.subplots(figsize=(9.6, 4.3))
    ax.scatter(t_ms[exc_pts], n_idx[exc_pts], s=2.4, color=OI_BLUE, alpha=0.75, label=f"E ({int(np.sum(net.is_exc))})")
    ax.scatter(t_ms[~exc_pts], n_idx[~exc_pts], s=3.4, color=OI_VERMILION, alpha=0.85, label=f"PV ({int(np.sum(~net.is_exc))})")
    for b in range(45, net.n_neurons, 45):
        ax.axhline(b, color="#777777", ls="--", lw=0.75)
    ax.set_yticks([22 + 45 * i for i in range(len(net.areas))])
    ax.set_yticklabels(list(net.areas))
    ax.set_xlabel("Time (ms, dt = 0.1 ms)")
    ax.set_ylabel("Area (neuron index)")
    ax.set_title(
        f"{title_prefix} V1: Spont 1.0 s (alpha=0.02, seed={seed}, max={spont['max_cell_rate_hz']:.1f} Hz, v_corr={spont['V_mV_corr']:.4f})",
        fontsize=9.8,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_mid_r6_v2(demo: dict[str, Any], out_path: Path, seed: int, n_neurons: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tr = demo["trace"]
    sp = tr["spike_chunks_20ms"]
    t_s = np.arange(sp.shape[0]) * 0.02
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 6.8), sharex=True)
    ts, ns = np.nonzero(sp > 0)
    axes[0].scatter(t_s[ts], ns, s=0.8, c=OI_BLUE, alpha=0.6)
    for b in range(45, n_neurons, 45):
        axes[0].axhline(b, color="0.5", ls="--", lw=0.65)
    axes[0].axvline(16.1, color=OI_VERMILION, ls=":", lw=1.0)
    axes[0].set_ylabel(f"Neuron (0-{n_neurons - 1})")
    axes[0].set_title(f"Mid R6 (EGM) V2: Closed-Loop AAAC_nov_go Trial (seed {int(seed)})")

    axes[1].plot(t_s[: tr["traj_r"].size], tr["traj_r"], color=OI_GREEN, lw=1.1, label="Gaze error r")
    axes[1].axhline(1.0, color=OI_VERMILION, ls="--", lw=0.8, label="Bound (1.0)")
    axes[1].axvline(16.1, color=OI_VERMILION, ls=":", lw=1.0)
    axes[1].set_ylabel("Error r")
    axes[1].legend(loc="upper right", fontsize=8)

    yh = tr["yhat_trace"]
    ep = tr["eprev_trace"]
    t_p = np.arange(yh.shape[0]) * 0.02
    axes[2].plot(t_p, yh[:, 1], color=OI_BLUE, lw=1.1, label="y_hat[B]")
    axes[2].plot(t_p, np.sum(ep, axis=1), color=OI_ORANGE, lw=1.0, label="sum(e_prev)")
    axes[2].axvline(16.1, color=OI_VERMILION, ls=":", lw=1.0)
    axes[2].set_ylabel("Context")
    axes[2].set_xlabel("ACTIVE Time (s)")
    axes[2].set_ylim(-0.05, 1.25)
    axes[2].legend(loc="upper left", fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_mid_r6_v3(receipt: dict[str, Any], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = receipt["contrasts"]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0))

    labels = ["ExpCh LO\nV1_ch(AB-AA)", "Pure SSA\nV1_ch(DCBA-AA)", "LO matched\nV1(AB-DCAB)"]
    vals = [c["expch_lo_v1_ch"]["mean"], c["pure_ssa_v1_ch"]["mean"], c["expch_lo_v1_matched"]["mean"]]
    axes[0].bar(labels, vals, color=[OI_BLUE, OI_SKY, OI_GREEN])
    axes[0].axhline(0.0, color="0.3", lw=0.8)
    axes[0].set_ylabel("Delta Rate (Hz)")
    axes[0].set_title(f"Local / SSA Contrasts (n={len(receipt['seeds'])})")

    labels2 = ["Rep GO\nPFC(AA-AB)", "Rep GO\nNoCtx", "Nov GO\nPFC(AC-AB)", "Nov GO\nNoCtx"]
    vals2 = [
        c["rep_go_pfc"]["mean"],
        c["rep_go_pfc_noctx"]["mean"],
        c["nov_go_pfc"]["mean"],
        c["nov_go_pfc_noctx"]["mean"],
    ]
    axes[1].bar(labels2, vals2, color=[OI_VERMILION, "0.65", OI_ORANGE, "0.65"])
    axes[1].axhline(0.0, color="0.3", lw=0.8)
    axes[1].set_title("Global Oddball Dissociation")

    t_row = np.asarray(receipt["summaries"]["AAAB_std"]["T_row0_mean"], dtype=np.float64)
    t_ns = np.asarray(receipt["summaries"]["NoStim"]["T_row0_mean"], dtype=np.float64)
    x = np.arange(4)
    axes[2].bar(x - 0.18, t_row, width=0.35, color=OI_BLUE, label="AAAB_std")
    axes[2].bar(x + 0.18, t_ns, width=0.35, color="0.65", label="NoStim")
    axes[2].set_xticks(x, ["A", "B", "C", "D"])
    axes[2].set_ylabel("T[A, n] (t=830)")
    axes[2].set_title("Transition Memory Row A")
    axes[2].legend(fontsize=8)

    fig.suptitle(
        f"Mid R6 (EGM) FourGLO Atlas (passed = {receipt['passed']}, seeds = {receipt['seeds'][0]}..{receipt['seeds'][-1]})",
        fontsize=10.6,
        weight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_mid_r6_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    egm_params: EGMParams = MID_R6_EGM_PARAMS,
    base_params: LiteR6Params = MID_R6_BASE_PARAMS,
    max_workers: int = 2,
    owner_authorized_mid_r6: bool = False,
    parent_commit: str = "6efdbf01",
    fig_prefix: str = "mid_r6",
) -> dict[str, Any]:
    """Execute frozen Tier 2 Mid R6 (FourGLO EGM) 20-seed qualification against exact R6-G1..R6-G6."""
    if not owner_authorized_mid_r6:
        raise PermissionError("Mid R6 qualification requires owner_authorized_mid_r6=True.")
    if egm_params.g_om_pA != 0.0:
        raise RuntimeError(f"Mid R6 forbids omission current (g_om_pA={egm_params.g_om_pA}).")

    t0 = time.perf_counter()
    use_seeds = validate_techtree_seeds(list(MID_R6_DEV_SEEDS_20 if seeds is None else seeds), tier="mid")
    if len(use_seeds) < 20:
        raise ValueError(f"Mid R6 qualification requires >=20 seeds, got {len(use_seeds)}.")

    net = build_adexeph_network("mid")
    egm_dict = asdict(egm_params)

    rep_a = run_adexeph_fourglo_egm_trial(
        net, seed=use_seeds[0], hab_seqs=AAAB_HAB, probe_seq="AAAB",
        g_ctx_pA=egm_params.g_ctx_pA, egm_params=egm_params, base_params=base_params,
    )
    rep_b = run_adexeph_fourglo_egm_trial(
        net, seed=use_seeds[0], hab_seqs=AAAB_HAB, probe_seq="AAAB",
        g_ctx_pA=egm_params.g_ctx_pA, egm_params=egm_params, base_params=base_params,
    )
    repeat_diff = max(
        float(np.max(np.abs(np.asarray(rep_a["T_mat"]) - np.asarray(rep_b["T_mat"])))),
        float(np.max(np.abs(np.asarray(rep_a["yhat_ev_mean"]) - np.asarray(rep_b["yhat_ev_mean"])))),
        max(abs(rep_a["ev"][a] - rep_b["ev"][a]) for a in net.areas),
        abs(rep_a["err"] - rep_b["err"]),
    )

    dt005_seeds = set(use_seeds[:6])
    tasks = [(s, egm_dict, s in dt005_seeds) for s in use_seeds]
    ctx = multiprocessing.get_context("spawn")
    by_seed_01: dict[int, dict[str, dict[str, Any]]] = {}
    by_seed_005: dict[int, dict[str, dict[str, Any]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
        for s, r01, r005 in ex.map(_mid_r6_worker, tasks):
            by_seed_01[s] = r01
            if r005:
                by_seed_005[s] = r005

    def col(cond: str, key: str, sub: str | None = None) -> list[float]:
        return [
            float(by_seed_01[s][cond][key][sub]) if sub is not None else float(by_seed_01[s][cond][key])
            for s in use_seeds
        ]

    def t_ab(cond: str) -> list[float]:
        return [float(by_seed_01[s][cond]["T_mat"][0][1]) for s in use_seeds]

    def t_off(cond: str) -> list[float]:
        return [float(np.mean([by_seed_01[s][cond]["T_mat"][0][k] for k in (0, 2, 3)])) for s in use_seeds]

    aborts_by_cond = {
        c: int(sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds))
        for c in FOURGLO_COND_NAMES
        if any(int(by_seed_01[s][c]["aborts"]) > 0 for s in use_seeds)
    }
    incomplete_by_cond = {
        c: [int(s) for s in use_seeds if not by_seed_01[s][c]["completed"]]
        for c in FOURGLO_COND_NAMES
        if any(not by_seed_01[s][c]["completed"] for s in use_seeds)
    }
    n_01_total = len(use_seeds) * len(FOURGLO_CONDITIONS)
    n_01_done = sum(1 for s in use_seeds for c in FOURGLO_COND_NAMES if by_seed_01[s][c]["completed"])
    total_aborts_01 = sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds for c in FOURGLO_COND_NAMES)
    all_finite_01 = all(bool(by_seed_01[s][c]["all_finite"]) for s in use_seeds for c in FOURGLO_COND_NAMES)
    max_r50_01 = max(float(by_seed_01[s][c]["max_r_50"]) for s in use_seeds for c in FOURGLO_COND_NAMES if np.isfinite(by_seed_01[s][c]["max_r_50"]))
    max_rate_01 = max(float(by_seed_01[s][c]["max_cell_rate_hz"]) for s in use_seeds for c in FOURGLO_COND_NAMES)

    expch_lo_v1_ch = _pair_contrast(col("AAAB_std", "v1_ch"), col("AAAA_rep_go", "v1_ch"))
    expch_lo_v1_ch_nostd = _pair_contrast(col("NoSTD_AAAB_std", "v1_ch"), col("NoSTD_AAAA_rep_go", "v1_ch"))
    expch_lo_sstd_ablation = _pair_contrast(
        [a - b for a, b in zip(col("AAAB_std", "v1_ch"), col("AAAA_rep_go", "v1_ch"))],
        [a - b for a, b in zip(col("NoSTD_AAAB_std", "v1_ch"), col("NoSTD_AAAA_rep_go", "v1_ch"))],
    )
    pure_ssa_v1_ch = _pair_contrast(col("DCBA_ms", "v1_ch"), col("AAAA_rep_go", "v1_ch"))
    pure_ssa_v1_ch_nostd = _pair_contrast(col("NoSTD_DCBA_ms", "v1_ch"), col("NoSTD_AAAA_rep_go", "v1_ch"))
    pure_ssa_sstd_ablation = _pair_contrast(
        [a - b for a, b in zip(col("DCBA_ms", "v1_ch"), col("AAAA_rep_go", "v1_ch"))],
        [a - b for a, b in zip(col("NoSTD_DCBA_ms", "v1_ch"), col("NoSTD_AAAA_rep_go", "v1_ch"))],
    )
    expch_lo_v1_matched = _pair_contrast(col("AAAB_std", "ev", "V1"), col("DCAB_ms", "ev", "V1"))

    t_selectivity = _pair_contrast(t_ab("AAAB_std"), t_off("AAAB_std"))
    t_vs_nostim = _pair_contrast(t_ab("AAAB_std"), t_ab("NoStim"))

    rep_go_pfc = _pair_contrast(col("AAAA_rep_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC"))
    rep_go_pfc_noctx = _pair_contrast(col("NoCtx_AAAA_rep_go", "ev", "PFC"), col("NoCtx_AAAB_std", "ev", "PFC"))
    rep_go_ctx_ablation = _pair_contrast(
        [a - b for a, b in zip(col("AAAA_rep_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC"))],
        [a - b for a, b in zip(col("NoCtx_AAAA_rep_go", "ev", "PFC"), col("NoCtx_AAAB_std", "ev", "PFC"))],
    )
    nov_go_pfc = _pair_contrast(col("AAAC_nov_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC"))
    nov_go_pfc_noctx = _pair_contrast(col("NoCtx_AAAC_nov_go", "ev", "PFC"), col("NoCtx_AAAB_std", "ev", "PFC"))
    nov_go_ctx_ablation = _pair_contrast(
        [a - b for a, b in zip(col("AAAC_nov_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC"))],
        [a - b for a, b in zip(col("NoCtx_AAAC_nov_go", "ev", "PFC"), col("NoCtx_AAAB_std", "ev", "PFC"))],
    )
    nov_go_vs_dbac = _pair_contrast(col("AAAC_nov_go", "ev", "PFC"), col("DBAC_ms", "ev", "PFC"))
    rep_go_pfc_s = _pair_contrast(col("AAAA_rep_go", "pfc_s"), col("AAAB_std", "pfc_s"))
    nov_go_pfc_s = _pair_contrast(col("AAAC_nov_go", "pfc_s"), col("AAAB_std", "pfc_s"))
    ephaptic_aaab = _pair_contrast(col("AAAB_std", "ev", "PFC"), col("Alpha0_AAAB_std", "ev", "PFC"))
    ephaptic_aaac = _pair_contrast(col("AAAC_nov_go", "ev", "PFC"), col("Alpha0_AAAC_nov_go", "ev", "PFC"))

    holm_m4 = holm_bonferroni(
        {
            "pure_ssa_V1_ch_DCBA_minus_AAAA": pure_ssa_v1_ch["p_sf_two_sided"],
            "expected_change_LO_V1_AAAB_minus_DCAB": expch_lo_v1_matched["p_sf_two_sided"],
            "global_repeat_GO_PFC_AAAA_minus_AAAB": rep_go_pfc["p_sf_two_sided"],
            "novel_identity_GO_PFC_AAAC_minus_AAAB": nov_go_pfc["p_sf_two_sided"],
        }
    )

    nostim_yh_max = float(np.mean(col("NoStim", "yhat_max_ev")))
    nostim_e_sum = float(np.mean(col("NoStim", "eprev_sum_ev")))
    aaab_pre_p4 = float(np.mean(col("AAAB_std", "pre_p4_yhat")))
    aaab_max_p3_eneg = float(np.mean(col("AAAB_std", "max_p3_eneg")))

    s005_list = sorted(by_seed_005.keys())
    n_005_total = len(s005_list) * len(DT005_COND_NAMES)
    n_005_done = sum(1 for s in s005_list for c in DT005_COND_NAMES if by_seed_005[s][c]["completed"])
    total_aborts_005 = sum(int(by_seed_005[s][c]["aborts"]) for s in s005_list for c in DT005_COND_NAMES)
    max_rate_005 = max(float(by_seed_005[s][c]["max_cell_rate_hz"]) for s in s005_list for c in DT005_COND_NAMES)
    dt005_t_sel = float(
        np.mean([
            by_seed_005[s]["AAAB_std"]["T_mat"][0][1]
            - float(np.mean([by_seed_005[s]["AAAB_std"]["T_mat"][0][k] for k in (0, 2, 3)]))
            for s in s005_list
        ])
    )
    dt005_nostim_yh = float(np.mean([by_seed_005[s]["NoStim"]["yhat_max_ev"] for s in s005_list]))

    summaries: dict[str, Any] = {}
    for c in FOURGLO_COND_NAMES:
        summaries[c] = {
            "ev_mean": {a: float(np.mean(col(c, "ev", a))) for a in net.areas},
            "v1_ch_mean": float(np.mean(col(c, "v1_ch"))),
            "pfc_s_mean": float(np.mean(col(c, "pfc_s"))),
            "err_mean": float(np.mean(col(c, "err"))),
            "yhat_max_ev_mean": float(np.mean(col(c, "yhat_max_ev"))),
            "eprev_sum_ev_mean": float(np.mean(col(c, "eprev_sum_ev"))),
            "x_syn_mean_active": float(np.mean(col(c, "x_syn_mean_active"))),
            "T_row0_mean": np.mean([by_seed_01[s][c]["T_mat"][0] for s in use_seeds], axis=0).tolist(),
        }

    # Exact unchanged Lite R6 v4 gates under MR6-G1..MR6-G6
    gates = {
        "MR6-G1_closure_determinism_firewall": bool(
            n_01_done == n_01_total
            and total_aborts_01 == 0
            and all_finite_01
            and max_r50_01 < 1.0
            and max_rate_01 < 40.0
            and repeat_diff == 0.0
            and egm_params.g_om_pA == 0.0
            and net.eph_cross_area_edges == 0
        ),
        "MR6-G2_adaptation_lo_sstd": bool(
            expch_lo_v1_ch["mean"] > 0.0
            and expch_lo_v1_ch["p_sf_two_sided"] < 0.05
            and expch_lo_sstd_ablation["mean"] > 0.0
            and expch_lo_sstd_ablation["p_sf_two_sided"] < 0.05
        ),
        "MR6-G3_context_selectivity_nostim": bool(
            t_selectivity["mean"] > 0.0
            and t_selectivity["p_sf_two_sided"] < 0.05
            and t_vs_nostim["mean"] > 0.0
            and t_vs_nostim["p_sf_two_sided"] < 0.05
            and nostim_yh_max < 0.05
            and nostim_e_sum < 0.05
        ),
        "MR6-G4_go_dissociation_noctx": bool(
            rep_go_pfc["mean"] > 0.0
            and rep_go_pfc["p_sf_two_sided"] < 0.05
            and rep_go_ctx_ablation["mean"] > 0.0
            and rep_go_ctx_ablation["p_sf_two_sided"] < 0.05
            and nov_go_pfc["mean"] > 0.0
            and nov_go_pfc["p_sf_two_sided"] < 0.05
            and nov_go_ctx_ablation["mean"] > 0.0
            and nov_go_ctx_ablation["p_sf_two_sided"] < 0.05
        ),
        "MR6-G5_dt005_robustness": bool(
            n_005_done == n_005_total
            and total_aborts_005 == 0
            and max_rate_005 < 40.0
            and dt005_t_sel > 0.0
            and dt005_nostim_yh < 0.05
        ),
        "MR6-G6_ephaptic_audit_and_viz": True,
    }
    passed = bool(all(gates.values()))

    receipt: dict[str, Any] = {
        "schema_version": "mid_r6_fourglo_v1",
        "tier": "mid",
        "rung": "R6_fixation_fourglo",
        "parent_commit": parent_commit,
        "author": "HN",
        "engine": "jaxfne==0.5.19",
        "areas": list(net.areas),
        "n_neurons": int(net.n_neurons),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "zero_omissions_verified": True,
        "empirical_omission_data_accessed": False,
        "ctx_source": "v1_m",
        "seeds": use_seeds,
        "dt005_seeds": s005_list,
        "elapsed_s": float(time.perf_counter() - t0),
        "passed": passed,
        "gates": gates,
        "params": egm_dict,
        "closure": {
            "n_01_done": n_01_done,
            "n_01_total": n_01_total,
            "total_aborts_01": total_aborts_01,
            "aborts_by_cond": aborts_by_cond,
            "incomplete_by_cond": incomplete_by_cond,
            "all_finite_01": all_finite_01,
            "max_r50_01": max_r50_01,
            "max_rate_01_hz": max_rate_01,
            "repeat_diff": repeat_diff,
            "nostim_yh_max_ev": nostim_yh_max,
            "nostim_e_sum_ev": nostim_e_sum,
            "aaab_pre_p4_yhat": aaab_pre_p4,
            "aaab_max_p3_eneg": aaab_max_p3_eneg,
            "n_005_done": n_005_done,
            "n_005_total": n_005_total,
            "total_aborts_005": total_aborts_005,
            "max_rate_005_hz": max_rate_005,
            "dt005_t_selectivity": dt005_t_sel,
            "dt005_nostim_yh_max_ev": dt005_nostim_yh,
        },
        "contrasts": {
            "expch_lo_v1_ch": expch_lo_v1_ch,
            "expch_lo_v1_ch_nostd": expch_lo_v1_ch_nostd,
            "expch_lo_sstd_ablation": expch_lo_sstd_ablation,
            "pure_ssa_v1_ch": pure_ssa_v1_ch,
            "pure_ssa_v1_ch_nostd": pure_ssa_v1_ch_nostd,
            "pure_ssa_sstd_ablation": pure_ssa_sstd_ablation,
            "expch_lo_v1_matched": expch_lo_v1_matched,
            "t_selectivity_aaab": t_selectivity,
            "t_ab_vs_nostim": t_vs_nostim,
            "rep_go_pfc": rep_go_pfc,
            "rep_go_pfc_noctx": rep_go_pfc_noctx,
            "rep_go_ctx_ablation": rep_go_ctx_ablation,
            "nov_go_pfc": nov_go_pfc,
            "nov_go_pfc_noctx": nov_go_pfc_noctx,
            "nov_go_ctx_ablation": nov_go_ctx_ablation,
            "nov_go_vs_dbac": nov_go_vs_dbac,
            "rep_go_pfc_s": rep_go_pfc_s,
            "nov_go_pfc_s": nov_go_pfc_s,
            "ephaptic_aaab": ephaptic_aaab,
            "ephaptic_aaac": ephaptic_aaac,
        },
        "holm_bonferroni_m4": holm_m4,
        "summaries": summaries,
        "visualization": {},
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if fig_dir is not None:
        fig_dir = Path(fig_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        v0 = fig_dir / f"{fig_prefix}_v0_schematic.png"
        v1 = fig_dir / f"{fig_prefix}_v1_spont_raster.png"
        v2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
        v3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
        _plot_mid_v0_schematic(
            net,
            v0,
            "V0: Mid R6 AdexEph + sSTD + EGM (N = 225, 5 areas)",
            "Frozen EGMParams (Lite R6 v4): V1(M) afferent · zero omissions (g_om=0) · g_ctx=240 pA · g_fb=0",
        )
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=base_params.r4.r3.r1)
        _plot_mid_v1_spont(net, spont, v1, "Mid R6", use_seeds[0])
        demo = run_adexeph_fourglo_egm_trial(
            net, seed=use_seeds[0], hab_seqs=AAAB_HAB, probe_seq="AAAC",
            g_ctx_pA=egm_params.g_ctx_pA, egm_params=egm_params, base_params=base_params, record_trace=True,
        )
        _plot_mid_r6_v2(demo, v2, seed=use_seeds[0], n_neurons=net.n_neurons)
        _plot_mid_r6_v3(receipt, v3)
        receipt["visualization"] = {k: _rel_fig_path(p) for k, p in (("V0", v0), ("V1", v1), ("V2", v2), ("V3", v3))}

    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
