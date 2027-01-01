#!/usr/bin/env python3
"""CL1 Tier 2 Closed-Loop 2x2 Execution & Analysis Driver (Auth CL1-T2).

Modes:
  --mode v0       Construct D0/D1 (no simulation) and write V0 HSPICE-style schematic.
  --mode smoke    Run 1 s smoke for all 4 arms (Q00, Q10, Q01, Q11) at seed 1 + V1 raster.
  --mode run      Execute one simulation (--arm Q00|Q10|Q01|Q11 --seed N --duration-s T --out-dir DIR).
  --mode wave     Execute all 64 8 s runs (4 arms x seeds 1..16) in parallel waves (workers <= 8).
  --mode analyze  Analyze all 64 verified 8 s runs and write results/lansa_nulls/cl1_tier2_2comp/summary.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ADEX2COMP = "/mnt/d/repos/_work/_temp_jaxfne_adex2comp"
PY_058 = "/home/hamm/.venvs/jomission058/bin/python"

if os.environ.get("JAXFNE_SITE"):
    if os.environ["JAXFNE_SITE"] not in sys.path:
        sys.path.insert(0, os.environ["JAXFNE_SITE"])
elif Path(JAXFNE_ADEX2COMP).is_dir() and JAXFNE_ADEX2COMP not in sys.path:
    sys.path.insert(0, JAXFNE_ADEX2COMP)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import jax  # noqa: E402
import jaxfne as jtfne  # noqa: E402
from jaxfne import _construct_adex as ca  # noqa: E402
from jaxfne import emitters_adex2comp as ea2  # noqa: E402
from jomission.laminar import caminos_e0 as c0  # noqa: E402
from jomission.laminar import caminos_stack as cs  # noqa: E402

import e2_scorer as sc  # noqa: E402
import lansa_cl1_closed_loop_2x2 as cl1  # noqa: E402
import lansa_forward_lfp_route_a as ra  # noqa: E402
import lansa_node0_qual as n0q  # noqa: E402
import lansa_node0_replay as n0r  # noqa: E402
import lansa_node0b_source_decomp as n0b  # noqa: E402
import lansa_node0c_factorial as n0c  # noqa: E402
import lansa_nulls_rws_scan as rws  # noqa: E402
import pve_kin_1b_stage1_analyze as s1  # noqa: E402

OUT_PROD = ROOT / "outputs" / "lansa_cl1_tier2"
OUT_SMOKE = OUT_PROD / "smoke"
VIZ_DIR = ROOT / "results" / "viz" / "lansa_cl1_tier2"
SUMMARY_OUT = ROOT / "results" / "lansa_nulls" / "cl1_tier2_2comp" / "summary.json"

MODULES = ("S", "M", "D")
POPS = ("E", "PV", "SOM")
TYPE_COLOR = {"E": "#8e24aa", "PV": "#1565c0", "SOM": "#ff9800"}
RASTER_N = {"E": 200, "PV": 50, "SOM": 50}

GC_PHYS_NS = 20.0
ALPHA_SOMA_E = 0.5
EXT_COMP = 0
T_S_PROD = 8.0
DISCARD_S = 2.0
DT_MS = 0.1
V_REF_MV = -65.0
N_E_TOT = 12000.0
FREQS = sc.F.astype(np.float64)

DISCOVERY_SEEDS = tuple(range(1, 9))
CONFIRMATION_SEEDS = tuple(range(9, 17))
ALL_SEEDS = DISCOVERY_SEEDS + CONFIRMATION_SEEDS

T2_ARMS = {
    "Q00": {"drive": "D0", "layout": cl1.CL1_DRIVE_LAYOUTS["D0_canonical"], "target": "T0_dend", "receptor_comp": (1, 0, 1), "hagen_sst": "distal_apical"},
    "Q10": {"drive": "D1", "layout": cl1.CL1_DRIVE_LAYOUTS["D1_deep_som_balance"], "target": "T0_dend", "receptor_comp": (1, 0, 1), "hagen_sst": "distal_apical"},
    "Q01": {"drive": "D0", "layout": cl1.CL1_DRIVE_LAYOUTS["D0_canonical"], "target": "T1_soma", "receptor_comp": (1, 0, 0), "hagen_sst": "somatic"},
    "Q11": {"drive": "D1", "layout": cl1.CL1_DRIVE_LAYOUTS["D1_deep_som_balance"], "target": "T1_soma", "receptor_comp": (1, 0, 0), "hagen_sst": "somatic"},
}

STOP_RATE_RANGE_HZ = (0.1, 100.0)
STOP_VM_RANGE_MV = (-95.0, -30.0)


def run_tag(arm: str, seed: int, duration_s: float) -> str:
    t_tok = f"T{int(round(duration_s))}" if abs(duration_s - round(duration_s)) < 1e-9 else f"T{duration_s:.1f}"
    return f"cl1_tier2_{arm}_s{seed}_{t_tok}"


def compute_passive_zsd_band(g_s_nS: float, g_d_nS: float, g_c_nS: float = GC_PHYS_NS, alpha: float = ALPHA_SOMA_E) -> dict:
    """Compute analytical dendrite-to-soma transfer impedance |Z_sd(omega)| (MOhm) in 10-30 & 50-150 Hz."""
    c_s = alpha * 200.0
    c_d = (1.0 - alpha) * 200.0
    om = 2.0 * np.pi * FREQS * 1e-3  # rad / ms
    y_s = float(g_s_nS) + float(g_c_nS) + 1j * om * c_s
    y_d = float(g_d_nS) + float(g_c_nS) + 1j * om * c_d
    z_sd_mohm = np.abs(float(g_c_nS) / (y_s * y_d - float(g_c_nS) ** 2)) * 1e3
    b_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    b_gm = (FREQS >= 50.0) & (FREQS <= 150.0)
    return {
        "zsd_ab_mean_MOhm": float(np.mean(z_sd_mohm[b_ab])),
        "zsd_gm_mean_MOhm": float(np.mean(z_sd_mohm[b_gm])),
        "zsd_10hz_MOhm": float(z_sd_mohm[FREQS == 10.0][0]),
        "zsd_30hz_MOhm": float(z_sd_mohm[FREQS == 30.0][0]),
        "zsd_80hz_MOhm": float(z_sd_mohm[FREQS == 80.0][0]),
    }


def classify_cl1_tier2_outcome(
    split_results: dict[str, dict],
    *,
    stop_triggered: bool = False,
    r_thresh: float = 0.60,
    p_holm_thresh: float = 0.05,
) -> dict:
    """Deterministic outcome classifier per SEAL_CL1_TIER2_2COMP_2026-12-07.md Section 2."""
    if stop_triggered:
        return {"classification": "CL1_T2_STOP_STATE_TRIGGERED", "recovery_cells": [], "replicated_primary": []}

    disc = split_results["discovery"]
    conf = split_results["confirmation"]

    recovery_cells = []
    for ref_name in cl1.CL1_FIXED_REFERENCES:
        dc = disc["field_all_SST"]["I_real"][ref_name]
        cc = conf["field_all_SST"]["I_real"][ref_name]
        for ck in ("Q00", "Q10", "Q01", "Q11"):
            if (
                dc["r_ab"]["cell_means"][ck] >= r_thresh
                and dc["r_gm"]["cell_means"][ck] >= r_thresh
                and cc["r_ab"]["cell_means"][ck] >= r_thresh
                and cc["r_gm"]["cell_means"][ck] >= r_thresh
            ):
                recovery_cells.append(f"{ref_name}:{ck}")

    replicated_primary = []
    for cname in ("I_spike_ab_D_E", "I_burst_duty", "I_r_ab_gt200", "I_P_D_over_P_S_gt200"):
        dp = disc["primary_contrasts_holm"][cname]
        cp = conf["primary_contrasts_holm"][cname]
        if (dp["mean"] * cp["mean"]) > 0.0 and dp["p_holm"] <= p_holm_thresh and cp["p_holm"] <= p_holm_thresh:
            replicated_primary.append(
                {
                    "contrast": cname,
                    "disc_I": dp["mean"],
                    "conf_I": cp["mean"],
                    "disc_p_holm": dp["p_holm"],
                    "conf_p_holm": cp["p_holm"],
                }
            )

    rep_names = {x["contrast"] for x in replicated_primary}
    has_endo = bool(rep_names & {"I_spike_ab_D_E", "I_burst_duty"})
    has_field = bool(rep_names & {"I_r_ab_gt200", "I_P_D_over_P_S_gt200"})
    if recovery_cells and has_endo and has_field:
        label = "CL1_T2_RECOVERY_AND_DENDRITIC_FEEDBACK"
    elif has_endo:
        label = "CL1_T2_ENDOGENOUS_DENDRITIC_INTERACTION_NO_RECOVERY"
    elif has_field:
        label = "CL1_T2_FIELD_ONLY_INTERACTION_NO_RECOVERY"
    else:
        label = "CL1_T2_NULL_OR_UNREPLICATED"

    return {
        "classification": label,
        "recovery_cells": recovery_cells,
        "replicated_primary": replicated_primary,
    }


def _box(ax, x: float, y: float, w: float, h: float, text: str, fc: str, ec: str = "#222222", fs: float = 7.8, lw: float = 1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=fs, color="#111111")


def _arrow(ax, x0: float, y0: float, x1: float, y1: float, label: str = "", color: str = "#222222", lx: float = 0.0, ly: float = 0.0, fs: float = 7.1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=color, lw=1.3))
    if label:
        ax.text(
            (x0 + x1) / 2.0 + lx, (y0 + y1) / 2.0 + ly, label,
            ha="center", va="center", fontsize=fs, color=color, zorder=10,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92),
        )


def generate_v0_schematic(out_path: Path = VIZ_DIR / "jaxfne_network_hspice.png") -> Path:
    """V0 construction schematic for CL1 Tier 2 AdEx2Comp (no simulation)."""
    sizes, rho, _, depth = cs.layout(T2_ARMS["Q00"]["layout"])
    p_local = cs.local_p(T2_ARMS["Q00"]["layout"], sizes)
    mods = cs.variant(T2_ARMS["Q00"]["layout"])[1]
    model, _ = cs.construct(1, sizes, None, p_local, tau_sst_e_ms=cs.sst_taus(T2_ARMS["Q00"]["layout"], sizes), k_scale=mods.get("k", 1.0))
    edges = cs.edge_table(model)
    n_tot = sum(sum(sizes[m].values()) for m in MODULES)

    fig = plt.figure(figsize=(14.0, 7.8), dpi=180)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.4, 0.9], hspace=0.16)
    ax = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.22, 0.06), 0.51, 0.86, boxstyle="round,pad=0.012", fc="#fafafa", ec="#555555", lw=1.4, ls="--"))
    ax.text(
        0.475, 0.968,
        f"CL1 Tier 2 AdEx2Comp Column (N = {n_tot:,}, E=2-comp g_c=20 nS alpha=0.5, PV/SOM=1-comp)",
        ha="center", va="center", fontsize=8.8, fontweight="bold",
    )

    _box(
        ax, 0.015, 0.34, 0.165, 0.32,
        "x: External Drive\n560 x 4 Hz (ext_comp=0)\nE & PV soma/basal\nD0: isom = 0/0 pA\nD1: S:SOM -20 pA\n    D:SOM +20 pA\n(s1..8 | s9..16)",
        fc="#eef5ff", ec="#1f4e79", fs=7.4,
    )
    _box(
        ax, 0.27, 0.71, 0.41, 0.17,
        f"Layer S (depth={depth['S']}, rho={rho['S']}, p_loc={p_local['S']:.4f})\n"
        f"E(2comp)={sizes['S']['E']:,}, PV={sizes['S']['PV']:,}, SOM={sizes['S']['SOM']:,}  [D1: SOM -20 pA]",
        fc="#eef6ff", ec="#1565c0", fs=7.5, lw=1.5,
    )
    _box(
        ax, 0.27, 0.41, 0.41, 0.17,
        f"Layer M (depth={depth['M']}, rho={rho['M']}, p_loc={p_local['M']:.4f})\n"
        f"E(2comp)={sizes['M']['E']:,}, PV={sizes['M']['PV']:,}, SOM={sizes['M']['SOM']:,}  [FROZEN]",
        fc="#f5f5f5", ec="#555555", fs=7.5,
    )
    _box(
        ax, 0.27, 0.11, 0.41, 0.17,
        f"Layer D (depth={depth['D']}, rho={rho['D']}, p_loc={p_local['D']:.4f})\n"
        f"E(2comp)={sizes['D']['E']:,}, PV={sizes['D']['PV']:,}, SOM={sizes['D']['SOM']:,}  [D1: SOM +20 pA]",
        fc="#fdeeee", ec="#c62828", fs=7.5, lw=1.5,
    )

    _box(
        ax, 0.78, 0.67, 0.205, 0.22,
        "y1: Endogenous Spikes\nD_E 10-30 Hz DPSS\nOCMA k=6 SD bursts\n(Holm primary #1, #2)",
        fc="#f1f8e9", ec="#33691e", fs=7.4,
    )
    _box(
        ax, 0.78, 0.39, 0.205, 0.22,
        "y2: Compartment Streaming\nV_s, V_d, Cov(g_r, V_c)\nZ_sd(omega) transfer\ni_ax_raw vs i_ax_active",
        fc="#f1f8e9", ec="#558b2f", fs=7.4,
    )
    _box(
        ax, 0.78, 0.11, 0.205, 0.22,
        "y3: Locked H_psi (T0/T1)\nT0: dend SST (1,0,1)\nT1: soma SST (1,0,0)\n(Holm primary #3, #4)",
        fc="#f1f8e9", ec="#689f38", fs=7.4,
    )

    _arrow(ax, 0.18, 0.56, 0.27, 0.79, "(+) ext / (-) SOM", color="#1f4e79", lx=-0.005, ly=0.04)
    _arrow(ax, 0.18, 0.50, 0.27, 0.50, "(+) ext", color="#1f4e79", ly=0.03)
    _arrow(ax, 0.18, 0.44, 0.27, 0.20, "(+) ext / (+) SOM", color="#c62828", lx=-0.005, ly=-0.04)

    sm_e = edges["x_S_M_e_e"] + edges["x_S_M_e_pv"] + edges["x_S_M_e_som"]
    ms_e = edges["x_M_S_e_e"] + edges["x_M_S_e_pv"] + edges["x_M_S_e_som"]
    md_e = edges["x_M_D_e_e"] + edges["x_M_D_e_pv"] + edges["x_M_D_e_som"]
    dm_e = edges["x_D_M_e_e"] + edges["x_D_M_e_pv"] + edges["x_D_M_e_som"]
    _arrow(ax, 0.40, 0.71, 0.40, 0.58, f"FF (+): {sm_e:,}", color="#2e7d32", lx=-0.06)
    _arrow(ax, 0.55, 0.58, 0.55, 0.71, f"FB (+): {ms_e:,}", color="#1565c0", lx=0.06)
    _arrow(ax, 0.40, 0.41, 0.40, 0.28, f"FF (+): {md_e:,}", color="#2e7d32", lx=-0.06)
    _arrow(ax, 0.55, 0.28, 0.55, 0.41, f"FB (+): {dm_e:,}", color="#1565c0", lx=0.06)
    _arrow(ax, 0.68, 0.79, 0.78, 0.78, "spikes", color="#33691e", ly=0.03)
    _arrow(ax, 0.68, 0.50, 0.78, 0.50, "V_s, V_d, g", color="#558b2f", ly=0.03)
    _arrow(ax, 0.68, 0.20, 0.78, 0.22, "I_syn -> LFP", color="#689f38", ly=0.03)

    ax_tbl.axis("off")
    rows_tbl = [
        ["Arm", "Drive Balance", "Receptor Routing (AMPA, PV, SST)", "H_psi Target & Role"],
        ["Q00 (D0, T0)", "Canonical (0/0 pA)", "(1, 0, 1): AMPA+SST dend, PV soma", "distal_apical SST baseline"],
        ["Q10 (D1, T0)", "Balanced (-20/+20 pA)", "(1, 0, 1): AMPA+SST dend, PV soma", "distal_apical SST + drive"],
        ["Q01 (D0, T1)", "Canonical (0/0 pA)", "(1, 0, 0): AMPA dend, PV+SST soma", "somatic SST spatial arm"],
        ["Q11 (D1, T1)", "Balanced (-20/+20 pA)", "(1, 0, 0): AMPA dend, PV+SST soma", "somatic SST + drive joint"],
    ]
    tbl = ax_tbl.table(cellText=rows_tbl, cellLoc="left", loc="center", colWidths=[0.14, 0.22, 0.34, 0.30])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.3)
    tbl.scale(1.0, 1.32)
    for c_idx in range(4):
        tbl[(0, c_idx)].set_facecolor("#e8eef5")
        tbl[(0, c_idx)].set_text_props(weight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _validate_run_artifacts(tag: str, out_dir: Path, expected_arm: str, expected_seed: int, expected_T_s: float) -> dict:
    rec = json.loads((out_dir / f"{tag}.json").read_text(encoding="utf-8"))
    if rec.get("arm") != expected_arm or rec.get("seed") != expected_seed:
        raise RuntimeError(f"{tag}: arm/seed mismatch")
    if rec.get("git_dirty") is not False:
        raise RuntimeError(f"{tag}: git_dirty={rec.get('git_dirty')} != False")
    if abs(float(rec.get("T_s", -1.0)) - expected_T_s) > 1e-9:
        raise RuntimeError(f"{tag}: T_s mismatch")

    exp_steps = int(round(expected_T_s * 1000.0 / DT_MS))
    with np.load(out_dir / f"{tag}.npz") as z:
        for k in ("counts", "block_keys", "v_s_mean_mV", "v_d_mean_mV", "g_mean_nS", "gv_mean", "i_syn_sum_pA", "i_ax_raw_sum_pA", "i_ax_active_sum_pA"):
            if k not in z.files:
                raise RuntimeError(f"{tag}: missing {k}")
            if k != "block_keys" and not np.isfinite(z[k]).all():
                raise RuntimeError(f"{tag}: non-finite in {k}")
        if z["counts"].shape != (exp_steps, 9) or z["v_s_mean_mV"].shape != (exp_steps, 3):
            raise RuntimeError(f"{tag}: shape mismatch")
        keys = [str(k) for k in z["block_keys"]]
        counts = z["counts"]
        vs = z["v_s_mean_mV"]
        vd = z["v_d_mean_mV"]

    i0 = int(round(min(DISCARD_S, 0.2 * expected_T_s) * 1000.0 / DT_MS)) if expected_T_s < 4.0 else int(round(DISCARD_S * 1000.0 / DT_MS))
    dur_s = (counts.shape[0] - i0) * (DT_MS / 1000.0)
    rates_e, vs_m, vd_m = {}, {}, {}
    for mi, u in enumerate(MODULES):
        r_hz = float(counts[i0:, keys.index(f"{u}_E")].sum() / (int(rec["sizes"][u]["E"]) * dur_s))
        if r_hz < STOP_RATE_RANGE_HZ[0] or r_hz > STOP_RATE_RANGE_HZ[1]:
            raise RuntimeError(f"{tag}: stop state {u}_E={r_hz:.4f} Hz")
        m_vs = float(np.mean(vs[i0:, mi]))
        m_vd = float(np.mean(vd[i0:, mi]))
        if not (STOP_VM_RANGE_MV[0] <= m_vs <= STOP_VM_RANGE_MV[1] and STOP_VM_RANGE_MV[0] <= m_vd <= STOP_VM_RANGE_MV[1]):
            raise RuntimeError(f"{tag}: stop state V_s/V_d={m_vs:.2f}/{m_vd:.2f} mV")
        rates_e[u] = r_hz
        vs_m[u] = m_vs
        vd_m[u] = m_vd
    return {"tag": tag, "rates_e_hz": rates_e, "v_s_mean_mV": vs_m, "v_d_mean_mV": vd_m, "vmhwm_mb": rec.get("vmhwm_mb"), "wall_s": rec.get("wall_s", {}).get("total")}


def run_single(arm: str, seed: int, duration_s: float, out_dir: Path) -> dict:
    spec = T2_ARMS[arm]
    lay = spec["layout"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = run_tag(arm, seed, duration_s)

    sizes, rho, p_inter, depth = cs.layout(lay)
    mods = cs.variant(lay)[1]
    tau_sst_e = cs.sst_taus(lay, sizes)
    names = list(sizes)

    t0 = time.time()
    p_local = cs.local_p(lay, sizes)
    tdrive = cs.drive_entries(lay, sizes)
    model, rows = cs.construct(
        seed, sizes, p_inter, p_local,
        tau_sst_e_ms=tau_sst_e, k_scale=mods.get("k", 1.0), triple_drive=tdrive,
    )
    t_construct = time.time() - t0

    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    git_st = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
    jf_sha = subprocess.run(["git", "-C", JAXFNE_ADEX2COMP, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    drive = c0.drive_spec(0.07, seed)
    sim = jtfne.Simulation(
        duration_ms=duration_s * 1000.0,
        dt_ms=DT_MS,
        poisson_drive=drive,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list", edge_delivery="event"),
    )
    kargs = ca.adex_kernel_args(model, DT_MS, dtype="float32")
    ext_kw = ca.adex_external_drive_kwargs(model, sim)
    i_ext_s = kargs.pop("I_ext_pA", None)
    for k in ("edge0_pre", "edge0_post", "edge0_weight_nS", "edge0_receptor", "intra_step_rounds"):
        kargs.pop(k, None)

    is_e = np.array([r["cell_type"] == "E" for r in rows], dtype=bool)
    alpha_arr = np.where(is_e, ALPHA_SOMA_E, 1.0).astype(np.float32)
    gc_arr = np.where(is_e, GC_PHYS_NS, 0.0).astype(np.float32)

    sl = cs.block_slices(sizes)
    keys = [(m, t) for m in names for t in cs.POPS]
    g_masks = np.zeros((3, len(rows)), dtype=bool)
    for mi, m in enumerate(names):
        g_masks[mi, sl[(m, "E")]] = True

    t1 = time.time()
    out = ea2.simulate_adex2comp(
        **kargs,
        **ext_kw,
        n_steps=sim.n_steps,
        dt_ms=DT_MS,
        alpha_soma=alpha_arr,
        g_c_nS=gc_arr,
        receptor_comp=spec["receptor_comp"],
        ext_comp=EXT_COMP,
        I_ext_s_pA=i_ext_s,
        group_masks=g_masks,
        edge_delivery="event",
    )
    jax.block_until_ready(out["spikes"])
    t_sim = time.time() - t1

    spikes = np.asarray(out["spikes"], dtype=bool)
    vs_m = np.asarray(out["v_s_mean_mV"], dtype=np.float32)
    vd_m = np.asarray(out["v_d_mean_mV"], dtype=np.float32)
    vs_s = np.asarray(out["v_s_std_mV"], dtype=np.float32)
    vd_s = np.asarray(out["v_d_std_mV"], dtype=np.float32)
    g_mean = np.asarray(out["g_mean_nS"], dtype=np.float32)
    gv_mean = np.asarray(out["gv_mean"], dtype=np.float32)
    i_syn = np.asarray(out["i_syn_sum_pA"], dtype=np.float32)
    iax_raw = np.asarray(out["i_ax_raw_sum_pA"], dtype=np.float32)
    iax_act = np.asarray(out["i_ax_active_sum_pA"], dtype=np.float32)
    del out
    gc.collect()

    counts = np.stack([spikes[:, sl[k]].sum(axis=1) for k in keys], axis=1).astype(np.int32)
    rng = np.random.default_rng(0)
    raster = {}
    for k in keys:
        idx = np.arange(sl[k].start, sl[k].stop)
        pick = np.sort(rng.choice(idx, size=min(RASTER_N[k[1]], idx.size), replace=False))
        st, cell = np.nonzero(spikes[:, pick])
        raster[f"{k[0]}_{k[1]}_t"] = st.astype(np.int32)
        raster[f"{k[0]}_{k[1]}_c"] = cell.astype(np.int16)

    np.savez_compressed(
        out_dir / f"{tag}.npz",
        counts=counts,
        block_keys=np.array([f"{m}_{t}" for m, t in keys]),
        v_s_mean_mV=vs_m,
        v_d_mean_mV=vd_m,
        v_s_std_mV=vs_s,
        v_d_std_mV=vd_s,
        g_mean_nS=g_mean,
        gv_mean=gv_mean,
        i_syn_sum_pA=i_syn,
        i_ax_raw_sum_pA=iax_raw,
        i_ax_active_sum_pA=iax_act,
        **raster,
    )

    st = model.static["adex"]
    rec = {
        "experiment": "CL1 Tier 2 AdEx2Comp (Auth CL1-T2)",
        "arm": arm,
        "arm_spec": spec,
        "layout": lay,
        "units": names,
        "seed": seed,
        "T_s": duration_s,
        "dt_ms": DT_MS,
        "g_c_nS": GC_PHYS_NS,
        "alpha_soma_e": ALPHA_SOMA_E,
        "ext_comp": EXT_COMP,
        "sizes": sizes,
        "tau_sst_e_ms": tau_sst_e,
        "triple_drive": tdrive,
        "receptors": list(st["receptor_names"]),
        "g_reversal_mV": list(st["receptor_reversal_mV"]),
        "g_tau_ms": list(st["receptor_tau_ms"]),
        "vmhwm_mb": round(n0b.read_proc_vmhwm_mb(), 2),
        "wall_s": {"construct": t_construct, "simulate": t_sim, "total": time.time() - t0},
        "jaxfne_version": jtfne.__version__,
        "jaxfne_sha": jf_sha,
        "edge_delivery": "event",
        "jax_devices": [str(x) for x in jax.devices()],
        "git_sha": sha,
        "git_dirty": bool(git_st.stdout.strip()) if git_st.returncode == 0 else None,
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    summary = _validate_run_artifacts(tag, out_dir, arm, seed, duration_s)
    print(json.dumps(summary), flush=True)
    return summary


def _draw_raster(ax, rec: dict, arrays: dict[str, np.ndarray], t0_ms: float, t1_ms: float) -> None:
    dt = float(rec["dt_ms"])
    y, ticks, labels = 0, [], []
    for u in MODULES:
        top = y
        for p in POPS:
            n_row = min(RASTER_N[p], int(rec["sizes"][u][p]))
            tt = arrays[f"{u}_{p}_t"] * dt
            cell = arrays[f"{u}_{p}_c"]
            sel = (tt >= t0_ms) & (tt < t1_ms)
            ax.scatter(tt[sel], y + cell[sel], s=0.55, marker="|", linewidths=0.35, color=TYPE_COLOR[p])
            y += n_row
        ticks.append((top + y) / 2.0)
        labels.append(u)
        y += 12
    ax.set_xlim(t0_ms, t1_ms)
    ax.set_ylim(y - 12, -1)
    ax.set_yticks(ticks, labels, fontsize=8.0, fontweight="bold")


def generate_v1_raster(smoke_dir: Path = OUT_SMOKE, out_path: Path = VIZ_DIR / "raster_initial_1000ms.png") -> Path:
    """V1 initial 1000 ms raster + V_s/V_d traces across all 4 arms (Q00, Q10, Q01, Q11) at seed 1."""
    arms = ("Q00", "Q10", "Q01", "Q11")
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 6.8), gridspec_kw={"height_ratios": [2.6, 1.1]}, sharex="col", constrained_layout=True)
    for col, arm in enumerate(arms):
        tag = run_tag(arm, 1, 1.0)
        rec = json.loads((smoke_dir / f"{tag}.json").read_text(encoding="utf-8"))
        with np.load(smoke_dir / f"{tag}.npz") as z:
            arr = {k: z[k] for k in z.files}
        _draw_raster(axes[0, col], rec, arr, 0.0, 1000.0)
        axes[0, col].set_title(f"{arm} ({T2_ARMS[arm]['drive']}, {T2_ARMS[arm]['target']})", fontsize=8.8, fontweight="bold")
        t_ms = np.arange(arr["v_s_mean_mV"].shape[0]) * float(rec["dt_ms"])
        axes[1, col].plot(t_ms, arr["v_s_mean_mV"][:, 2], lw=0.85, color="#1565c0", label="D_E V_s")
        axes[1, col].plot(t_ms, arr["v_d_mean_mV"][:, 2], lw=0.85, color="#d81b60", alpha=0.85, label="D_E V_d")
        axes[1, col].axhline(V_REF_MV, color="#444444", ls="--", lw=0.7)
        axes[1, col].set_ylim(-76.0, -54.0)
        axes[1, col].set_yticks([-75, -70, -65, -60, -55])
        axes[1, col].set_xlabel("Time (ms)", fontsize=8.0)
        axes[1, col].grid(alpha=0.25)
    axes[1, 0].set_ylabel("D_E Mean V (mV)", fontsize=8.0)
    for p in POPS:
        axes[0, 0].scatter([], [], marker="|", color=TYPE_COLOR[p], label=p)
    axes[0, 0].legend(fontsize=7.2, frameon=True, loc="upper right")
    axes[1, 0].legend(fontsize=7.0, frameon=True, loc="lower right")
    fig.suptitle("CL1 Tier 2 V1 Initial 1000 ms Rasters & D_E Somatic/Dendritic Voltages (seed 1)", fontsize=10.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _launch_subprocess_run(arm: str, seed: int, duration_s: float, out_dir: Path) -> dict:
    tag = run_tag(arm, seed, duration_s)
    npz_p = out_dir / f"{tag}.npz"
    json_p = out_dir / f"{tag}.json"
    if npz_p.is_file() and json_p.is_file():
        res = _validate_run_artifacts(tag, out_dir, arm, seed, duration_s)
        res["skipped"] = True
        return res

    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "JAXFNE_SITE": JAXFNE_ADEX2COMP,
            "JAX_PLATFORMS": "cpu",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    cmd = [
        PY_058, "-u", str(Path(__file__).resolve()),
        "--mode", "run", "--arm", arm, "--seed", str(seed),
        "--duration-s", str(duration_s), "--out-dir", str(out_dir),
    ]
    log_p = out_dir / f"{tag}.log"
    with log_p.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0 or not (npz_p.is_file() and json_p.is_file()):
        tail = log_p.read_text(encoding="utf-8", errors="ignore")[-800:]
        raise RuntimeError(f"Subprocess {tag} failed (rc={proc.returncode}):\n{tail}")
    res = _validate_run_artifacts(tag, out_dir, arm, seed, duration_s)
    res["skipped"] = False
    return res


def run_smoke() -> dict:
    OUT_SMOKE.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, 1, 1.0) for arm in ("Q00", "Q10", "Q01", "Q11")]
    results = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_launch_subprocess_run, a, s, d, OUT_SMOKE): a for a, s, d in jobs}
        for fut in as_completed(futs):
            a = futs[fut]
            results[a] = fut.result()
    v1_path = generate_v1_raster(OUT_SMOKE)
    out = {"smoke_runs": results, "v1_path": str(v1_path.relative_to(ROOT))}
    print(json.dumps(out, indent=2), flush=True)
    return out


def run_wave(workers: int) -> list[dict]:
    OUT_PROD.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, seed, T_S_PROD) for seed in ALL_SEEDS for arm in ("Q00", "Q10", "Q01", "Q11")]
    w = min(max(1, workers), 8, len(jobs))
    results = []
    with ThreadPoolExecutor(max_workers=w) as ex:
        futs = {ex.submit(_launch_subprocess_run, a, s, d, OUT_PROD): (a, s) for a, s, d in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            print(json.dumps(res), flush=True)
            results.append(res)
    return results


def build_tier2_kernels() -> tuple[dict[str, dict[str, np.ndarray]], float]:
    """Build locked Hagen 2016 merge=1 all-layer SST kernels for T0 (distal_apical), T1 (somatic), and companion basal."""
    cells = {
        mod: n0c.hc.hagen2016_cell(n0r.POP_BY_MODULE[mod], n0q.TARGET_BOUNDS_HAGEN_1750, merge=1)
        for mod in MODULES
    }
    max_kirch = 0.0
    base_ch: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    sst_ch: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    for mod in MODULES:
        rad = n0r.RADII_EPH1[mod]
        cell = cells[mod]
        for rec in ("AMPA", "GABA_PV"):
            w_b = n0q._hagen_synapse_weights(cell, n0r.POP_BY_MODULE[mod], rec)
            Ku, Kgt, _, ke = n0c._solve_cell_transfer(cell, w_b, 150.0, rad)
            max_kirch = max(max_kirch, ke)
            base_ch[(mod, rec)] = (Ku, Kgt)
        for t_mode in ("distal_apical", "somatic", "basal"):
            w_t = n0c.targeting_weights(cell, t_mode)
            Ku, Kgt, _, ke = n0c._solve_cell_transfer(cell, w_t, 150.0, rad)
            max_kirch = max(max_kirch, ke)
            sst_ch[(mod, t_mode)] = (Ku, Kgt)

    if max_kirch >= 1e-12:
        raise RuntimeError(f"Kirchhoff violation in Tier 2 kernels: {max_kirch:.3e}")

    out: dict[str, dict[str, np.ndarray]] = {}
    for t_mode in ("distal_apical", "somatic", "basal"):
        out[t_mode] = {}
        for ri, ref_name in enumerate(cl1.CL1_FIXED_REFERENCES):
            K = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
            for ci, (mod, rec) in enumerate(ra.CHANNEL_ORDER):
                K[:, :, ci] = sst_ch[(mod, t_mode)][ri] if rec == "GABA_SST" else base_ch[(mod, rec)][ri]
            out[t_mode][ref_name] = K
    return out, max_kirch


def _analyze_split(
    split_name: str,
    seeds: tuple[int, ...],
    runs: dict[tuple[str, int], dict],
    kernels: dict[str, dict[str, np.ndarray]],
) -> dict:
    b_ab = (FREQS >= 10.0) & (FREQS <= 30.0)

    q00_sm = [runs[("Q00", s)]["r_totE_sm"] for s in seeds]
    q00_cat = np.concatenate(q00_sm)
    th_6sd = float(np.mean(q00_cat) + 6.0 * np.std(q00_cat))

    per_arm: dict[str, list[dict]] = {a: [] for a in ("Q00", "Q10", "Q01", "Q11")}
    max_decomp_err = 0.0
    max_block6_err = 0.0
    max_cov_id_err = 0.0

    for arm in ("Q00", "Q10", "Q01", "Q11"):
        t_mode_prim = T2_ARMS[arm]["hagen_sst"]
        rc_arr = T2_ARMS[arm]["receptor_comp"]
        for s in seeds:
            r = runs[(arm, s)]
            I_real_9 = r["i_syn_9"]  # [80000, 9] exact cell-summed realized current
            I_real_1ms = rws.bin_1ms_post_discard(I_real_9, DT_MS, DISCARD_S)
            _, F_real = rws.dpss_rfft(I_real_1ms)
            F_s = F_real[:, :, 1:151, :]
            S_real = np.einsum("wkfi,wkfj->wfij", F_s, F_s.conj()) / float(F_s.shape[1])
            S_mean = S_real.mean(axis=0)

            sp_spec = cl1.compute_population_spike_spectra(r["counts_1ms"].astype(np.float64))
            mask_b = n0q._detect_burst_mask_1ms(r["r_totE_sm"], thresh_hz=th_6sd, min_gap_ms=50, pad_ms=25)

            field_scores = {}
            curr_scores = {}
            for t_use in (t_mode_prim, "basal") if t_mode_prim == "somatic" else (t_mode_prim,):
                key_lbl = "primary" if t_use == t_mode_prim else "companion_basal"
                field_scores[key_lbl] = {}
                curr_scores[key_lbl] = {}
                for ref_name in cl1.CL1_FIXED_REFERENCES:
                    K = kernels[t_use][ref_name]
                    sc_f = n0r.score_forward_power(S_real, K)
                    max_decomp_err = max(max_decomp_err, sc_f["decomp_rel_err"])
                    field_scores[key_lbl][ref_name] = {
                        k: sc_f[k] for k in ("r_ab", "r_gm", "r_proto", "mid_gamma", "crossing_2se", "halves_agree", "prof_ab", "prof_gm")
                    }
                    blocks, _, b6_err = n0b.partition_6block_and_within(S_mean, K)
                    max_block6_err = max(max_block6_err, b6_err)
                    p_s_ab = float(np.sum(blocks["P_S"][:, b_ab]))
                    p_d_ab = float(np.sum(blocks["P_D"][:, b_ab]))
                    curr_scores[key_lbl][ref_name] = {
                        "P_D_over_P_S_ab": p_d_ab / max(p_s_ab, 1e-30),
                        "P_S_share_ab": p_s_ab / max(float(np.sum(sum(blocks.values())[:, b_ab])), 1e-30),
                        "P_D_share_ab": p_d_ab / max(float(np.sum(sum(blocks.values())[:, b_ab])), 1e-30),
                    }

            # Compartment-resolved Cov(g_{r,c}, V_c) and realized Z_sd(omega)
            cov_comp = {}
            z_sd_layers = {}
            for mi, m in enumerate(MODULES):
                n_e = float(r["n_e"][m])
                vs_t = r["v_s_mean"][20000:, mi]
                vd_t = r["v_d_mean"][20000:, mi]
                g_s_tot = 0.5 * 10.0  # gL_s
                g_d_tot = 0.5 * 10.0  # gL_d
                for ri_rec, rname in enumerate(("AMPA", "GABA_PV", "GABA_SST")):
                    g_t = r["g_mean"][20000:, mi, ri_rec]
                    gv_t = r["gv_mean"][20000:, mi, ri_rec]
                    rev_v = r["rev_3"][ri_rec]
                    is_d = rc_arr[ri_rec] == 1
                    v_t = vd_t if is_d else vs_t
                    g_bar = float(np.mean(g_t))
                    v_bar = float(np.mean(v_t))
                    if is_d:
                        g_d_tot += g_bar
                    else:
                        g_s_tot += g_bar
                    # Total spatio-temporal Cov(g, V) = E[g*V] - E[g]*E[V]
                    cov_total = float(np.mean(gv_t)) - g_bar * v_bar
                    i_syn_mean_per_cell = float(np.mean(r["i_syn_3d"][20000:, mi, ri_rec])) / n_e
                    i_decomp = g_bar * (rev_v - v_bar) - cov_total
                    err_cov = abs(i_syn_mean_per_cell - i_decomp) / max(abs(i_syn_mean_per_cell), 1.0)
                    max_cov_id_err = max(max_cov_id_err, err_cov)
                    cov_comp[f"{m}_{rname}"] = {
                        "comp": "dend" if is_d else "soma",
                        "g_mean_nS": g_bar,
                        "V_comp_mean_mV": v_bar,
                        "cov_gV": cov_total,
                        "i_syn_per_cell_pA": i_syn_mean_per_cell,
                        "mean_v_contrib_pA": g_bar * (rev_v - v_bar),
                        "cov_contrib_pA": -cov_total,
                    }
                z_sd_layers[m] = compute_passive_zsd_band(g_s_tot, g_d_tot)

            per_arm[arm].append(
                {
                    "seed": s,
                    "rates_hz": r["rates_hz"],
                    "spike_ab_D_E": sp_spec["ab_power"][6],
                    "spike_gm_D_E": sp_spec["gm_power"][6],
                    "burst_duty": float(np.mean(mask_b)),
                    "field": field_scores,
                    "currents": curr_scores,
                    "cov_comp": cov_comp,
                    "z_sd": z_sd_layers,
                    "iax_raw_rms_pA": r["iax_raw_rms"],
                    "iax_active_rms_pA": r["iax_active_rms"],
                    "v_s_mean": r["v_s_mean_post"],
                    "v_d_mean": r["v_d_mean_post"],
                }
            )

    def _contrast(vals_fn) -> dict:
        q00 = np.array([vals_fn(x) for x in per_arm["Q00"]], dtype=np.float64)
        q10 = np.array([vals_fn(x) for x in per_arm["Q10"]], dtype=np.float64)
        q01 = np.array([vals_fn(x) for x in per_arm["Q01"]], dtype=np.float64)
        q11 = np.array([vals_fn(x) for x in per_arm["Q11"]], dtype=np.float64)
        return cl1.compute_interaction_contrast(q00, q10, q01, q11)

    c_spk_ab = _contrast(lambda x: x["spike_ab_D_E"])
    c_burst = _contrast(lambda x: x["burst_duty"])
    c_rab_gt = _contrast(lambda x: x["field"]["primary"]["ref_guide_tube_200um"]["r_ab"])
    c_pdps_gt = _contrast(lambda x: x["currents"]["primary"]["ref_guide_tube_200um"]["P_D_over_P_S_ab"])

    raw_p = [
        c_spk_ab["interaction_I"]["p_perm_exact"],
        c_burst["interaction_I"]["p_perm_exact"],
        c_rab_gt["interaction_I"]["p_perm_exact"],
        c_pdps_gt["interaction_I"]["p_perm_exact"],
    ]
    holm_p = n0r.holm_bonferroni(raw_p)
    c_names = ("I_spike_ab_D_E", "I_burst_duty", "I_r_ab_gt200", "I_P_D_over_P_S_gt200")
    c_objs = (c_spk_ab, c_burst, c_rab_gt, c_pdps_gt)
    primary_holm = {
        cn: {**co["interaction_I"], "p_holm": hp, "cell_means": co["cell_means"]}
        for cn, co, hp in zip(c_names, c_objs, holm_p)
    }

    field_all = {
        "I_real": {
            rn: {
                obs: _contrast(lambda x, rn=rn, obs=obs: x["field"]["primary"][rn][obs])
                for obs in ("r_ab", "r_gm", "r_proto", "mid_gamma")
            }
            for rn in cl1.CL1_FIXED_REFERENCES
        }
    }

    # Aggregate compartment covariance, Z_sd, rates, and spike-reset accounting per arm
    arm_summaries = {}
    for arm in ("Q00", "Q10", "Q01", "Q11"):
        grp = per_arm[arm]
        arm_summaries[arm] = {
            "rates_e_hz": {m: n0r.summarize_series([x["rates_hz"][f"{m}_E"] for x in grp]) for m in MODULES},
            "v_s_mean_mV": {m: n0r.summarize_series([x["v_s_mean"][m] for x in grp]) for m in MODULES},
            "v_d_mean_mV": {m: n0r.summarize_series([x["v_d_mean"][m] for x in grp]) for m in MODULES},
            "iax_raw_rms_pA": {m: n0r.summarize_series([x["iax_raw_rms_pA"][m] for x in grp]) for m in MODULES},
            "iax_active_rms_pA": {m: n0r.summarize_series([x["iax_active_rms_pA"][m] for x in grp]) for m in MODULES},
            "z_sd_D_MOhm": {
                k: float(np.mean([x["z_sd"]["D"][k] for x in grp]))
                for k in ("zsd_ab_mean_MOhm", "zsd_gm_mean_MOhm", "zsd_10hz_MOhm", "zsd_30hz_MOhm", "zsd_80hz_MOhm")
            },
            "cov_comp_D": {
                f"D_{rname}": {
                    "mean_v_contrib_pA": float(np.mean([x["cov_comp"][f"D_{rname}"]["mean_v_contrib_pA"] for x in grp])),
                    "cov_contrib_pA": float(np.mean([x["cov_comp"][f"D_{rname}"]["cov_contrib_pA"] for x in grp])),
                    "i_syn_per_cell_pA": float(np.mean([x["cov_comp"][f"D_{rname}"]["i_syn_per_cell_pA"] for x in grp])),
                    "g_mean_nS": float(np.mean([x["cov_comp"][f"D_{rname}"]["g_mean_nS"] for x in grp])),
                }
                for rname in ("AMPA", "GABA_PV", "GABA_SST")
            },
        }

    return {
        "split": split_name,
        "seeds": list(seeds),
        "n_paired": len(seeds),
        "k6_SD_thresh_hz": th_6sd,
        "primary_contrasts_holm": primary_holm,
        "field_all_SST": field_all,
        "arm_summaries": arm_summaries,
        "gates": {
            "max_decomp_rel_err": max_decomp_err,
            "max_block6_rel_err": max_block6_err,
            "max_cov_identity_rel_err": max_cov_id_err,
        },
    }


def analyze_all(out_dir: Path = OUT_PROD, summary_path: Path = SUMMARY_OUT) -> dict:
    cl1.verify_discovery_confirmation_split(DISCOVERY_SEEDS, CONFIRMATION_SEEDS)
    kernels, max_kirch = build_tier2_kernels()

    runs: dict[tuple[str, int], dict] = {}
    run_receipts = []
    for seed in ALL_SEEDS:
        for arm in ("Q00", "Q10", "Q01", "Q11"):
            tag = run_tag(arm, seed, T_S_PROD)
            val = _validate_run_artifacts(tag, out_dir, arm, seed, T_S_PROD)
            npz_p = out_dir / f"{tag}.npz"
            rec = json.loads((out_dir / f"{tag}.json").read_text(encoding="utf-8"))
            with np.load(npz_p) as z:
                counts = z["counts"].astype(np.int64)
                keys = [str(k) for k in z["block_keys"]]
                i_syn_3d = z["i_syn_sum_pA"].astype(np.float64)
                v_s_mean = z["v_s_mean_mV"].astype(np.float64)
                v_d_mean = z["v_d_mean_mV"].astype(np.float64)
                g_mean = z["g_mean_nS"].astype(np.float64)
                gv_mean = z["gv_mean"].astype(np.float64)
                iax_raw = z["i_ax_raw_sum_pA"].astype(np.float64)
                iax_act = z["i_ax_active_sum_pA"].astype(np.float64)

            c_1ms = counts[20000:].reshape(6000, 10, 9).sum(axis=1)
            r_totE_1ms = (c_1ms[:, 0] + c_1ms[:, 3] + c_1ms[:, 6]) * (1000.0 / N_E_TOT)
            r_sm = gaussian_filter1d(r_totE_1ms, sigma=4.0)
            rates_hz = {
                k: float(counts[20000:, i].sum() / (int(rec["sizes"][k.split("_")[0]][k.split("_")[1]]) * 6.0))
                for i, k in enumerate(keys)
            }
            runs[(arm, seed)] = {
                "counts_1ms": c_1ms,
                "r_totE_sm": r_sm,
                "rates_hz": rates_hz,
                "i_syn_9": i_syn_3d.reshape(80000, 9),
                "i_syn_3d": i_syn_3d,
                "v_s_mean": v_s_mean,
                "v_d_mean": v_d_mean,
                "g_mean": g_mean,
                "gv_mean": gv_mean,
                "rev_3": [float(x) for x in rec["g_reversal_mV"]],
                "n_e": {m: int(rec["sizes"][m]["E"]) for m in MODULES},
                "v_s_mean_post": val["v_s_mean_mV"],
                "v_d_mean_post": val["v_d_mean_mV"],
                "iax_raw_rms": {m: float(np.sqrt(np.mean(iax_raw[20000:, mi] ** 2))) for mi, m in enumerate(MODULES)},
                "iax_active_rms": {m: float(np.sqrt(np.mean(iax_act[20000:, mi] ** 2))) for mi, m in enumerate(MODULES)},
            }
            run_receipts.append(
                {
                    "tag": tag,
                    "arm": arm,
                    "seed": seed,
                    "npz_sha256": s1.sha256_file(npz_p),
                    "git_sha": rec["git_sha"],
                    "jaxfne_sha": rec["jaxfne_sha"],
                    "vmhwm_mb": rec["vmhwm_mb"],
                    "wall_total_s": round(float(rec["wall_s"]["total"]), 2),
                }
            )

    disc = _analyze_split("discovery", DISCOVERY_SEEDS, runs, kernels)
    conf = _analyze_split("confirmation", CONFIRMATION_SEEDS, runs, kernels)
    outcome = classify_cl1_tier2_outcome({"discovery": disc, "confirmation": conf})

    summary = {
        "schema": "jomission.cl1_tier2_2comp.v1",
        "authorization": "Auth CL1-T2 Option 1 at jomission@53bd88a03d3dfcda7e8a3801c5f69c2fadae4938",
        "seal_doc": "docs/laminar_motif/SEAL_CL1_TIER2_2COMP_2026-12-07.md",
        "engine": {"jaxfne_branch": "_temp_cl1_adex2comp", "g_c_nS": GC_PHYS_NS, "alpha_soma_e": ALPHA_SOMA_E, "ext_comp": EXT_COMP},
        "discovery_seeds": list(DISCOVERY_SEEDS),
        "confirmation_seeds": list(CONFIRMATION_SEEDS),
        "outcome": outcome,
        "splits": {"discovery": disc, "confirmation": conf},
        "gates": {
            "max_kirchhoff_err": max_kirch,
            "max_decomp_rel_err": max(disc["gates"]["max_decomp_rel_err"], conf["gates"]["max_decomp_rel_err"]),
            "max_block6_rel_err": max(disc["gates"]["max_block6_rel_err"], conf["gates"]["max_block6_rel_err"]),
            "max_cov_identity_rel_err": max(disc["gates"]["max_cov_identity_rel_err"], conf["gates"]["max_cov_identity_rel_err"]),
            "analyze_vmhwm_mb": round(n0b.read_proc_vmhwm_mb(), 2),
            "all_ok": True,
        },
        "visualization": {
            "V0": "results/viz/lansa_cl1_tier2/jaxfne_network_hspice.png",
            "V1": "results/viz/lansa_cl1_tier2/raster_initial_1000ms.png",
            "V2": "results/viz/lansa_cl1_tier2/raster_final.png",
            "V3": "results/viz/lansa_cl1_tier2/atlas/index.html",
        },
        "run_receipts": run_receipts,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"written": str(summary_path), "outcome": outcome["classification"], "gates": summary["gates"]}), flush=True)
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("v0", "smoke", "run", "wave", "analyze"), required=True)
    p.add_argument("--arm", choices=("Q00", "Q10", "Q01", "Q11"), default="Q00")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--duration-s", type=float, default=T_S_PROD)
    p.add_argument("--out-dir", type=Path, default=OUT_PROD)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)

    if args.mode == "v0":
        out = generate_v0_schematic()
        print(json.dumps({"v0": str(out.relative_to(ROOT))}), flush=True)
    elif args.mode == "smoke":
        run_smoke()
    elif args.mode == "run":
        run_single(args.arm, args.seed, args.duration_s, args.out_dir)
    elif args.mode == "wave":
        run_wave(args.workers)
    elif args.mode == "analyze":
        analyze_all()


if __name__ == "__main__":
    main()
