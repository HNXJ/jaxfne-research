#!/usr/bin/env python3
"""CL1 Tier 1 Execution, Parity Smoke, and Analysis Driver (Auth CL1 at c8defa4b).

Modes:
  --mode v0      Construct D0 and D1 (no simulation) and write V0 HSPICE-style schematic.
  --mode smoke   Run 1 s smoke for D0 s1, D1 s1, and D0 s11 (parity vs Stage2:Ref s11) + V1 raster.
  --mode run     Execute one simulation (--arm D0|D1 --seed N --duration-s T --out-dir DIR).
  --mode wave    Execute all missing 8 s runs for D0 & D1 across seeds 1..10 in parallel waves.
  --mode analyze Analyze all 20 verified 8 s runs and write results/lansa_nulls/cl1_closed_loop_2x2/summary.json.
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
JAXFNE_SITE_DEFAULT = "/mnt/d/repos/_work/_temp_jaxfne_351f6048"
PY_058 = "/home/hamm/.venvs/jomission058/bin/python"

if os.environ.get("JAXFNE_SITE"):
    if os.environ["JAXFNE_SITE"] not in sys.path:
        sys.path.insert(0, os.environ["JAXFNE_SITE"])
elif Path(JAXFNE_SITE_DEFAULT).is_dir() and JAXFNE_SITE_DEFAULT not in sys.path:
    sys.path.insert(0, JAXFNE_SITE_DEFAULT)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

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
import run_e2_stack as e2s  # noqa: E402

OUT_PROD = ROOT / "outputs" / "lansa_cl1_tier1"
OUT_SMOKE = OUT_PROD / "smoke"
VIZ_DIR = ROOT / "results" / "viz" / "lansa_cl1_tier1"
SUMMARY_OUT = ROOT / "results" / "lansa_nulls" / "cl1_closed_loop_2x2" / "summary.json"
STAGE2_REF_S11_NPZ = ROOT / "outputs" / "pve_kin_1b_stage2" / "pve_kin1b_s2_Ref_s11.npz"

ARMS = {
    "D0": cl1.CL1_DRIVE_LAYOUTS["D0_canonical"],
    "D1": cl1.CL1_DRIVE_LAYOUTS["D1_deep_som_balance"],
}
MODULES = ("S", "M", "D")
POPS = ("E", "PV", "SOM")
TYPE_COLOR = {"E": "#8e24aa", "PV": "#1565c0", "SOM": "#ff9800"}
T_S_PROD = 8.0
DISCARD_S = 2.0
DT_MS = 0.1
V_REF_MV = -65.0
N_E_TOT = 12000.0
RASTER_N = {"E": 200, "PV": 50, "SOM": 50}
ALL_SEEDS = cl1.DISCOVERY_SEEDS + cl1.CONFIRMATION_SEEDS
STOP_RATE_RANGE_HZ = (0.1, 100.0)
STOP_VM_RANGE_MV = (-90.0, -35.0)
FREQS = sc.F.astype(np.float64)


def run_tag(arm: str, seed: int, duration_s: float) -> str:
    t_tok = f"T{int(round(duration_s))}" if abs(duration_s - round(duration_s)) < 1e-9 else f"T{duration_s:.1f}"
    return f"cl1_tier1_{arm}_s{seed}_{t_tok}"


def _box(ax, x: float, y: float, w: float, h: float, text: str, fc: str, ec: str = "#222222", fs: float = 8.0, lw: float = 1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=fs, color="#111111")


def _arrow(ax, x0: float, y0: float, x1: float, y1: float, label: str = "", color: str = "#222222",
           rad: float = 0.0, lx: float = 0.0, ly: float = 0.0, fs: float = 7.2):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>", mutation_scale=11, color=color, lw=1.3,
        )
    )
    if label:
        ax.text(
            (x0 + x1) / 2.0 + lx, (y0 + y1) / 2.0 + ly, label,
            ha="center", va="center", fontsize=fs, color=color, zorder=10,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92),
        )


def generate_v0_schematic(out_path: Path = VIZ_DIR / "jaxfne_network_hspice.png") -> Path:
    """V0 construction schematic: construct D0 and D1 (no simulation) and verify identical structure."""
    c0_info = cl1.inspect_cl1_tier1_config("D0_canonical", seed=1)
    c1_info = cl1.inspect_cl1_tier1_config("D1_deep_som_balance", seed=1)
    if c0_info["sizes"] != c1_info["sizes"] or c0_info["tau_sst"] != c1_info["tau_sst"]:
        raise RuntimeError("D0 and D1 structural mismatch at V0 construction")

    sizes, rho, _, depth = cs.layout(ARMS["D0"])
    p_local = cs.local_p(ARMS["D0"], sizes)
    mods = cs.variant(ARMS["D0"])[1]
    model_d0, _ = cs.construct(
        1, sizes, None, p_local,
        tau_sst_e_ms=c0_info["tau_sst"], k_scale=mods.get("k", 1.0), triple_drive=None,
    )
    edges = cs.edge_table(model_d0)
    n_tot = sum(sum(sizes[m].values()) for m in MODULES)

    fig = plt.figure(figsize=(13.8, 7.6), dpi=180)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.4, 0.9], hspace=0.16)
    ax = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.22, 0.06), 0.51, 0.86, boxstyle="round,pad=0.012", fc="#fafafa", ec="#555555", lw=1.4, ls="--"))
    ax.text(
        0.475, 0.968,
        f"CL1 Tier 1 Coupled 3-Unit Column (N = {n_tot:,}, tau_sst = 15 ms, jaxfne 0.5.9 event): D0 vs D1 (SOM -20/+20 pA)",
        ha="center", va="center", fontsize=8.8, fontweight="bold",
    )

    _box(
        ax, 0.015, 0.36, 0.165, 0.28,
        "x: External Poisson\n560 x 4 Hz (ampa)\nw = 2.5 nS, tau = 2 ms\nE & PV (S, M, D)\nD0: isom = 0/0 pA\nD1: S:SOM -20 pA\n    D:SOM +20 pA\n(seeds s1..5 | s6..10)",
        fc="#eef5ff", ec="#1f4e79", fs=7.5,
    )

    _box(
        ax, 0.27, 0.71, 0.41, 0.17,
        f"Layer S (depth={depth['S']}, rho={rho['S']}, p_loc={p_local['S']:.4f})\n"
        f"E={sizes['S']['E']:,}, PV={sizes['S']['PV']:,}, SOM={sizes['S']['SOM']:,}  [D1: SOM -20 pA]",
        fc="#eef6ff", ec="#1565c0", fs=7.7, lw=1.5,
    )
    _box(
        ax, 0.27, 0.41, 0.41, 0.17,
        f"Layer M (depth={depth['M']}, rho={rho['M']}, p_loc={p_local['M']:.4f})\n"
        f"E={sizes['M']['E']:,}, PV={sizes['M']['PV']:,}, SOM={sizes['M']['SOM']:,}  [FROZEN]",
        fc="#f5f5f5", ec="#555555", fs=7.7,
    )
    _box(
        ax, 0.27, 0.11, 0.41, 0.17,
        f"Layer D (depth={depth['D']}, rho={rho['D']}, p_loc={p_local['D']:.4f})\n"
        f"E={sizes['D']['E']:,}, PV={sizes['D']['PV']:,}, SOM={sizes['D']['SOM']:,}  [D1: SOM +20 pA]",
        fc="#fdeeee", ec="#c62828", fs=7.7, lw=1.5,
    )

    _box(
        ax, 0.78, 0.67, 0.205, 0.22,
        "y1: Spikes & Bursts\n1 ms counts (S/M/D x E/PV/SOM)\n10-30 & 50-150 Hz DPSS\nOCMA k=6 SD bursts",
        fc="#f1f8e9", ec="#33691e", fs=7.4,
    )
    _box(
        ax, 0.78, 0.39, 0.205, 0.22,
        "y2: Realized Charge (C4)\ng_nS & V_E_mean(t) (record_v)\nI_real = g*(E_r - V_E(t))\nvs I_ref = g*(E_r - (-65 mV))",
        fc="#f1f8e9", ec="#558b2f", fs=7.4,
    )
    _box(
        ax, 0.78, 0.11, 0.205, 0.22,
        "y3: Locked H_psi (T0 vs T1)\nHagen 2016 merge=1, Ra=150\nT0=distal_apical, T1=basal\nunipolar_inf & gt_200um",
        fc="#f1f8e9", ec="#689f38", fs=7.4,
    )

    _arrow(ax, 0.18, 0.56, 0.27, 0.79, "(+) ampa / (-) SOM", color="#1f4e79", lx=-0.005, ly=0.04)
    _arrow(ax, 0.18, 0.50, 0.27, 0.50, "(+) ampa", color="#1f4e79", ly=0.03)
    _arrow(ax, 0.18, 0.44, 0.27, 0.20, "(+) ampa / (+) SOM", color="#c62828", lx=-0.005, ly=-0.04)

    sm_e = edges["x_S_M_e_e"] + edges["x_S_M_e_pv"] + edges["x_S_M_e_som"]
    ms_e = edges["x_M_S_e_e"] + edges["x_M_S_e_pv"] + edges["x_M_S_e_som"]
    md_e = edges["x_M_D_e_e"] + edges["x_M_D_e_pv"] + edges["x_M_D_e_som"]
    dm_e = edges["x_D_M_e_e"] + edges["x_D_M_e_pv"] + edges["x_D_M_e_som"]

    _arrow(ax, 0.40, 0.71, 0.40, 0.58, f"FF (+): {sm_e:,}", color="#2e7d32", lx=-0.06)
    _arrow(ax, 0.55, 0.58, 0.55, 0.71, f"FB (+): {ms_e:,}", color="#1565c0", lx=0.06)
    _arrow(ax, 0.40, 0.41, 0.40, 0.28, f"FF (+): {md_e:,}", color="#2e7d32", lx=-0.06)
    _arrow(ax, 0.55, 0.28, 0.55, 0.41, f"FB (+): {dm_e:,}", color="#1565c0", lx=0.06)

    _arrow(ax, 0.68, 0.79, 0.78, 0.78, "spikes", color="#33691e", ly=0.03)
    _arrow(ax, 0.68, 0.50, 0.78, 0.50, "g, V_E", color="#558b2f", ly=0.03)
    _arrow(ax, 0.68, 0.20, 0.78, 0.22, "I_9 -> LFP", color="#689f38", ly=0.03)

    ax_tbl.axis("off")
    rows_tbl = [
        ["Arm / Factor", "Layout / Operator", "Conserved Parameters", "Role in 2x2 Contrast"],
        ["D0 (Canonical)", ARMS["D0"], "N=14,250; tau_sst=15 ms; triple_drive=None", "Q_00 / Q_01 frozen baseline (C1)"],
        ["D1 (Balanced)", ARMS["D1"], "Identical edges/weights/taus; net i_som = 0 pA", "Q_10 / Q_11 dynamical intervention (C3)"],
        ["T0 vs T1 (H_psi)", "distal_apical vs basal (L5E_mean, Ra=150)", "unipolar_inf & ref_guide_tube_200um (no fitting)", "Spatial targeting interaction I_Q (C7)"],
    ]
    tbl = ax_tbl.table(cellText=rows_tbl, cellLoc="left", loc="center", colWidths=[0.16, 0.34, 0.28, 0.22])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)
    tbl.scale(1.0, 1.35)
    for c_idx in range(4):
        tbl[(0, c_idx)].set_facecolor("#e8eef5")
        tbl[(0, c_idx)].set_text_props(weight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _validate_run_artifacts(tag: str, out_dir: Path, expected_arm: str, expected_seed: int, expected_T_s: float) -> dict:
    """Fail-closed validation of run JSON + NPZ against SEAL_CL1_CLOSED_LOOP_2X2_2026-12-07.md."""
    rec = json.loads((out_dir / f"{tag}.json").read_text(encoding="utf-8"))
    if rec.get("jaxfne_version") != "0.5.9":
        raise RuntimeError(f"{tag}: jaxfne_version={rec.get('jaxfne_version')} != 0.5.9")
    if rec.get("edge_delivery") != "event":
        raise RuntimeError(f"{tag}: edge_delivery={rec.get('edge_delivery')} != event")
    if rec.get("jax_devices") != ["cpu:0"]:
        raise RuntimeError(f"{tag}: jax_devices={rec.get('jax_devices')} != ['cpu:0']")
    if rec.get("git_dirty") is not False:
        raise RuntimeError(f"{tag}: git_dirty={rec.get('git_dirty')} != False")
    if rec.get("layout") != ARMS[expected_arm]:
        raise RuntimeError(f"{tag}: layout={rec.get('layout')} != {ARMS[expected_arm]}")
    if rec.get("seed") != expected_seed:
        raise RuntimeError(f"{tag}: seed={rec.get('seed')} != {expected_seed}")
    if abs(float(rec.get("T_s", -1.0)) - expected_T_s) > 1e-9:
        raise RuntimeError(f"{tag}: T_s={rec.get('T_s')} != {expected_T_s}")

    exp_steps = int(round(expected_T_s * 1000.0 / DT_MS))
    with np.load(out_dir / f"{tag}.npz") as z:
        for k in ("counts", "g_nS", "lfp_pA", "v_e_mean_mV", "v_e_std_mV", "block_keys"):
            if k not in z.files:
                raise RuntimeError(f"{tag}: missing {k} in npz")
        for k in ("counts", "g_nS", "lfp_pA", "v_e_mean_mV", "v_e_std_mV"):
            if not np.isfinite(z[k]).all():
                raise RuntimeError(f"{tag}: non-finite values in {k}")
        if z["counts"].shape != (exp_steps, 9):
            raise RuntimeError(f"{tag}: counts shape {z['counts'].shape} != ({exp_steps}, 9)")
        if z["g_nS"].shape != (exp_steps, 9):
            raise RuntimeError(f"{tag}: g_nS shape {z['g_nS'].shape} != ({exp_steps}, 9)")
        if z["v_e_mean_mV"].shape != (exp_steps, 3):
            raise RuntimeError(f"{tag}: v_e_mean_mV shape {z['v_e_mean_mV'].shape} != ({exp_steps}, 3)")
        keys = [str(k) for k in z["block_keys"]]
        counts = z["counts"]
        v_e = z["v_e_mean_mV"]

    i0 = int(round(min(DISCARD_S, 0.2 * expected_T_s) * 1000.0 / DT_MS)) if expected_T_s < 4.0 else int(round(DISCARD_S * 1000.0 / DT_MS))
    dur_s = (counts.shape[0] - i0) * (DT_MS / 1000.0)
    rates_e = {}
    v_means = {}
    for mi, u in enumerate(MODULES):
        idx_e = keys.index(f"{u}_E")
        n_e = int(rec["sizes"][u]["E"])
        r_hz = float(counts[i0:, idx_e].sum() / (n_e * dur_s))
        if r_hz < STOP_RATE_RANGE_HZ[0] or r_hz > STOP_RATE_RANGE_HZ[1]:
            raise RuntimeError(f"{tag}: stop state {u}_E={r_hz:.4f} Hz outside {STOP_RATE_RANGE_HZ}")
        vm = float(np.mean(v_e[i0:, mi]))
        if vm < STOP_VM_RANGE_MV[0] or vm > STOP_VM_RANGE_MV[1]:
            raise RuntimeError(f"{tag}: stop state {u}_E V_m={vm:.3f} mV outside {STOP_VM_RANGE_MV}")
        rates_e[u] = r_hz
        v_means[u] = vm

    return {
        "tag": tag,
        "rates_e_hz": rates_e,
        "v_e_mean_mV": v_means,
        "vmhwm_mb": rec.get("vmhwm_mb"),
        "wall_s": rec.get("wall_s", {}).get("total"),
    }


def run_single(arm: str, seed: int, duration_s: float, out_dir: Path) -> dict:
    """Execute one CL1 Tier 1 simulation with record_v=True voltage summaries."""
    import jax
    import jaxfne as jtfne

    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    lay = ARMS[arm]
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = run_tag(arm, seed, duration_s)

    sizes, rho, p_inter, depth = cs.layout(lay)
    mods = cs.variant(lay)[1]
    tau_sst_e = cs.sst_taus(lay, sizes)
    tau_pv_e = cs.pv_e_taus(lay, sizes)
    delay_pv_e = cs.pv_e_delays(lay, sizes)
    names = list(sizes)

    t0 = time.time()
    p_local = cs.local_p(lay, sizes)
    tdrive = cs.drive_entries(lay, sizes)
    model, rows = cs.construct(
        seed, sizes, p_inter, p_local,
        tau_sst_e_ms=tau_sst_e, k_scale=mods.get("k", 1.0),
        deep_size=mods.get("dsz", 1.0), gaba_scale=mods.get("gi", 1.0),
        triple_drive=tdrive, w_scales=mods.get("w"),
        tau_pv_e_ms=tau_pv_e, delay_pv_e_ms=delay_pv_e,
    )
    t_construct = time.time() - t0

    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    git_st = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)

    drive = c0.drive_spec(0.07, seed)
    sim = jtfne.Simulation(
        duration_ms=duration_s * 1000.0,
        dt_ms=DT_MS,
        poisson_drive=drive,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list", edge_delivery="event"),
    )
    if str(sim.resolved_runtime.actual_dtype) != "float32":
        raise RuntimeError(f"runtime resolved {sim.resolved_runtime.actual_dtype}, float32 required")

    t1 = time.time()
    sig = model.simulate(sim)
    jax.block_until_ready(sig.spikes)
    t_sim = time.time() - t1

    spikes = np.asarray(sig.spikes, dtype=bool)
    v_all = np.asarray(sig.V_m, dtype=np.float32)
    n_steps = spikes.shape[0]
    sl = cs.block_slices(sizes)
    keys = [(m, t) for m in names for t in cs.POPS]

    v_e_mean = np.stack([v_all[:, sl[(m, "E")]].mean(axis=1) for m in names], axis=1).astype(np.float32)
    v_e_std = np.stack([v_all[:, sl[(m, "E")]].std(axis=1) for m in names], axis=1).astype(np.float32)
    i_disc = int(round(min(DISCARD_S, 0.2 * duration_s) * 1000.0 / DT_MS)) if duration_s < 4.0 else int(round(DISCARD_S * 1000.0 / DT_MS))
    pop_vm_stats = {
        f"{m}_{t}": {
            "mean_mV": float(v_all[i_disc:, sl[(m, t)]].mean()),
            "std_mV": float(v_all[i_disc:, sl[(m, t)]].std()),
        }
        for m, t in keys
    }
    del sig, v_all
    gc.collect()

    counts = np.stack([spikes[:, sl[k]].sum(axis=1) for k in keys], axis=1).astype(np.int32)
    g, gcols, gtau, grev = e2s._compute_g_nS(spikes, model, rows, names, n_steps)
    I_proxy = np.abs(g * (V_REF_MV - grev))
    lfp = np.stack(
        [I_proxy[:, [c for c, (m, _) in enumerate(gcols) if m == u]].sum(axis=1) for u in names],
        axis=1,
    ).astype(np.float32)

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
        lfp_pA=lfp,
        g_nS=g.astype(np.float32),
        v_e_mean_mV=v_e_mean,
        v_e_std_mV=v_e_std,
        **raster,
    )

    vmhwm_mb = n0b.read_proc_vmhwm_mb()
    rec = {
        "experiment": "CL1 Tier 1 (Auth CL1 at c8defa4b)",
        "arm": arm,
        "layout": lay,
        "units": names,
        "depth_rel_L4": depth,
        "seed": seed,
        "T_s": duration_s,
        "dt_ms": DT_MS,
        "p_inter": p_inter,
        "k_inter": cs.K_INTER if p_inter is None else None,
        "rho": rho,
        "sizes": sizes,
        "edges": cs.edge_table(model),
        "tau_sst_e_ms": tau_sst_e,
        "modifiers": mods,
        "p_local": p_local,
        "triple_drive": tdrive,
        "g_columns": [list(c) for c in gcols],
        "g_reversal_mV": grev.tolist(),
        "g_tau_ms": gtau.tolist(),
        "pop_vm_post_discard": pop_vm_stats,
        "vmhwm_mb": round(vmhwm_mb, 2),
        "wall_s": {"construct": t_construct, "simulate": t_sim, "total": time.time() - t0},
        "jaxfne_version": jtfne.__version__,
        "jaxfne_file": str(jtfne.__file__),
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
            ax.scatter(tt[sel], y + cell[sel], s=0.6, marker="|", linewidths=0.35, color=TYPE_COLOR[p])
            y += n_row
        ticks.append((top + y) / 2.0)
        labels.append(u)
        y += 12
    ax.set_xlim(t0_ms, t1_ms)
    ax.set_ylim(y - 12, -1)
    ax.set_yticks(ticks, labels, fontsize=8.5, fontweight="bold")


def generate_v1_raster(smoke_dir: Path = OUT_SMOKE, out_path: Path = VIZ_DIR / "raster_initial_1000ms.png") -> Path:
    """V1 initial 1000 ms raster for D0 and D1 (seed 1) + mean E membrane potential traces."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.6), gridspec_kw={"height_ratios": [2.8, 1.0]}, sharex="col", constrained_layout=True)
    for col, arm in enumerate(("D0", "D1")):
        tag = run_tag(arm, 1, 1.0)
        rec = json.loads((smoke_dir / f"{tag}.json").read_text(encoding="utf-8"))
        with np.load(smoke_dir / f"{tag}.npz") as z:
            arr = {k: z[k] for k in z.files}
        _draw_raster(axes[0, col], rec, arr, 0.0, 1000.0)
        axes[0, col].set_title(f"{arm} (seed 1, 0-1000 ms)", fontsize=9.5, fontweight="bold")
        t_ms = np.arange(arr["v_e_mean_mV"].shape[0]) * float(rec["dt_ms"])
        for mi, (u, col_u) in enumerate(zip(MODULES, ("#1f77b4", "#2ca02c", "#d62728"))):
            axes[1, col].plot(t_ms, arr["v_e_mean_mV"][:, mi], lw=0.8, color=col_u, label=f"{u}_E")
        axes[1, col].axhline(V_REF_MV, color="#444444", ls="--", lw=0.8, label="V_ref=-65")
        axes[1, col].set_ylabel("Mean V_E (mV)", fontsize=8.5)
        axes[1, col].set_xlabel("Time (ms)", fontsize=8.5)
        axes[1, col].set_ylim(-74.0, -54.0)
        axes[1, col].grid(alpha=0.25)

    for p in POPS:
        axes[0, 0].scatter([], [], marker="|", color=TYPE_COLOR[p], label=p)
    axes[0, 0].legend(fontsize=7.5, frameon=True, loc="upper right")
    axes[1, 0].legend(fontsize=7.0, frameon=True, ncol=4, loc="lower right")
    fig.suptitle("CL1 Tier 1 V1 Initial 1000 ms Raster & Mean E Voltage (D0 vs D1, seed 1)", fontsize=10.5, fontweight="bold")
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
            "JAXFNE_SITE": JAXFNE_SITE_DEFAULT,
            "JAXFNE_EDGE_DELIVERY": "event",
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
    """Run 1 s smoke for D0 s1, D1 s1, and D0 s11 parity check vs frozen Stage2:Ref s11."""
    OUT_SMOKE.mkdir(parents=True, exist_ok=True)
    jobs = [("D0", 1, 1.0), ("D1", 1, 1.0), ("D0", 11, 1.0)]
    results = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(_launch_subprocess_run, a, s, d, OUT_SMOKE): (a, s) for a, s, d in jobs}
        for fut in as_completed(futs):
            a, s = futs[fut]
            results[f"{a}_s{s}"] = fut.result()

    if not STAGE2_REF_S11_NPZ.is_file():
        raise FileNotFoundError(f"Missing frozen Stage2:Ref s11 archive: {STAGE2_REF_S11_NPZ}")
    with np.load(OUT_SMOKE / f"{run_tag('D0', 11, 1.0)}.npz") as z_new, np.load(STAGE2_REF_S11_NPZ) as z_ref:
        c_diff = int(np.max(np.abs(z_new["counts"] - z_ref["counts"][:10000])))
        g_diff = float(np.max(np.abs(z_new["g_nS"] - z_ref["g_nS"][:10000])))
    if c_diff != 0 or g_diff >= 1e-6:
        raise RuntimeError(f"Stage2:Ref s11 parity check FAILED: counts_max_diff={c_diff}, g_max_diff={g_diff:.3e}")

    v1_path = generate_v1_raster(OUT_SMOKE)
    out = {
        "smoke_runs": results,
        "stage2_ref_s11_parity": {"counts_max_diff": c_diff, "g_nS_max_abs_diff": g_diff, "pass": True},
        "v1_path": str(v1_path.relative_to(ROOT)),
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def run_wave(workers: int) -> list[dict]:
    """Run all missing 8 s D0 and D1 runs for seeds 1..10 in parallel waves."""
    OUT_PROD.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, seed, T_S_PROD) for seed in ALL_SEEDS for arm in ("D0", "D1")]
    w = min(max(1, workers), 10, len(jobs))
    results = []
    with ThreadPoolExecutor(max_workers=w) as ex:
        futs = {ex.submit(_launch_subprocess_run, a, s, d, OUT_PROD): (a, s) for a, s, d in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            print(json.dumps(res), flush=True)
            results.append(res)
    return results


def build_cl1_kernels() -> tuple[dict[str, dict[str, dict[str, np.ndarray]]], float]:
    """Build locked T0/T1 Hagen 2016 merge=1 kernels for unipolar_inf & ref_guide_tube_200um."""
    cells = {
        mod: n0c.hc.hagen2016_cell(n0r.POP_BY_MODULE[mod], n0q.TARGET_BOUNDS_HAGEN_1750, merge=1)
        for mod in MODULES
    }
    max_kirch = 0.0
    base_ch: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    sst_ch: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}

    for mod in MODULES:
        rad = n0r.RADII_EPH1[mod]
        cell = cells[mod]
        for rec in ra.RECEPTORS:
            w_base = n0q._hagen_synapse_weights(cell, n0r.POP_BY_MODULE[mod], rec)
            Ku, Kgt, _, ke = n0c._solve_cell_transfer(cell, w_base, 150.0, rad)
            max_kirch = max(max_kirch, ke)
            base_ch[(mod, rec)] = (Ku, Kgt)
        for t_mode in cl1.CL1_TARGETING_ARMS:
            w_t = n0c.targeting_weights(cell, t_mode)
            Ku, Kgt, _, ke = n0c._solve_cell_transfer(cell, w_t, 150.0, rad)
            max_kirch = max(max_kirch, ke)
            sst_ch[(mod, t_mode)] = (Ku, Kgt)

    if max_kirch >= 1e-12:
        raise RuntimeError(f"Kirchhoff violation in CL1 kernels: {max_kirch:.3e}")

    out: dict[str, dict[str, dict[str, np.ndarray]]] = {
        "primary_D_SST": {t: {} for t in cl1.CL1_TARGETING_ARMS},
        "companion_all_SST": {t: {} for t in cl1.CL1_TARGETING_ARMS},
    }
    for t_mode in cl1.CL1_TARGETING_ARMS:
        for ri, ref_name in enumerate(cl1.CL1_FIXED_REFERENCES):
            K_prim = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
            K_all = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
            for ci, (mod, rec) in enumerate(ra.CHANNEL_ORDER):
                K_all[:, :, ci] = sst_ch[(mod, t_mode)][ri] if rec == "GABA_SST" else base_ch[(mod, rec)][ri]
                if mod == "D" and rec == "GABA_SST":
                    K_prim[:, :, ci] = sst_ch[(mod, t_mode)][ri]
                else:
                    K_prim[:, :, ci] = base_ch[(mod, rec)][ri]
            out["primary_D_SST"][t_mode][ref_name] = K_prim
            out["companion_all_SST"][t_mode][ref_name] = K_all
    return out, max_kirch


def _analyze_split(
    split_name: str,
    seeds: tuple[int, ...],
    runs: dict[tuple[str, int], dict],
    kernels: dict[str, dict[str, dict[str, np.ndarray]]],
) -> dict:
    """Compute all 5 observables and C1-C8 receipts for one seed split."""
    n = len(seeds)
    b_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    b_gm = (FREQS >= 50.0) & (FREQS <= 150.0)
    mod_idx_of_ch = [MODULES.index(m) for m, _ in ra.CHANNEL_ORDER]

    # Calibrate OCMA k=6 SD burst threshold strictly on this split's D0 smooth total-E rate
    d0_sm = [runs[("D0", s)]["r_totE_sm"] for s in seeds]
    d0_cat = np.concatenate(d0_sm)
    th_6sd = float(np.mean(d0_cat) + 6.0 * np.std(d0_cat))

    per_arm_seed: dict[str, list[dict]] = {"D0": [], "D1": []}
    max_decomp_err = 0.0
    max_block6_err = 0.0
    max_parseval_err = 0.0

    for arm in ("D0", "D1"):
        for s in seeds:
            r = runs[(arm, s)]
            g_9 = r["g_9"]
            rev_9 = r["rev_9"]
            v_e = r["v_e_mean_mV"]
            v_e_ch = v_e[:, mod_idx_of_ch]
            i0 = int(round(DISCARD_S * 1000.0 / DT_MS))

            q_charge = cl1.compute_realized_synaptic_charge(g_9[i0:], v_e_ch[i0:], rev_9, DT_MS, V_REF_MV)
            c_1ms = r["counts_1ms"]
            sp_spec = cl1.compute_population_spike_spectra(c_1ms.astype(np.float64))

            # Currents: I_ref vs I_real
            I_ref_full = g_9 * (rev_9[None, :] - V_REF_MV)
            I_real_full = g_9 * (rev_9[None, :] - v_e_ch)
            I_ref_1ms = rws.bin_1ms_post_discard(I_ref_full, DT_MS, DISCARD_S)
            I_real_1ms = rws.bin_1ms_post_discard(I_real_full, DT_MS, DISCARD_S)

            _, F_ref = rws.dpss_rfft(I_ref_1ms)
            _, F_real = rws.dpss_rfft(I_real_1ms)
            F_ref_s = F_ref[:, :, 1:151, :]
            F_real_s = F_real[:, :, 1:151, :]
            S_ref = np.einsum("wkfi,wkfj->wfij", F_ref_s, F_ref_s.conj()) / float(F_ref_s.shape[1])
            S_real = np.einsum("wkfi,wkfj->wfij", F_real_s, F_real_s.conj()) / float(F_real_s.shape[1])

            # Bursts (OCMA k=6 SD)
            mask = n0q._detect_burst_mask_1ms(r["r_totE_sm"], thresh_hz=th_6sd, min_gap_ms=50, pad_ms=25)
            w_b = n0q._smooth_taper_mask(mask, taper_ms=10)
            _, F_b_real = rws.dpss_rfft(I_real_1ms * w_b[:, None])
            _, F_ib_real = rws.dpss_rfft(I_real_1ms * (1.0 - w_b)[:, None])
            p_err = float(np.max(np.abs(F_real - (F_b_real + F_ib_real))) / max(float(np.max(np.abs(F_real))), 1e-30))
            max_parseval_err = max(max_parseval_err, p_err)
            if p_err >= 1e-12:
                raise RuntimeError(f"Burst Parseval failure on {arm} s{s}: {p_err:.3e}")

            S_b_real = np.einsum("wkfi,wkfj->wfij", F_b_real[:, :, 1:151, :], F_b_real[:, :, 1:151, :].conj()) / float(F_b_real.shape[1])

            field_scores = {}
            curr_scores = {}
            for design_key in ("primary_D_SST", "companion_all_SST"):
                field_scores[design_key] = {}
                curr_scores[design_key] = {}
                for cur_mode, S_use in (("I_real", S_real), ("I_ref", S_ref)):
                    field_scores[design_key][cur_mode] = {}
                    curr_scores[design_key][cur_mode] = {}
                    S_mean = S_use.mean(axis=0)
                    for t_mode in cl1.CL1_TARGETING_ARMS:
                        field_scores[design_key][cur_mode][t_mode] = {}
                        curr_scores[design_key][cur_mode][t_mode] = {}
                        for ref_name in cl1.CL1_FIXED_REFERENCES:
                            K = kernels[design_key][t_mode][ref_name]
                            sc_f = n0r.score_forward_power(S_use, K)
                            max_decomp_err = max(max_decomp_err, sc_f["decomp_rel_err"])
                            field_scores[design_key][cur_mode][t_mode][ref_name] = {
                                "r_ab": sc_f["r_ab"],
                                "r_gm": sc_f["r_gm"],
                                "r_proto": sc_f["r_proto"],
                                "mid_gamma": sc_f["mid_gamma"],
                                "crossing_2se": sc_f["crossing_2se"],
                                "halves_agree": sc_f["halves_agree"],
                                "prof_ab": sc_f["prof_ab"],
                                "prof_gm": sc_f["prof_gm"],
                            }

                            blocks, _, b6_err = n0b.partition_6block_and_within(S_mean, K)
                            max_block6_err = max(max_block6_err, b6_err)
                            tot_ab = float(np.sum(sum(blocks.values())[:, b_ab]))
                            tot_gm = float(np.sum(sum(blocks.values())[:, b_gm]))
                            p_s_ab = float(np.sum(blocks["P_S"][:, b_ab]))
                            p_d_ab = float(np.sum(blocks["P_D"][:, b_ab]))
                            p_m_ab = float(np.sum(blocks["P_M"][:, b_ab]))
                            p_i_ab = float(np.sum((blocks["P_SxM"] + blocks["P_SxD"] + blocks["P_MxD"])[:, b_ab]))
                            p_s_gm = float(np.sum(blocks["P_S"][:, b_gm]))
                            p_d_gm = float(np.sum(blocks["P_D"][:, b_gm]))
                            curr_scores[design_key][cur_mode][t_mode][ref_name] = {
                                "P_S_share_ab": p_s_ab / max(tot_ab, 1e-30),
                                "P_M_share_ab": p_m_ab / max(tot_ab, 1e-30),
                                "P_D_share_ab": p_d_ab / max(tot_ab, 1e-30),
                                "P_inter_share_ab": p_i_ab / max(tot_ab, 1e-30),
                                "P_D_over_P_S_ab": p_d_ab / max(p_s_ab, 1e-30),
                                "P_D_over_P_S_gm": p_d_gm / max(p_s_gm, 1e-30),
                                "P_S_share_gm": p_s_gm / max(tot_gm, 1e-30),
                                "P_D_share_gm": p_d_gm / max(tot_gm, 1e-30),
                            }

            K_t0_uni = kernels["primary_D_SST"]["distal_apical"]["unipolar_inf"]
            P_tot_u = np.einsum("cfi,wfij,cfj->wcf", K_t0_uni, S_real, K_t0_uni.conj()).real.mean(axis=0)
            P_br_u = np.einsum("cfi,wfij,cfj->wcf", K_t0_uni, S_b_real, K_t0_uni.conj()).real.mean(axis=0)
            br_share_ab = float(np.sum(P_br_u[:, b_ab]) / max(float(np.sum(P_tot_u[:, b_ab])), 1e-30))
            br_share_gm = float(np.sum(P_br_u[:, b_gm]) / max(float(np.sum(P_tot_u[:, b_gm])), 1e-30))

            per_arm_seed[arm].append(
                {
                    "seed": s,
                    "rates_hz": r["rates_hz"],
                    "v_e_mean_mV": q_charge["mean_v_mV"][0::3],
                    "q_real_pC": q_charge["q_real_pC"],
                    "q_ref_pC": q_charge["q_ref_pC"],
                    "q_rel_discrepancy": q_charge["rel_discrepancy"],
                    "spike_spectra": sp_spec,
                    "burst_duty_cycle": float(np.mean(mask)),
                    "burst_power_share_ab": br_share_ab,
                    "burst_power_share_gm": br_share_gm,
                    "field": field_scores,
                    "currents": curr_scores,
                }
            )

    def _agg_2x2(design_key: str, section: str, cur_mode: str, ref_name: str, obs: str) -> dict:
        q00 = [x[section][design_key][cur_mode]["distal_apical"][ref_name][obs] for x in per_arm_seed["D0"]]
        q10 = [x[section][design_key][cur_mode]["distal_apical"][ref_name][obs] for x in per_arm_seed["D1"]]
        q01 = [x[section][design_key][cur_mode]["basal"][ref_name][obs] for x in per_arm_seed["D0"]]
        q11 = [x[section][design_key][cur_mode]["basal"][ref_name][obs] for x in per_arm_seed["D1"]]
        res = cl1.compute_interaction_contrast(np.array(q00), np.array(q10), np.array(q01), np.array(q11))
        if section == "field" and obs in ("r_ab", "r_gm"):
            res["mean_profiles"] = {
                t_m: {
                    arm_k: np.mean([x["field"][design_key][cur_mode][t_m][ref_name][f"prof_{obs[-2:]}"] for x in per_arm_seed[arm_k]], axis=0).tolist()
                    for arm_k in ("D0", "D1")
                }
                for t_m in cl1.CL1_TARGETING_ARMS
            }
        return res

    field_prim = {
        cm: {
            rn: {obs: _agg_2x2("primary_D_SST", "field", cm, rn, obs) for obs in ("r_ab", "r_gm", "r_proto", "mid_gamma")}
            for rn in cl1.CL1_FIXED_REFERENCES
        }
        for cm in ("I_real", "I_ref")
    }
    field_comp = {
        cm: {
            rn: {obs: _agg_2x2("companion_all_SST", "field", cm, rn, obs) for obs in ("r_ab", "r_gm", "r_proto", "mid_gamma")}
            for rn in cl1.CL1_FIXED_REFERENCES
        }
        for cm in ("I_real", "I_ref")
    }
    curr_prim = {
        cm: {
            rn: {
                obs: _agg_2x2("primary_D_SST", "currents", cm, rn, obs)
                for obs in ("P_S_share_ab", "P_M_share_ab", "P_D_share_ab", "P_inter_share_ab", "P_D_over_P_S_ab", "P_D_over_P_S_gm")
            }
            for rn in cl1.CL1_FIXED_REFERENCES
        }
        for cm in ("I_real", "I_ref")
    }
    # Alias P_D_over_P_S -> P_D_over_P_S_ab for deterministic classifier
    for cm in ("I_real", "I_ref"):
        for rn in cl1.CL1_FIXED_REFERENCES:
            curr_prim[cm][rn]["P_D_over_P_S"] = curr_prim[cm][rn]["P_D_over_P_S_ab"]

    # Spike spectra & firing rates (D1 - D0, plus exact I_spike == 0 receipt)
    pop_names = [f"{m}_{p}" for m in MODULES for p in POPS]
    spike_contrasts = {}
    for pi, pname in enumerate(pop_names):
        r0 = [x["rates_hz"][pname] for x in per_arm_seed["D0"]]
        r1 = [x["rates_hz"][pname] for x in per_arm_seed["D1"]]
        ab0 = np.array([x["spike_spectra"]["ab_power"][pi] for x in per_arm_seed["D0"]])
        ab1 = np.array([x["spike_spectra"]["ab_power"][pi] for x in per_arm_seed["D1"]])
        gm0 = np.array([x["spike_spectra"]["gm_power"][pi] for x in per_arm_seed["D0"]])
        gm1 = np.array([x["spike_spectra"]["gm_power"][pi] for x in per_arm_seed["D1"]])
        spike_contrasts[pname] = {
            "rate_hz_D0": n0r.summarize_series(r0),
            "rate_hz_D1": n0r.summarize_series(r1),
            "rate_diff_D1_minus_D0": n0r.paired_stats(r1, r0),
            "ab_spike_2x2": cl1.compute_interaction_contrast(ab0, ab1, ab0, ab1),
            "gm_spike_2x2": cl1.compute_interaction_contrast(gm0, gm1, gm0, gm1),
        }

    # Bursts (D1 - D0, plus exact I_burst == 0 receipt)
    bd0 = np.array([x["burst_duty_cycle"] for x in per_arm_seed["D0"]])
    bd1 = np.array([x["burst_duty_cycle"] for x in per_arm_seed["D1"]])
    bs0 = np.array([x["burst_power_share_ab"] for x in per_arm_seed["D0"]])
    bs1 = np.array([x["burst_power_share_ab"] for x in per_arm_seed["D1"]])
    burst_summary = {
        "k6_SD_thresh_hz": th_6sd,
        "duty_cycle_2x2": cl1.compute_interaction_contrast(bd0, bd1, bd0, bd1),
        "power_share_ab_2x2": cl1.compute_interaction_contrast(bs0, bs1, bs0, bs1),
    }

    # Realized charge summary across 9 channels
    ch_names = [f"{m}_{r}" for m, r in ra.CHANNEL_ORDER]
    charge_summary = {}
    for ci, cname in enumerate(ch_names):
        qr0 = [x["q_real_pC"][ci] for x in per_arm_seed["D0"]]
        qf0 = [x["q_ref_pC"][ci] for x in per_arm_seed["D0"]]
        rd0 = [x["q_rel_discrepancy"][ci] for x in per_arm_seed["D0"]]
        qr1 = [x["q_real_pC"][ci] for x in per_arm_seed["D1"]]
        qf1 = [x["q_ref_pC"][ci] for x in per_arm_seed["D1"]]
        rd1 = [x["q_rel_discrepancy"][ci] for x in per_arm_seed["D1"]]
        charge_summary[cname] = {
            "D0_q_real_pC": n0r.summarize_series(qr0),
            "D0_q_ref_pC": n0r.summarize_series(qf0),
            "D0_rel_discrepancy": n0r.summarize_series(rd0),
            "D1_q_real_pC": n0r.summarize_series(qr1),
            "D1_q_ref_pC": n0r.summarize_series(qf1),
            "D1_rel_discrepancy": n0r.summarize_series(rd1),
            "D1_minus_D0_q_real": n0r.paired_stats(qr1, qr0),
        }

    v_e_summary = {
        u: {
            "D0_mV": n0r.summarize_series([x["v_e_mean_mV"][ui] for x in per_arm_seed["D0"]]),
            "D1_mV": n0r.summarize_series([x["v_e_mean_mV"][ui] for x in per_arm_seed["D1"]]),
            "D1_minus_D0_mV": n0r.paired_stats(
                [x["v_e_mean_mV"][ui] for x in per_arm_seed["D1"]],
                [x["v_e_mean_mV"][ui] for x in per_arm_seed["D0"]],
            ),
        }
        for ui, u in enumerate(MODULES)
    }

    max_i_spike = max(
        abs(v["ab_spike_2x2"]["interaction_I"]["mean"]) + abs(v["gm_spike_2x2"]["interaction_I"]["mean"])
        for v in spike_contrasts.values()
    )
    max_i_burst = abs(burst_summary["duty_cycle_2x2"]["interaction_I"]["mean"])

    return {
        "split": split_name,
        "seeds": list(seeds),
        "n_paired": n,
        "field_primary_D_SST": field_prim,
        "field_companion_all_SST": field_comp,
        "currents_primary_D_SST": curr_prim,
        "spike_contrasts": spike_contrasts,
        "burst_summary": burst_summary,
        "realized_charge_summary": charge_summary,
        "v_e_mean_summary": v_e_summary,
        "gates": {
            "max_decomp_rel_err": max_decomp_err,
            "max_block6_rel_err": max_block6_err,
            "max_burst_parseval_err": max_parseval_err,
            "max_abs_I_spike": max_i_spike,
            "max_abs_I_burst": max_i_burst,
        },
    }


def analyze_all(out_dir: Path = OUT_PROD, summary_path: Path = SUMMARY_OUT) -> dict:
    """Analyze all 20 verified 8 s runs and write summary.json."""
    cl1.verify_discovery_confirmation_split(cl1.DISCOVERY_SEEDS, cl1.CONFIRMATION_SEEDS)
    kernels, max_kirch = build_cl1_kernels()

    runs: dict[tuple[str, int], dict] = {}
    run_receipts = []
    for seed in ALL_SEEDS:
        for arm in ("D0", "D1"):
            tag = run_tag(arm, seed, T_S_PROD)
            val = _validate_run_artifacts(tag, out_dir, arm, seed, T_S_PROD)
            npz_p = out_dir / f"{tag}.npz"
            rec = json.loads((out_dir / f"{tag}.json").read_text(encoding="utf-8"))
            with np.load(npz_p) as z:
                counts = z["counts"].astype(np.int64)
                g_9 = z["g_nS"].astype(np.float64)
                v_e_mean = z["v_e_mean_mV"].astype(np.float64)
                keys = [str(k) for k in z["block_keys"]]

            c_1ms = counts[20000:].reshape(6000, 10, 9).sum(axis=1)
            r_totE_1ms = (c_1ms[:, 0] + c_1ms[:, 3] + c_1ms[:, 6]) * (1000.0 / N_E_TOT)
            r_sm = gaussian_filter1d(r_totE_1ms, sigma=4.0)
            dur_s = 6.0
            rates_hz = {
                k: float(counts[20000:, i].sum() / (int(rec["sizes"][k.split("_")[0]][k.split("_")[1]]) * dur_s))
                for i, k in enumerate(keys)
            }
            runs[(arm, seed)] = {
                "tag": tag,
                "g_9": g_9,
                "rev_9": np.array(rec["g_reversal_mV"], dtype=np.float64),
                "v_e_mean_mV": v_e_mean,
                "counts_1ms": c_1ms,
                "r_totE_sm": r_sm,
                "rates_hz": rates_hz,
            }
            run_receipts.append(
                {
                    "tag": tag,
                    "arm": arm,
                    "seed": seed,
                    "npz_sha256": s1.sha256_file(npz_p),
                    "git_sha": rec["git_sha"],
                    "vmhwm_mb": rec["vmhwm_mb"],
                    "wall_total_s": round(float(rec["wall_s"]["total"]), 2),
                    "rates_e_hz": val["rates_e_hz"],
                    "v_e_mean_mV": val["v_e_mean_mV"],
                }
            )

    disc_res = _analyze_split("discovery", cl1.DISCOVERY_SEEDS, runs, kernels)
    conf_res = _analyze_split("confirmation", cl1.CONFIRMATION_SEEDS, runs, kernels)
    pooled_exp = _analyze_split("pooled_exploratory_only", ALL_SEEDS, runs, kernels)
    outcome = cl1.classify_cl1_tier1_outcome({"discovery": disc_res, "confirmation": conf_res})

    summary = {
        "schema": "jomission.cl1_tier1_closed_loop_2x2.v1",
        "authorization": "Auth CL1 Tier 1 at c8defa4bebfe075fbff57cbdb35afdd50a42289e",
        "seal_doc": "docs/laminar_motif/SEAL_CL1_CLOSED_LOOP_2X2_2026-12-07.md",
        "engine": {"jaxfne_version": "0.5.9", "jaxfne_site": JAXFNE_SITE_DEFAULT, "edge_delivery": "event", "device": "cpu:0"},
        "arms": ARMS,
        "discovery_seeds": list(cl1.DISCOVERY_SEEDS),
        "confirmation_seeds": list(cl1.CONFIRMATION_SEEDS),
        "outcome": outcome,
        "splits": {"discovery": disc_res, "confirmation": conf_res},
        "exploratory_pooled_s1_10": pooled_exp,
        "gates": {
            "max_kirchhoff_err": max_kirch,
            "max_decomp_rel_err": max(disc_res["gates"]["max_decomp_rel_err"], conf_res["gates"]["max_decomp_rel_err"]),
            "max_block6_rel_err": max(disc_res["gates"]["max_block6_rel_err"], conf_res["gates"]["max_block6_rel_err"]),
            "max_burst_parseval_err": max(disc_res["gates"]["max_burst_parseval_err"], conf_res["gates"]["max_burst_parseval_err"]),
            "max_abs_I_spike": max(disc_res["gates"]["max_abs_I_spike"], conf_res["gates"]["max_abs_I_spike"]),
            "max_abs_I_burst": max(disc_res["gates"]["max_abs_I_burst"], conf_res["gates"]["max_abs_I_burst"]),
            "analyze_vmhwm_mb": round(n0b.read_proc_vmhwm_mb(), 2),
            "all_ok": True,
        },
        "visualization": {
            "V0": "results/viz/lansa_cl1_tier1/jaxfne_network_hspice.png",
            "V1": "results/viz/lansa_cl1_tier1/raster_initial_1000ms.png",
            "V2": "results/viz/lansa_cl1_tier1/raster_final.png",
            "V3": "results/viz/lansa_cl1_tier1/atlas/index.html",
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
    p.add_argument("--arm", choices=("D0", "D1"), default="D0")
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
