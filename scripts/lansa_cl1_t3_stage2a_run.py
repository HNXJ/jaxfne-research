#!/usr/bin/env python3
"""H_CL1_T3 Stage 2A: Minimal 2x2 (Factor A: FF Routing x Factor C: Layer-S SST Shunting).

Modes:
  --mode run        Execute one C1 simulation (--arm A0_B0_C1|A1_B0_C1 --seed N --duration-s T --i-som P --out-dir DIR).
  --mode calibrate  Run 1.0 s C1 dose calibration (30/60/90 pA), generate V0/V1, write stage2a_qual_summary.json.
  --mode wave       Execute 16 new 8.0 s C1 runs (A0_B0_C1, A1_B0_C1 x s1..s8) at calibrated i_som_s_pA.
  --mode analyze    Analyze 32 runs (16 sealed Stage 1 C0 + 16 Stage 2A C1) -> stage2a_summary.json.
  --mode viz        Generate V2 (raster_final.png), fig1, fig2, and V3 (atlas/index.html).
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

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_JAXFNE = Path("/mnt/e/repos/jaxfne")
if os.environ.get("JAXFNE_SITE"):
    _jf_site = os.environ["JAXFNE_SITE"]
    if _jf_site not in sys.path:
        sys.path.insert(0, _jf_site)

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lansa_cl1_closed_loop_2x2 as cl1  # noqa: E402
import lansa_cl1_figures as cl1f  # noqa: E402
import lansa_cl1_t3_stage1_qual as s1q  # noqa: E402
import lansa_cl1_t3_stage1_run as s1r  # noqa: E402
import lansa_cl1_tier2_run as t2r  # noqa: E402
import lansa_node0_replay as n0r  # noqa: E402

jax = s1q.jax
jtfne, ca, ea2 = s1q.jtfne, s1q.ca, s1q.ea2
c0 = s1q.c0
cs = s1q.cs

OUT_CALIB = ROOT / "outputs" / "lansa_cl1_t3_stage2a" / "calib"
OUT_PROD = ROOT / "outputs" / "lansa_cl1_t3_stage2a" / "prod"
VIZ_DIR = ROOT / "results" / "viz" / "lansa_cl1_tier3_stage2a"
QUAL_OUT = ROOT / "results" / "lansa_nulls" / "cl1_tier3_stage2a_qual" / "stage2a_qual_summary.json"
SUMMARY_OUT = ROOT / "results" / "lansa_nulls" / "cl1_tier3_stage2a" / "stage2a_summary.json"

C1_ARMS = {
    "A0_B0_C1": {"base_arm": "A0_B0_C0", "label": "A0_C1 (FF->dend, +SST)"},
    "A1_B0_C1": {"base_arm": "A1_B0_C0", "label": "A1_C1 (FF->soma, +SST)"},
}
SEEDS = tuple(range(1, 9))
T_PROD_S = 8.0
DISCARD_S = 2.0
A_TONE_PA = 2.5


def run_tag_c1(arm: str, seed: int, duration_s: float, i_som_s_pA: float | None = None) -> str:
    t_tok = f"T{int(round(duration_s))}" if abs(duration_s - round(duration_s)) < 1e-9 else f"T{duration_s:.1f}"
    if i_som_s_pA is not None and duration_s < 4.0:
        return f"cl1_t3_s2a_{arm}_s{seed}_{t_tok}_som{int(round(i_som_s_pA))}"
    return f"cl1_t3_s2a_{arm}_s{seed}_{t_tok}"


def _validate_c1_artifacts(tag: str, out_dir: Path, expected_arm: str, expected_seed: int, expected_T_s: float) -> dict:
    rec = json.loads((out_dir / f"{tag}.json").read_text(encoding="utf-8"))
    if rec.get("arm") != expected_arm or rec.get("seed") != expected_seed:
        raise RuntimeError(f"{tag}: arm/seed mismatch")
    if abs(float(rec.get("T_s", -1.0)) - expected_T_s) > 1e-9:
        raise RuntimeError(f"{tag}: T_s mismatch")
    exp_steps = int(round(expected_T_s * 1000.0 / s1q.DT_MS))
    with np.load(out_dir / f"{tag}.npz") as z:
        for k in ("counts", "block_keys", "v_s_mean_mV", "v_d_mean_mV", "g_mean_nS", "gv_mean", "i_syn_sum_pA", "i_ax_raw_sum_pA", "i_ax_active_sum_pA", "i_ax_solved_sum_pA"):
            if k not in z.files:
                raise RuntimeError(f"{tag}: missing {k}")
            if k != "block_keys" and not np.isfinite(z[k]).all():
                raise RuntimeError(f"{tag}: non-finite in {k}")
        if z["counts"].shape != (exp_steps, 9) or z["g_mean_nS"].shape != (exp_steps, 3, 6):
            raise RuntimeError(f"{tag}: shape mismatch")
        keys = [str(k) for k in z["block_keys"]]
        counts, vs, vd, g_m = z["counts"], z["v_s_mean_mV"], z["v_d_mean_mV"], z["g_mean_nS"]

    discard_s = 0.2 if expected_T_s < 4.0 else DISCARD_S
    i0 = int(round(discard_s * 1000.0 / s1q.DT_MS))
    dur_s = (counts.shape[0] - i0) * (s1q.DT_MS / 1000.0)
    rates_e, vs_m, vd_m = {}, {}, {}
    for mi, u in enumerate(s1q.MODULES):
        r_hz = float(counts[i0:, keys.index(f"{u}_E")].sum() / (int(rec["sizes"][u]["E"]) * dur_s))
        if r_hz < s1q.STOP_RATE_RANGE_HZ[0] or r_hz > s1q.STOP_RATE_RANGE_HZ[1]:
            raise RuntimeError(f"{tag}: stop state {u}_E={r_hz:.4f} Hz")
        m_vs, m_vd = float(np.mean(vs[i0:, mi])), float(np.mean(vd[i0:, mi]))
        if not (s1q.STOP_VM_RANGE_MV[0] <= m_vs <= s1q.STOP_VM_RANGE_MV[1] and s1q.STOP_VM_RANGE_MV[0] <= m_vd <= s1q.STOP_VM_RANGE_MV[1]):
            raise RuntimeError(f"{tag}: stop state V_s/V_d={m_vs:.2f}/{m_vd:.2f} mV")
        rates_e[u], vs_m[u], vd_m[u] = r_hz, m_vs, m_vd

    s_som_hz = float(counts[i0:, keys.index("S_SOM")].sum() / (int(rec["sizes"]["S"]["SOM"]) * dur_s))
    s_e_g_sst = float(np.mean(g_m[i0:, 0, 5]))
    return {
        "tag": tag,
        "arm": expected_arm,
        "seed": expected_seed,
        "i_som_s_pA": rec["i_som_s_pA"],
        "rates_e_hz": rates_e,
        "s_som_hz": s_som_hz,
        "s_e_g_sst_dend_nS": s_e_g_sst,
        "v_s_mean_mV": vs_m,
        "v_d_mean_mV": vd_m,
        "mem": rec["mem"],
        "wall_s": rec["wall_s"],
    }


def run_single_c1(arm: str, seed: int, duration_s: float, i_som_s_pA: float, out_dir: Path) -> dict:
    """Execute one C1 run (identical to Stage 1 except +i_som_s_pA onto S_SOM soma)."""
    if arm not in C1_ARMS:
        raise ValueError(f"Unknown Stage 2A C1 arm {arm!r}")
    base_arm = C1_ARMS[arm]["base_arm"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = run_tag_c1(arm, seed, duration_s, i_som_s_pA)

    sizes, _, p_inter, _ = cs.layout(s1q.LAYOUT_D0)
    mods = cs.variant(s1q.LAYOUT_D0)[1]
    tau_sst_e = cs.sst_taus(s1q.LAYOUT_D0, sizes)
    names = list(sizes)

    t0 = time.time()
    p_local = cs.local_p(s1q.LAYOUT_D0, sizes)
    tdrive = cs.drive_entries(s1q.LAYOUT_D0, sizes)
    model, rows = cs.construct(
        seed, sizes, p_inter, p_local,
        tau_sst_e_ms=tau_sst_e, k_scale=mods.get("k", 1.0), triple_drive=tdrive,
    )
    ecomp, ecomp_meta = s1q.build_stage1_edge_compartment(model, rows, base_arm)
    t_construct = time.time() - t0

    jf_sha = subprocess.run(["git", "-C", str(CANONICAL_JAXFNE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    drive = c0.drive_spec(0.07, seed)
    sim = jtfne.Simulation(
        duration_ms=duration_s * 1000.0, dt_ms=s1q.DT_MS, poisson_drive=drive,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list", edge_delivery="event"),
    )
    kargs = ca.adex_kernel_args(model, s1q.DT_MS, dtype="float32")
    ext_kw = ca.adex_external_drive_kwargs(model, sim)
    i_ext_const = kargs.pop("I_ext_pA", None)
    for k in ("edge0_pre", "edge0_post", "edge0_weight_nS", "edge0_receptor", "intra_step_rounds"):
        kargs.pop(k, None)

    sl = cs.block_slices(sizes)
    n_tot = len(rows)
    u_m, u_s, probe_meta = s1q.build_orthogonal_multisine(sim.n_steps, s1q.DT_MS, seed, A_TONE_PA)

    i_ext_s = np.zeros((sim.n_steps, n_tot), dtype=np.float32)
    if i_ext_const is not None:
        i_ext_s += np.asarray(i_ext_const, dtype=np.float32)[None, :]
    i_ext_s[:, sl[("M", "E")]] += u_m[:, None].astype(np.float32)
    i_ext_s[:, sl[("S", "E")]] += u_s[:, None].astype(np.float32)
    i_ext_s[:, sl[("S", "SOM")]] += np.float32(i_som_s_pA)

    is_e = np.array([r["cell_type"] == "E" for r in rows], dtype=bool)
    alpha_arr = np.where(is_e, s1q.ALPHA_SOMA_E, 1.0).astype(np.float32)
    gc_arr = np.where(is_e, s1q.GC_PHYS_NS, 0.0).astype(np.float32)

    keys = [(m, t) for m in names for t in cs.POPS]
    g_masks = np.zeros((3, n_tot), dtype=bool)
    for mi, m in enumerate(names):
        g_masks[mi, sl[(m, "E")]] = True

    t1 = time.time()
    out = ea2.simulate_adex2comp(
        **kargs, **ext_kw, n_steps=sim.n_steps, dt_ms=s1q.DT_MS,
        alpha_soma=alpha_arr, g_c_nS=gc_arr, edge_compartment=ecomp,
        ext_comp=s1q.EXT_COMP, I_ext_s_pA=i_ext_s, group_masks=g_masks, edge_delivery="event",
    )
    jax.block_until_ready(out["spikes"])
    t_sim = time.time() - t1

    spikes = np.asarray(out["spikes"], dtype=bool)
    vs_m = np.asarray(out["v_s_mean_mV"], dtype=np.float32)
    vd_m = np.asarray(out["v_d_mean_mV"], dtype=np.float32)
    g_mean = np.asarray(out["g_mean_nS"], dtype=np.float32)
    gv_mean = np.asarray(out["gv_mean"], dtype=np.float32)
    i_syn = np.asarray(out["i_syn_sum_pA"], dtype=np.float32)
    iax_raw = np.asarray(out["i_ax_raw_sum_pA"], dtype=np.float32)
    iax_act = np.asarray(out["i_ax_active_sum_pA"], dtype=np.float32)
    iax_sol = np.asarray(out["i_ax_solved_sum_pA"], dtype=np.float32)
    del out, i_ext_s
    gc.collect()

    counts = np.stack([spikes[:, sl[k]].sum(axis=1) for k in keys], axis=1).astype(np.int32)
    rng = np.random.default_rng(0)
    raster = {}
    for k in keys:
        idx = np.arange(sl[k].start, sl[k].stop)
        pick = np.sort(rng.choice(idx, size=min(s1q.RASTER_N[k[1]], idx.size), replace=False))
        st_idx, cell = np.nonzero(spikes[:, pick])
        raster[f"{k[0]}_{k[1]}_t"] = st_idx.astype(np.int32)
        raster[f"{k[0]}_{k[1]}_c"] = cell.astype(np.int16)

    np.savez_compressed(
        out_dir / f"{tag}.npz",
        counts=counts, block_keys=np.array([f"{m}_{t}" for m, t in keys]),
        v_s_mean_mV=vs_m, v_d_mean_mV=vd_m, g_mean_nS=g_mean, gv_mean=gv_mean,
        i_syn_sum_pA=i_syn, i_ax_raw_sum_pA=iax_raw, i_ax_active_sum_pA=iax_act,
        i_ax_solved_sum_pA=iax_sol, u_m_pA=u_m.astype(np.float32), u_s_pA=u_s.astype(np.float32),
        **raster,
    )

    st = model.static["adex"]
    rec = {
        "experiment": "H_CL1_T3 Stage 2A (Factor A x Factor C)",
        "arm": arm, "base_arm": base_arm, "arm_spec": C1_ARMS[arm],
        "layout": s1q.LAYOUT_D0, "seed": seed, "T_s": duration_s, "dt_ms": s1q.DT_MS,
        "i_som_s_pA": float(i_som_s_pA), "g_c_nS": s1q.GC_PHYS_NS, "alpha_soma_e": s1q.ALPHA_SOMA_E,
        "ext_comp": s1q.EXT_COMP, "sizes": sizes, "edge_compartment_meta": ecomp_meta,
        "probe": probe_meta, "receptors": list(st["receptor_names"]),
        "g_reversal_mV": list(st["receptor_reversal_mV"]),
        "mem": s1q.read_proc_mem_mb(),
        "wall_s": {"construct": round(t_construct, 3), "simulate": round(t_sim, 3), "total": round(time.time() - t0, 3)},
        "jaxfne_head_sha": jf_sha, "jaxfne_code_sha": s1q.PHASE_B_CODE_SHA,
        "edge_delivery": "event", "jax_devices": [str(x) for x in jax.devices()],
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    summary = _validate_c1_artifacts(tag, out_dir, arm, seed, duration_s)
    print(json.dumps(summary), flush=True)
    return summary


def _launch_c1_subprocess(arm: str, seed: int, duration_s: float, i_som_s_pA: float, out_dir: Path) -> dict:
    tag = run_tag_c1(arm, seed, duration_s, i_som_s_pA)
    npz_p, json_p = out_dir / f"{tag}.npz", out_dir / f"{tag}.json"
    if npz_p.is_file() and json_p.is_file():
        res = _validate_c1_artifacts(tag, out_dir, arm, seed, duration_s)
        res["skipped"] = True
        return res

    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "JAXFNE_SITE": str(CANONICAL_JAXFNE), "JAX_PLATFORMS": "cpu",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    cmd = [
        s1q.PY_058, "-u", str(Path(__file__).resolve()),
        "--mode", "run", "--arm", arm, "--seed", str(seed),
        "--duration-s", str(duration_s), "--i-som", str(i_som_s_pA), "--out-dir", str(out_dir),
    ]
    log_p = out_dir / f"{tag}.log"
    with log_p.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0 or not (npz_p.is_file() and json_p.is_file()):
        tail = log_p.read_text(encoding="utf-8", errors="ignore")[-800:]
        raise RuntimeError(f"Subprocess {tag} failed (rc={proc.returncode}):\n{tail}")
    res = _validate_c1_artifacts(tag, out_dir, arm, seed, duration_s)
    res["skipped"] = False
    return res


def _baseline_smoke_metrics(arm: str) -> dict:
    tag = s1q.run_tag(arm, 1, 1.0)
    rec = json.loads((s1q.OUT_SMOKE / f"{tag}.json").read_text(encoding="utf-8"))
    with np.load(s1q.OUT_SMOKE / f"{tag}.npz") as z:
        counts, keys, g_m = z["counts"], [str(k) for k in z["block_keys"]], z["g_mean_nS"]
    i0 = int(round(0.2 * 1000.0 / s1q.DT_MS))
    dur_s = (counts.shape[0] - i0) * (s1q.DT_MS / 1000.0)
    return {
        "S_E_hz": float(counts[i0:, keys.index("S_E")].sum() / (int(rec["sizes"]["S"]["E"]) * dur_s)),
        "S_SOM_hz": float(counts[i0:, keys.index("S_SOM")].sum() / (int(rec["sizes"]["S"]["SOM"]) * dur_s)),
        "S_E_g_sst_dend_nS": float(np.mean(g_m[i0:, 0, 5])),
    }


def _generate_v0_s2a(chosen_dose: float) -> Path:
    sizes, rho, _, depth = cs.layout(s1q.LAYOUT_D0)
    p_local = cs.local_p(s1q.LAYOUT_D0, sizes)
    mods = cs.variant(s1q.LAYOUT_D0)[1]
    model, _ = cs.construct(1, sizes, None, p_local, tau_sst_e_ms=cs.sst_taus(s1q.LAYOUT_D0, sizes), k_scale=mods.get("k", 1.0))
    edges = cs.edge_table(model)
    n_tot = sum(sum(sizes[m].values()) for m in s1q.MODULES)

    fig = plt.figure(figsize=(14.2, 8.0), dpi=180)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.4, 0.95], hspace=0.16)
    ax, ax_tbl = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax.set_xlim(-0.015, 1.015)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.23, 0.06), 0.50, 0.86, boxstyle="round,pad=0.012", fc="#fafafa", ec="#555555", lw=1.4, ls="--"))
    ax.text(0.48, 0.968, f"H_CL1_T3 Stage 2A 2x2 Column (N={n_tot:,}, JaxFNE 3153d973, C1: S_SOM +{chosen_dose:g} pA)", ha="center", va="center", fontsize=8.6, fontweight="bold")
    s1q._box(ax, 0.01, 0.30, 0.175, 0.40, f"x: External Inputs\n560 x 4 Hz (ext_comp=0)\nOrthogonal Multisine\n(A_tone=2.5 pA): u_M, u_S\nFactor C (Layer S SOM):\nC0: +0 pA | C1: +{chosen_dose:g} pA", fc="#eef5ff", ec="#1f4e79", fs=7.2)
    s1q._box(ax, 0.27, 0.71, 0.42, 0.17, f"Layer S (depth={depth['S']}, rho={rho['S']}, p_loc={p_local['S']:.4f})\nE(2comp)={sizes['S']['E']:,}, PV={sizes['S']['PV']:,}, SOM={sizes['S']['SOM']:,}  [C1: SOM +{chosen_dose:g} pA]", fc="#eef6ff", ec="#1565c0", fs=7.4, lw=1.5)
    s1q._box(ax, 0.27, 0.41, 0.42, 0.17, f"Layer M (depth={depth['M']}, rho={rho['M']}, p_loc={p_local['M']:.4f})\nE(2comp)={sizes['M']['E']:,}, PV={sizes['M']['PV']:,}, SOM={sizes['M']['SOM']:,}  [FF Source]", fc="#f5f5f5", ec="#555555", fs=7.4)
    s1q._box(ax, 0.27, 0.11, 0.42, 0.17, f"Layer D (depth={depth['D']}, rho={rho['D']}, p_loc={p_local['D']:.4f})\nE(2comp)={sizes['D']['E']:,}, PV={sizes['D']['PV']:,}, SOM={sizes['D']['SOM']:,}", fc="#fdeeee", ec="#c62828", fs=7.4, lw=1.5)
    s1q._box(ax, 0.77, 0.67, 0.215, 0.22, "y1: 2x2 Shielding\nI_log_G_FF & I_DAI_MS\nHolm m=2 (p_holm<=0.05)\n|G_{M->S}| vs |G_{S->M}|", fc="#f1f8e9", ec="#33691e", fs=7.2)
    s1q._box(ax, 0.77, 0.39, 0.215, 0.22, "y2: Dendritic Shunting\nS_E g_SST_dend, Z_sd(w)\nI_syn, -Cov(g, V)\nI_ax_solved", fc="#f1f8e9", ec="#558b2f", fs=7.2)
    s1q._box(ax, 0.77, 0.11, 0.215, 0.22, "y3: Dual-Ref Forward LFP\nref_guide_tube_200um\nunipolar_inf\n(9-ch & 12-ch comp)", fc="#f1f8e9", ec="#689f38", fs=7.2)

    s1q._arrow(ax, 0.185, 0.56, 0.27, 0.79, "(+) ext + u_S + C1", color="#c62828", lx=-0.005, ly=0.04)
    s1q._arrow(ax, 0.185, 0.50, 0.27, 0.50, "(+) ext + u_M", color="#1f4e79", ly=0.03)
    s1q._arrow(ax, 0.185, 0.44, 0.27, 0.20, "(+) ext", color="#1f4e79", lx=-0.005, ly=-0.04)
    ms_e = edges["x_M_S_e_e"] + edges["x_M_S_e_pv"] + edges["x_M_S_e_som"]
    sm_e = edges["x_S_M_e_e"] + edges["x_S_M_e_pv"] + edges["x_S_M_e_som"]
    md_e = edges["x_M_D_e_e"] + edges["x_M_D_e_pv"] + edges["x_M_D_e_som"]
    dm_e = edges["x_D_M_e_e"] + edges["x_D_M_e_pv"] + edges["x_D_M_e_som"]
    s1q._arrow(ax, 0.39, 0.58, 0.39, 0.71, f"FF M->S (+): {ms_e:,}", color="#2e7d32", lx=-0.065)
    s1q._arrow(ax, 0.57, 0.71, 0.57, 0.58, f"FB S->M (+): {sm_e:,}", color="#1565c0", lx=0.065)
    s1q._arrow(ax, 0.39, 0.41, 0.39, 0.28, f"FF M->D (+): {md_e:,}", color="#2e7d32", lx=-0.065)
    s1q._arrow(ax, 0.57, 0.28, 0.57, 0.41, f"FB D->M (+): {dm_e:,}", color="#1565c0", lx=0.065)
    s1q._arrow(ax, 0.69, 0.79, 0.77, 0.78, "r_M, r_S", color="#33691e", ly=0.03)
    s1q._arrow(ax, 0.69, 0.50, 0.77, 0.50, "g_SST, V", color="#558b2f", ly=0.03)
    s1q._arrow(ax, 0.69, 0.20, 0.77, 0.22, "I_syn -> LFP", color="#689f38", ly=0.03)

    ax_tbl.axis("off")
    rows_tbl = [
        ["Cell", "FF Routing (Factor A)", "Layer-S SOM Drive (Factor C)", "Provenance & Role"],
        ["A0_B0_C0", "Dendrite (1)", "+0 pA (baseline)", "Reused sealed Stage 1 (8 paired seeds)"],
        ["A1_B0_C0", "Soma (0)", "+0 pA (baseline)", "Reused sealed Stage 1 (8 paired seeds)"],
        ["A0_B0_C1", "Dendrite (1)", f"+{chosen_dose:g} pA onto S_SOM", "New Stage 2A C1 (dendritic shunting vuln.)"],
        ["A1_B0_C1", "Soma (0)", f"+{chosen_dose:g} pA onto S_SOM", "New Stage 2A C1 (somatic FF shielding test)"],
    ]
    tbl = ax_tbl.table(cellText=rows_tbl, cellLoc="left", loc="center", colWidths=[0.13, 0.20, 0.27, 0.40])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.2)
    tbl.scale(1.0, 1.32)
    for c_idx in range(4):
        tbl[(0, c_idx)].set_facecolor("#e8eef5")
        tbl[(0, c_idx)].set_text_props(weight="bold")
    if cl1f.check_text_overlaps(fig):
        raise RuntimeError("Stage 2A V0 text overlap")
    out_p = VIZ_DIR / "jaxfne_network_hspice.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_p


def _generate_v1_s2a(chosen_dose: float) -> Path:
    panels = [
        ("A0_B0_C0", s1q.OUT_SMOKE, s1q.run_tag("A0_B0_C0", 1, 1.0), "A0_C0 (FF->dend, +0 pA)"),
        ("A1_B0_C0", s1q.OUT_SMOKE, s1q.run_tag("A1_B0_C0", 1, 1.0), "A1_C0 (FF->soma, +0 pA)"),
        ("A0_B0_C1", OUT_CALIB, run_tag_c1("A0_B0_C1", 1, 1.0, chosen_dose), f"A0_C1 (FF->dend, +{chosen_dose:g} pA)"),
        ("A1_B0_C1", OUT_CALIB, run_tag_c1("A1_B0_C1", 1, 1.0, chosen_dose), f"A1_C1 (FF->soma, +{chosen_dose:g} pA)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 6.8), gridspec_kw={"height_ratios": [2.6, 1.1]}, sharex="col", constrained_layout=True)
    for col, (_, ddir, tag, title) in enumerate(panels):
        rec = json.loads((ddir / f"{tag}.json").read_text(encoding="utf-8"))
        with np.load(ddir / f"{tag}.npz") as z:
            arr = {k: z[k] for k in z.files}
        t2r._draw_raster(axes[0, col], rec, arr, 0.0, 1000.0)
        axes[0, col].set_title(title, fontsize=8.4, fontweight="bold")
        t_ms = np.arange(arr["v_s_mean_mV"].shape[0]) * float(rec["dt_ms"])
        axes[1, col].plot(t_ms, arr["v_s_mean_mV"][:, 0], lw=0.85, color="#1565c0", label="S_E V_s")
        axes[1, col].plot(t_ms, arr["v_d_mean_mV"][:, 0], lw=0.85, color="#d81b60", alpha=0.85, label="S_E V_d")
        axes[1, col].axhline(s1q.V_REF_MV, color="#444444", ls="--", lw=0.7)
        axes[1, col].set_ylim(-77.0, -50.0)
        axes[1, col].set_yticks([-75, -70, -65, -60, -55, -50])
        axes[1, col].set_xticks([200, 400, 600, 800, 1000])
        axes[1, col].set_xlabel("Time (ms)", fontsize=8.0)
        axes[1, col].grid(alpha=0.25)
    axes[1, 0].set_ylabel("S_E Mean V (mV)", fontsize=8.0)
    for p in s1q.POPS:
        axes[0, 0].scatter([], [], marker="|", color=s1q.TYPE_COLOR[p], label=p)
    axes[0, 0].legend(fontsize=7.2, frameon=True, loc="upper right")
    axes[1, 0].legend(fontsize=7.0, frameon=True, loc="lower right")
    fig.suptitle(f"H_CL1_T3 Stage 2A V1 Initial 1000 ms Rasters & S_E Voltages (seed 1, C1=+{chosen_dose:g} pA)", fontsize=10.0, fontweight="bold")
    ov = cl1f.check_text_overlaps(fig)
    if ov:
        raise RuntimeError(f"Stage 2A V1 text overlap: {ov}")
    out_p = VIZ_DIR / "raster_initial_1000ms.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def run_calibrate() -> dict:
    """Run bounded 1.0 s C1 dose calibration (30, 60, 90 pA), choose dose, build V0/V1."""
    base = {"A0_B0_C0": _baseline_smoke_metrics("A0_B0_C0"), "A1_B0_C0": _baseline_smoke_metrics("A1_B0_C0")}
    doses = [300.0, 500.0, 700.0]
    jobs = [(arm, 1, 1.0, d) for d in doses for arm in ("A0_B0_C1", "A1_B0_C1")]
    calib_res: dict[float, dict[str, dict]] = {d: {} for d in doses}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_launch_c1_subprocess, a, s, dur, d, OUT_CALIB): (a, d) for a, s, dur, d in jobs}
        for fut in as_completed(futs):
            a, d = futs[fut]
            try:
                calib_res[d][a] = fut.result()
            except Exception as exc:
                calib_res[d][a] = {"error": str(exc)}

    def _eval_dose(d: float) -> tuple[bool, dict]:
        r0, r1 = calib_res[d].get("A0_B0_C1", {}), calib_res[d].get("A1_B0_C1", {})
        if "error" in r0 or "error" in r1:
            return False, {"A0_B0_C1": r0, "A1_B0_C1": r1, "admissible": False}
        b0, b1 = base["A0_B0_C0"], base["A1_B0_C0"]
        som_inc_0 = (r0["s_som_hz"] - b0["S_SOM_hz"]) / b0["S_SOM_hz"]
        som_inc_1 = (r1["s_som_hz"] - b1["S_SOM_hz"]) / b1["S_SOM_hz"]
        g_inc_0 = (r0["s_e_g_sst_dend_nS"] - b0["S_E_g_sst_dend_nS"]) / b0["S_E_g_sst_dend_nS"]
        g_inc_1 = (r1["s_e_g_sst_dend_nS"] - b1["S_E_g_sst_dend_nS"]) / b1["S_E_g_sst_dend_nS"]
        g_abs_0 = r0["s_e_g_sst_dend_nS"] - b0["S_E_g_sst_dend_nS"]
        g_abs_1 = r1["s_e_g_sst_dend_nS"] - b1["S_E_g_sst_dend_nS"]
        adm = bool(
            r0["rates_e_hz"]["S"] >= 0.25 and r1["rates_e_hz"]["S"] >= 0.25
            and som_inc_0 > 0.0 and som_inc_1 > 0.0
            and g_abs_0 >= 4.0 and g_abs_1 >= 4.0
        )
        return adm, {
            "admissible": adm,
            "A0_B0_C1": {**r0, "som_rel_inc": som_inc_0, "g_sst_rel_inc": g_inc_0, "g_sst_abs_inc_nS": g_abs_0},
            "A1_B0_C1": {**r1, "som_rel_inc": som_inc_1, "g_sst_rel_inc": g_inc_1, "g_sst_abs_inc_nS": g_abs_1},
        }

    evals = {str(int(d)): _eval_dose(d)[1] for d in doses}
    admissible_doses = [d for d in doses if evals[str(int(d))]["admissible"]]
    if not admissible_doses:
        raise RuntimeError(f"No dose in {doses} was admissible: {json.dumps(evals, indent=1)}")

    chosen_dose = max(admissible_doses)
    v0_p = _generate_v0_s2a(chosen_dose)
    v1_p = _generate_v1_s2a(chosen_dose)
    gates = {
        "chosen_dose_admissible": True,
        "v0_v1_exist": bool(v0_p.is_file() and v1_p.is_file()),
        "all_ok": bool(v0_p.is_file() and v1_p.is_file()),
    }
    doc = {
        "schema": "jomission.cl1_t3_stage2a_qual.v1",
        "status": "PRE_EXECUTION_SEAL_CANDIDATE",
        "som_adaptation_rationale": "ADEX_CELL_TYPE_DEFAULTS['SOM'] has b_pA=80 pA, tauw_ms=500 ms -> 40 pA/Hz steady-state adaptation slope; 30-90 pA shifted S_SOM < 10%, so 300/500/700 pA was tested.",
        "baseline_c0_1s_seed1": base,
        "dose_calibration": evals,
        "chosen_i_som_s_pA": chosen_dose,
        "visualization": {
            "V0": str(v0_p.relative_to(ROOT)),
            "V1": str(v1_p.relative_to(ROOT)),
        },
        "gates": gates,
    }
    QUAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    QUAL_OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps({"written": str(QUAL_OUT), "chosen_i_som_s_pA": chosen_dose, "gates": gates}, indent=1), flush=True)
    return doc


def run_wave(workers: int = 4, i_som_s_pA: float | None = None) -> list[dict]:
    if i_som_s_pA is None:
        i_som_s_pA = float(json.loads(QUAL_OUT.read_text(encoding="utf-8"))["chosen_i_som_s_pA"])
    OUT_PROD.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, seed, T_PROD_S, i_som_s_pA) for seed in SEEDS for arm in ("A0_B0_C1", "A1_B0_C1")]
    w = min(max(1, int(workers)), 4, len(jobs))
    results = []
    with ThreadPoolExecutor(max_workers=w) as ex:
        futs = {ex.submit(_launch_c1_subprocess, a, s, d, dose, OUT_PROD): (a, s) for a, s, d, dose in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            print(json.dumps(res), flush=True)
            results.append(res)
    return results


def _analyze_c1_prod(arm: str, seed: int, kernels_9: dict, kernels_12: dict, expected_dose: float) -> dict:
    tag = run_tag_c1(arm, seed, T_PROD_S)
    rec = json.loads((OUT_PROD / f"{tag}.json").read_text(encoding="utf-8"))
    if abs(float(rec["i_som_s_pA"]) - expected_dose) > 1e-9 or abs(float(rec["T_s"]) - T_PROD_S) > 1e-9:
        raise RuntimeError(f"{tag}: dose or T_s mismatch")
    _validate_c1_artifacts(tag, OUT_PROD, arm, seed, T_PROD_S)
    with np.load(OUT_PROD / f"{tag}.npz") as z:
        counts, keys = z["counts"], [str(k) for k in z["block_keys"]]
        vs, vd, g_m, gv_m, i_syn = z["v_s_mean_mV"], z["v_d_mean_mV"], z["g_mean_nS"], z["gv_mean"], z["i_syn_sum_pA"]
        iax_raw, iax_act, iax_sol = z["i_ax_raw_sum_pA"], z["i_ax_active_sum_pA"], z["i_ax_solved_sum_pA"]
        u_m, u_s = z["u_m_pA"], z["u_s_pA"]

    i0 = int(round(DISCARD_S * 1000.0 / s1q.DT_MS))
    n_post_1ms = (counts.shape[0] - i0) // 10
    dur_s = n_post_1ms * 1e-3
    counts_1ms = counts[i0:].reshape(n_post_1ms, 10, len(keys)).sum(axis=1)
    rates_1ms = {f"{m}_{p}": counts_1ms[:, keys.index(f"{m}_{p}")].astype(np.float64) / (float(rec["sizes"][m][p]) * 1e-3) for m in s1q.MODULES for p in s1q.POPS}
    rates_mean_hz = {f"{m}_{p}": float(counts_1ms[:, keys.index(f"{m}_{p}")].sum() / (float(rec["sizes"][m][p]) * dur_s)) for m in s1q.MODULES for p in s1q.POPS}

    u_m_1ms = u_m[i0:].reshape(n_post_1ms, 10).mean(axis=1).astype(np.float64)
    u_s_1ms = u_s[i0:].reshape(n_post_1ms, 10).mean(axis=1).astype(np.float64)
    transfer = s1q.estimate_directional_transfer(rates_1ms["M_E"], rates_1ms["S_E"], u_m_1ms, u_s_1ms)

    rev_6 = [float(x) for x in rec["g_reversal_mV"]] * 2
    ch_names = ("AMPA_soma", "GABA_PV_soma", "GABA_SST_soma", "AMPA_dend", "GABA_PV_dend", "GABA_SST_dend")
    comp_flag = (0, 0, 0, 1, 1, 1)
    max_cov_err = 0.0
    cov_s = {}
    g_s_tot = 5.0
    g_d_tot = 5.0
    for ci, cname in enumerate(ch_names):
        g_ts = g_m[i0:, 0, ci].astype(np.float64)
        gv_ts = gv_m[i0:, 0, ci].astype(np.float64)
        i_ts = i_syn[i0:, 0, ci].astype(np.float64)
        v_ts = vd[i0:, 0].astype(np.float64) if comp_flag[ci] == 1 else vs[i0:, 0].astype(np.float64)
        gb, vb = float(np.mean(g_ts)), float(np.mean(v_ts))
        if comp_flag[ci] == 1:
            g_d_tot += gb
        else:
            g_s_tot += gb
        cov_gv = float(np.mean(gv_ts)) - gb * vb
        i_cell = float(np.mean(i_ts)) / float(rec["sizes"]["S"]["E"])
        err = abs(i_cell - (gb * (rev_6[ci] - vb) - cov_gv)) / max(abs(i_cell), 1.0)
        max_cov_err = max(max_cov_err, err)
        cov_s[cname] = {"g_mean_nS": gb, "i_syn_per_cell_pA": i_cell, "cov_contrib_pA": -cov_gv}

    z_sd_s = t2r.compute_passive_zsd_band(g_s_tot, g_d_tot)
    i_9 = np.zeros((counts.shape[0], 9), dtype=np.float64)
    i_12 = np.zeros((counts.shape[0], 12), dtype=np.float64)
    for mi in range(3):
        i_9[:, 3 * mi + 0] = i_syn[:, mi, 0] + i_syn[:, mi, 3]
        i_9[:, 3 * mi + 1] = i_syn[:, mi, 1] + i_syn[:, mi, 4]
        i_9[:, 3 * mi + 2] = i_syn[:, mi, 2] + i_syn[:, mi, 5]
        i_12[:, 4 * mi + 0] = i_syn[:, mi, 0]
        i_12[:, 4 * mi + 1] = i_syn[:, mi, 3]
        i_12[:, 4 * mi + 2] = i_syn[:, mi, 1] + i_syn[:, mi, 4]
        i_12[:, 4 * mi + 3] = i_syn[:, mi, 2] + i_syn[:, mi, 5]

    max_decomp_err = 0.0
    # Reuse s1r 9-ch and 12-ch scoring
    def _score_both():
        nonlocal max_decomp_err
        out_both = {}
        for lbl, arr, kmap in (("9ch", i_9, kernels_9), ("12ch", i_12, kernels_12)):
            i_1ms = s1r.rws.bin_1ms_post_discard(arr, s1q.DT_MS, DISCARD_S)
            _, f_r = s1r.rws.dpss_rfft(i_1ms)
            f_s = f_r[:, :, 1:151, :]
            s_real = np.einsum("wkfi,wkfj->wfij", f_s, f_s.conj()) / float(f_s.shape[1])
            res_r = {}
            if lbl == "9ch":
                for rn in cl1.CL1_FIXED_REFERENCES:
                    sc_f = n0r.score_forward_power(s_real, kmap[rn])
                    max_decomp_err = max(max_decomp_err, float(sc_f["decomp_rel_err"]))
                    res_r[rn] = {k: sc_f[k] for k in ("r_ab", "r_gm")}
            else:
                s_mean = s_real.mean(axis=0)
                b_ab = (s1q.FREQS >= 10.0) & (s1q.FREQS <= 30.0)
                b_gm = (s1q.FREQS >= 50.0) & (s1q.FREQS <= 150.0)
                tgt_ab, tgt_gm = n0r.sc.PROTO[:, b_ab].mean(axis=1), n0r.sc.PROTO[:, b_gm].mean(axis=1)
                for rn in cl1.CL1_FIXED_REFERENCES:
                    kr = kmap[rn]
                    p_full = np.einsum("cfi,wfij,cfj->wcf", kr, s_real, kr.conj()).real.mean(axis=0)
                    r_full = p_full / np.maximum(p_full.max(axis=0, keepdims=True), 1e-30)
                    res_r[rn] = {"r_ab": float(n0r.sim.pearson(r_full[:, b_ab].mean(axis=1), tgt_ab)), "r_gm": float(n0r.sim.pearson(r_full[:, b_gm].mean(axis=1), tgt_gm))}
            out_both[lbl] = res_r
        return out_both

    lfps = _score_both()
    return {
        "arm": arm, "seed": seed, "rates_hz": rates_mean_hz,
        "v_s_mean_mV": {m: float(np.mean(vs[i0:, mi])) for mi, m in enumerate(s1q.MODULES)},
        "v_d_mean_mV": {m: float(np.mean(vd[i0:, mi])) for mi, m in enumerate(s1q.MODULES)},
        "iax_solved_rms_pA": {m: float(np.sqrt(np.mean(iax_sol[i0:, mi] ** 2))) for mi, m in enumerate(s1q.MODULES)},
        "cov_identity_max_rel_err": max_cov_err, "max_decomp_rel_err": max_decomp_err,
        "cov_S": cov_s, "z_sd_S": z_sd_s, "transfer": transfer,
        "lfp_9ch_tier2": lfps["9ch"], "lfp_12ch_comp": lfps["12ch"],
        "mem": rec["mem"], "wall_s": rec["wall_s"], "u_m_pA": u_m, "u_s_pA": u_s,
    }


def classify_stage2a_outcome(
    a0c0_g: np.ndarray, a1c0_g: np.ndarray, a0c1_g: np.ndarray, a1c1_g: np.ndarray,
    a0c0_d: np.ndarray, a1c0_d: np.ndarray, a0c1_d: np.ndarray, a1c1_d: np.ndarray,
    gsst_a0_diff: np.ndarray, gsst_a1_diff: np.ndarray,
    *, stop_triggered: bool = False, alpha: float = 0.05,
) -> dict:
    """Deterministic 2x2 Stage 2A outcome classifier."""
    i_log_g = np.log(a1c1_g / a1c0_g) - np.log(a0c1_g / a0c0_g)
    i_dai = (a1c1_d - a1c0_d) - (a0c1_d - a0c0_d)
    st_log = cl1._paired_contrast_stats(i_log_g)
    st_dai = cl1._paired_contrast_stats(i_dai)
    holm_p = n0r.holm_bonferroni([st_log["p_perm_exact"], st_dai["p_perm_exact"]])

    st_g0 = cl1._paired_contrast_stats(gsst_a0_diff)
    st_g1 = cl1._paired_contrast_stats(gsst_a1_diff)
    sst_ok = bool(st_g0["mean"] > 0.0 and st_g0["p_perm_exact"] <= alpha and st_g1["mean"] > 0.0 and st_g1["p_perm_exact"] <= alpha)
    if stop_triggered or (not sst_ok):
        label = "STAGE2A_STOP_STATE_TRIGGERED"
    else:
        log_sig = st_log["mean"] > 0.0 and holm_p[0] <= alpha
        dai_sig = st_dai["mean"] > 0.0 and holm_p[1] <= alpha
        if log_sig and dai_sig:
            label = "STAGE2A_SHUNTING_SHIELDING_SUPPORTED"
        elif log_sig or dai_sig:
            label = "STAGE2A_PARTIAL_INTERACTION"
        else:
            label = "STAGE2A_NO_SHIELDING_INTERACTION_NULL"
    return {
        "classification": label,
        "sst_manipulation_ok": sst_ok,
        "primary_holm": {
            "I_log_G_FF": {**st_log, "p_holm": holm_p[0]},
            "I_DAI_MS": {**st_dai, "p_holm": holm_p[1]},
        },
        "sst_dend_check": {"A0_C1_minus_C0": st_g0, "A1_C1_minus_C0": st_g1},
    }


def analyze_stage2a() -> dict:
    qual = json.loads(QUAL_OUT.read_text(encoding="utf-8"))
    dose = float(qual["chosen_i_som_s_pA"])
    s1_sum = json.loads(s1r.SUMMARY_OUT.read_text(encoding="utf-8"))
    kernels_9, kirch9, kernels_12, kirch12 = s1q._load_or_build_kernels(s1q.OUT_SMOKE)
    k9_d = {"unipolar_inf": kernels_9["distal_apical"]["unipolar_inf"], "ref_guide_tube_200um": kernels_9["distal_apical"]["ref_guide_tube_200um"]}

    c0_runs = {"A0_B0_C0": s1_sum["per_arm_runs"]["A0_B0_C0"], "A1_B0_C0": s1_sum["per_arm_runs"]["A1_B0_C0"]}
    c1_runs = {"A0_B0_C1": [], "A1_B0_C1": []}
    max_probe_diff = 0.0
    for idx, s in enumerate(SEEDS):
        r_a0c1 = _analyze_c1_prod("A0_B0_C1", s, k9_d, kernels_12, dose)
        r_a1c1 = _analyze_c1_prod("A1_B0_C1", s, k9_d, kernels_12, dose)
        with np.load(s1r.OUT_PROD / f"{s1q.run_tag('A0_B0_C0', s, T_PROD_S)}.npz") as z0:
            um0, us0 = z0["u_m_pA"], z0["u_s_pA"]
        max_probe_diff = max(
            max_probe_diff,
            float(np.max(np.abs(um0 - r_a0c1.pop("u_m_pA")))),
            float(np.max(np.abs(us0 - r_a0c1.pop("u_s_pA")))),
            float(np.max(np.abs(um0 - r_a1c1.pop("u_m_pA")))),
            float(np.max(np.abs(us0 - r_a1c1.pop("u_s_pA")))),
        )
        c1_runs["A0_B0_C1"].append(r_a0c1)
        c1_runs["A1_B0_C1"].append(r_a1c1)

    # Extract g_SST_dend for C0 from Stage 1 npz (channel 5)
    c0_gsst = {"A0_B0_C0": [], "A1_B0_C0": []}
    c0_zsd = {"A0_B0_C0": [], "A1_B0_C0": []}
    i0 = int(round(DISCARD_S * 1000.0 / s1q.DT_MS))
    for arm in ("A0_B0_C0", "A1_B0_C0"):
        for s in SEEDS:
            with np.load(s1r.OUT_PROD / f"{s1q.run_tag(arm, s, T_PROD_S)}.npz") as z:
                gm = z["g_mean_nS"][i0:, 0, :]
                gs_tot = 5.0 + float(np.mean(gm[:, 0] + gm[:, 1] + gm[:, 2]))
                gd_tot = 5.0 + float(np.mean(gm[:, 3] + gm[:, 4] + gm[:, 5]))
                c0_gsst[arm].append(float(np.mean(gm[:, 5])))
                c0_zsd[arm].append(t2r.compute_passive_zsd_band(gs_tot, gd_tot))

    def _arr(arm: str, fn) -> np.ndarray:
        src = c0_runs[arm] if arm in c0_runs else c1_runs[arm]
        return np.array([fn(x) for x in src], dtype=np.float64)

    a0c0_g = _arr("A0_B0_C0", lambda x: x["transfer"]["gamma_50_100"]["abs_G_MS"])
    a1c0_g = _arr("A1_B0_C0", lambda x: x["transfer"]["gamma_50_100"]["abs_G_MS"])
    a0c1_g = _arr("A0_B0_C1", lambda x: x["transfer"]["gamma_50_100"]["abs_G_MS"])
    a1c1_g = _arr("A1_B0_C1", lambda x: x["transfer"]["gamma_50_100"]["abs_G_MS"])
    a0c0_d = _arr("A0_B0_C0", lambda x: x["transfer"]["gamma_50_100"]["DAI_G"])
    a1c0_d = _arr("A1_B0_C0", lambda x: x["transfer"]["gamma_50_100"]["DAI_G"])
    a0c1_d = _arr("A0_B0_C1", lambda x: x["transfer"]["gamma_50_100"]["DAI_G"])
    a1c1_d = _arr("A1_B0_C1", lambda x: x["transfer"]["gamma_50_100"]["DAI_G"])

    gsst_a0_c0 = np.array(c0_gsst["A0_B0_C0"], dtype=np.float64)
    gsst_a1_c0 = np.array(c0_gsst["A1_B0_C0"], dtype=np.float64)
    gsst_a0_c1 = _arr("A0_B0_C1", lambda x: x["cov_S"]["GABA_SST_dend"]["g_mean_nS"])
    gsst_a1_c1 = _arr("A1_B0_C1", lambda x: x["cov_S"]["GABA_SST_dend"]["g_mean_nS"])

    outcome = classify_stage2a_outcome(
        a0c0_g, a1c0_g, a0c1_g, a1c1_g, a0c0_d, a1c0_d, a0c1_d, a1c1_d,
        gsst_a0_c1 - gsst_a0_c0, gsst_a1_c1 - gsst_a1_c0,
    )

    def _cell_and_simple(fn_c0, fn_c1) -> dict:
        v00, v10, v01, v11 = _arr("A0_B0_C0", fn_c0), _arr("A1_B0_C0", fn_c0), _arr("A0_B0_C1", fn_c1), _arr("A1_B0_C1", fn_c1)
        return {
            "A0_B0_C0": n0r.summarize_series(v00.tolist()), "A1_B0_C0": n0r.summarize_series(v10.tolist()),
            "A0_B0_C1": n0r.summarize_series(v01.tolist()), "A1_B0_C1": n0r.summarize_series(v11.tolist()),
            "C1_minus_C0_in_A0": cl1._paired_contrast_stats(v01 - v00),
            "C1_minus_C0_in_A1": cl1._paired_contrast_stats(v11 - v10),
            "interaction_2x2": cl1.compute_interaction_contrast(v00, v10, v01, v11)["interaction_I"],
        }

    co_reported = {
        "abs_G_MS_gm": _cell_and_simple(lambda x: x["transfer"]["gamma_50_100"]["abs_G_MS"], lambda x: x["transfer"]["gamma_50_100"]["abs_G_MS"]),
        "abs_G_SM_gm": _cell_and_simple(lambda x: x["transfer"]["gamma_50_100"]["abs_G_SM"], lambda x: x["transfer"]["gamma_50_100"]["abs_G_SM"]),
        "DAI_G_gm": _cell_and_simple(lambda x: x["transfer"]["gamma_50_100"]["DAI_G"], lambda x: x["transfer"]["gamma_50_100"]["DAI_G"]),
        "abs_T_MS_gm": _cell_and_simple(lambda x: x["transfer"]["gamma_50_100"]["abs_T_MS"], lambda x: x["transfer"]["gamma_50_100"]["abs_T_MS"]),
        "abs_T_SM_gm": _cell_and_simple(lambda x: x["transfer"]["gamma_50_100"]["abs_T_SM"], lambda x: x["transfer"]["gamma_50_100"]["abs_T_SM"]),
        "DAI_T_gm": _cell_and_simple(lambda x: x["transfer"]["gamma_50_100"]["DAI_T"], lambda x: x["transfer"]["gamma_50_100"]["DAI_T"]),
        "S_SOM_hz": _cell_and_simple(lambda x: x["rates_hz"]["S_SOM"], lambda x: x["rates_hz"]["S_SOM"]),
        "S_E_hz": _cell_and_simple(lambda x: x["rates_hz"]["S_E"], lambda x: x["rates_hz"]["S_E"]),
        "S_E_g_SST_dend_nS": {
            "A0_B0_C0": n0r.summarize_series(gsst_a0_c0.tolist()), "A1_B0_C0": n0r.summarize_series(gsst_a1_c0.tolist()),
            "A0_B0_C1": n0r.summarize_series(gsst_a0_c1.tolist()), "A1_B0_C1": n0r.summarize_series(gsst_a1_c1.tolist()),
            "C1_minus_C0_in_A0": cl1._paired_contrast_stats(gsst_a0_c1 - gsst_a0_c0),
            "C1_minus_C0_in_A1": cl1._paired_contrast_stats(gsst_a1_c1 - gsst_a1_c0),
        },
        "z_sd_S_80hz_MOhm": {
            "A0_B0_C0": float(np.mean([x["zsd_80hz_MOhm"] for x in c0_zsd["A0_B0_C0"]])),
            "A1_B0_C0": float(np.mean([x["zsd_80hz_MOhm"] for x in c0_zsd["A1_B0_C0"]])),
            "A0_B0_C1": float(np.mean([x["z_sd_S"]["zsd_80hz_MOhm"] for x in c1_runs["A0_B0_C1"]])),
            "A1_B0_C1": float(np.mean([x["z_sd_S"]["zsd_80hz_MOhm"] for x in c1_runs["A1_B0_C1"]])),
        },
        "lfp_12ch_comp": {
            rn: {obs: _cell_and_simple(lambda x, rn=rn, obs=obs: x["lfp_12ch_comp"][rn][obs], lambda x, rn=rn, obs=obs: x["lfp_12ch_comp"][rn][obs]) for obs in ("r_ab", "r_gm")}
            for rn in cl1.CL1_FIXED_REFERENCES
        },
    }

    c1_all = c1_runs["A0_B0_C1"] + c1_runs["A1_B0_C1"]
    max_cov_err = max(x["cov_identity_max_rel_err"] for x in c1_all)
    max_decomp_err = max(x["max_decomp_rel_err"] for x in c1_all)
    gates = {
        "n_new_c1_runs_16": len(c1_all) == 16,
        "probe_matched_across_all_4_arms": bool(max_probe_diff == 0.0),
        "sst_manipulation_ok": bool(outcome["sst_manipulation_ok"]),
        "cov_identity_ok": bool(max_cov_err < 1e-4),
        "decomp_rel_err_ok": bool(max_decomp_err < 1e-12),
        "kirchhoff_ok": bool(kirch9 < 1e-12 and kirch12 < 1e-12),
        "no_stop_state": bool(outcome["classification"] != "STAGE2A_STOP_STATE_TRIGGERED"),
    }
    gates["all_ok"] = bool(all(gates.values()))

    sens_a0 = np.log(a0c1_g / a0c0_g) / (gsst_a0_c1 - gsst_a0_c0)
    sens_a1 = np.log(a1c1_g / a1c0_g) / (gsst_a1_c1 - gsst_a1_c0)

    doc = {
        "schema": "jomission.cl1_t3_stage2a.v1",
        "seal_doc": "docs/laminar_motif/SEAL_CL1_T3_STAGE2A_2026-12-07.md",
        "chosen_i_som_s_pA": dose,
        "canonical_jaxfne_code_sha": s1q.PHASE_B_CODE_SHA,
        "scope": {"n_new_c1_runs": 16, "n_reused_c0_runs": 16, "total_2x2_runs": 32, "seeds": list(SEEDS), "factor_b_tested": False},
        "outcome": outcome,
        "retention_ratios": {
            "A0_C1_over_C0_G_MS": float(np.mean(a0c1_g) / np.mean(a0c0_g)),
            "A1_C1_over_C0_G_MS": float(np.mean(a1c1_g) / np.mean(a1c0_g)),
            "log_ratio_A0": cl1._paired_contrast_stats(np.log(a0c1_g / a0c0_g)),
            "log_ratio_A1": cl1._paired_contrast_stats(np.log(a1c1_g / a1c0_g)),
        },
        "shunting_sensitivity_per_nS": {
            "A0_dlogG_per_dgSST": cl1._paired_contrast_stats(sens_a0),
            "A1_dlogG_per_dgSST": cl1._paired_contrast_stats(sens_a1),
            "A1_minus_A0_sensitivity": cl1._paired_contrast_stats(sens_a1 - sens_a0),
        },
        "per_seed_2x2_arrays": {
            "seeds": list(SEEDS),
            "A0_B0_C0_G_MS": a0c0_g.tolist(), "A1_B0_C0_G_MS": a1c0_g.tolist(),
            "A0_B0_C1_G_MS": a0c1_g.tolist(), "A1_B0_C1_G_MS": a1c1_g.tolist(),
            "A0_B0_C0_DAI": a0c0_d.tolist(), "A1_B0_C0_DAI": a1c0_d.tolist(),
            "A0_B0_C1_DAI": a0c1_d.tolist(), "A1_B0_C1_DAI": a1c1_d.tolist(),
            "gsst_A0_C0": gsst_a0_c0.tolist(), "gsst_A1_C0": gsst_a1_c0.tolist(),
            "gsst_A0_C1": gsst_a0_c1.tolist(), "gsst_A1_C1": gsst_a1_c1.tolist(),
        },
        "co_reported": co_reported,
        "resource_cost_c1_observed": {
            "wall_total_s": n0r.summarize_series([x["wall_s"]["total"] for x in c1_all]),
            "vmhwm_mb": n0r.summarize_series([x["mem"]["vmhwm_mb"] for x in c1_all]),
        },
        "visualization": {
            "V0": "results/viz/lansa_cl1_tier3_stage2a/jaxfne_network_hspice.png",
            "V1": "results/viz/lansa_cl1_tier3_stage2a/raster_initial_1000ms.png",
            "V2": "results/viz/lansa_cl1_tier3_stage2a/raster_final.png",
            "V3": "results/viz/lansa_cl1_tier3_stage2a/atlas/index.html",
            "fig1": "results/viz/lansa_cl1_tier3_stage2a/fig1_stage2a_shunting_interaction.png",
            "fig2": "results/viz/lansa_cl1_tier3_stage2a/fig2_stage2a_sst_conductance_and_lfp.png",
        },
        "gates": {**gates, "max_probe_diff_pA": max_probe_diff, "max_cov_identity_rel_err": max_cov_err, "max_decomp_rel_err": max_decomp_err, "max_kirchhoff_err": float(max(kirch9, kirch12))},
    }
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps({"written": str(SUMMARY_OUT), "outcome": outcome["classification"], "gates": doc["gates"]}, indent=1), flush=True)
    return doc


def generate_viz(summary: dict | None = None) -> dict:
    if summary is None:
        summary = json.loads(SUMMARY_OUT.read_text(encoding="utf-8"))
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    # V2: 2000-3000 ms across 4 cells at seed 1
    panels = [
        ("A0_B0_C0", s1r.OUT_PROD, s1q.run_tag("A0_B0_C0", 1, T_PROD_S), "A0_C0 (s1)"),
        ("A1_B0_C0", s1r.OUT_PROD, s1q.run_tag("A1_B0_C0", 1, T_PROD_S), "A1_C0 (s1)"),
        ("A0_B0_C1", OUT_PROD, run_tag_c1("A0_B0_C1", 1, T_PROD_S), "A0_C1 (s1)"),
        ("A1_B0_C1", OUT_PROD, run_tag_c1("A1_B0_C1", 1, T_PROD_S), "A1_C1 (s1)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 6.8), gridspec_kw={"height_ratios": [2.6, 1.1]}, sharex="col", constrained_layout=True)
    for col, (_, ddir, tag, title) in enumerate(panels):
        rec = json.loads((ddir / f"{tag}.json").read_text(encoding="utf-8"))
        with np.load(ddir / f"{tag}.npz") as z:
            arr = {k: z[k] for k in z.files}
        t2r._draw_raster(axes[0, col], rec, arr, 2000.0, 3000.0)
        axes[0, col].set_title(title, fontsize=8.8, fontweight="bold")
        t_ms = np.arange(arr["v_s_mean_mV"].shape[0]) * float(rec["dt_ms"])
        sel = (t_ms >= 2000.0) & (t_ms < 3000.0)
        axes[1, col].plot(t_ms[sel], arr["v_s_mean_mV"][sel, 0], lw=0.85, color="#1565c0", label="S_E V_s")
        axes[1, col].plot(t_ms[sel], arr["v_d_mean_mV"][sel, 0], lw=0.85, color="#d81b60", alpha=0.85, label="S_E V_d")
        axes[1, col].axhline(s1q.V_REF_MV, color="#444444", ls="--", lw=0.7)
        axes[1, col].set_ylim(-77.0, -50.0)
        axes[1, col].set_yticks([-75, -70, -65, -60, -55, -50])
        axes[1, col].set_xticks([2200, 2400, 2600, 2800, 3000])
        axes[1, col].set_xlabel("Time (ms)", fontsize=8.0)
        axes[1, col].grid(alpha=0.25)
    axes[1, 0].set_ylabel("S_E Mean V (mV)", fontsize=8.0)
    for p in s1q.POPS:
        axes[0, 0].scatter([], [], marker="|", color=s1q.TYPE_COLOR[p], label=p)
    axes[0, 0].legend(fontsize=7.2, frameon=True, loc="upper right")
    axes[1, 0].legend(fontsize=7.0, frameon=True, loc="lower right")
    fig.suptitle("H_CL1_T3 Stage 2A V2 Steady-State Rasters & S_E Voltages (2000-3000 ms, seed 1)", fontsize=10.2, fontweight="bold")
    if cl1f.check_text_overlaps(fig):
        raise RuntimeError("Stage 2A V2 text overlap")
    v2_path = VIZ_DIR / "raster_final.png"
    fig.savefig(v2_path, dpi=200)
    plt.close(fig)

    # fig1: 2x2 shunting interaction
    fig1, ax1 = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    co = summary["co_reported"]
    ph = summary["outcome"]["primary_holm"]
    g_a0 = [co["abs_G_MS_gm"]["A0_B0_C0"]["mean"], co["abs_G_MS_gm"]["A0_B0_C1"]["mean"]]
    g_a1 = [co["abs_G_MS_gm"]["A1_B0_C0"]["mean"], co["abs_G_MS_gm"]["A1_B0_C1"]["mean"]]
    ax1[0].plot([0, 1], g_a0, "o--", color="#777777", label="A0 (FF->dend)")
    ax1[0].plot([0, 1], g_a1, "o-", color="#2e7d32", label="A1 (FF->soma)")
    ax1[0].set_xticks([0, 1], ["C0 (+0 pA)", f"C1 (+{summary['chosen_i_som_s_pA']:g} pA)"])
    ax1[0].set_xlim(-0.3, 1.3)
    ax1[0].set_ylabel("|G_{M->S}| (Hz/pA)")
    ax1[0].set_title(f"A: FF Gain Under SST\np_holm(I_log)={ph['I_log_G_FF']['p_holm']:.4f}", fontsize=8.5, fontweight="bold")
    ax1[0].legend(fontsize=7.4, frameon=True)
    ax1[0].grid(alpha=0.25)

    d_a0 = [co["DAI_G_gm"]["A0_B0_C0"]["mean"], co["DAI_G_gm"]["A0_B0_C1"]["mean"]]
    d_a1 = [co["DAI_G_gm"]["A1_B0_C0"]["mean"], co["DAI_G_gm"]["A1_B0_C1"]["mean"]]
    ax1[1].plot([0, 1], d_a0, "s--", color="#777777", label="A0 (FF->dend)")
    ax1[1].plot([0, 1], d_a1, "s-", color="#6a1b9a", label="A1 (FF->soma)")
    ax1[1].axhline(0.0, color="#444444", ls=":", lw=0.8)
    ax1[1].set_xticks([0, 1], ["C0 (+0 pA)", f"C1 (+{summary['chosen_i_som_s_pA']:g} pA)"])
    ax1[1].set_xlim(-0.3, 1.3)
    ax1[1].set_ylabel("DAI_{M->S} (50-100 Hz)")
    ax1[1].set_title(f"B: Directional Asymmetry\np_holm(I_DAI)={ph['I_DAI_MS']['p_holm']:.4f}", fontsize=8.5, fontweight="bold")
    ax1[1].legend(fontsize=7.4, frameon=True)
    ax1[1].grid(alpha=0.25)

    r_a0 = [co["abs_G_SM_gm"]["A0_B0_C0"]["mean"], co["abs_G_SM_gm"]["A0_B0_C1"]["mean"]]
    r_a1 = [co["abs_G_SM_gm"]["A1_B0_C0"]["mean"], co["abs_G_SM_gm"]["A1_B0_C1"]["mean"]]
    ax1[2].plot([0, 1], r_a0, "^--", color="#777777", label="A0 REV |G_{S->M}|")
    ax1[2].plot([0, 1], r_a1, "^-", color="#1565c0", label="A1 REV |G_{S->M}|")
    ax1[2].set_xticks([0, 1], ["C0 (+0 pA)", f"C1 (+{summary['chosen_i_som_s_pA']:g} pA)"])
    ax1[2].set_xlim(-0.3, 1.3)
    ax1[2].set_ylabel("|G_{S->M}| (Hz/pA)")
    ax1[2].set_title("C: Reverse Transfer Control", fontsize=8.5, fontweight="bold")
    ax1[2].legend(fontsize=7.4, frameon=True)
    ax1[2].grid(alpha=0.25)
    if cl1f.check_text_overlaps(fig1):
        raise RuntimeError("Stage 2A fig1 text overlap")
    fig1_path = VIZ_DIR / "fig1_stage2a_shunting_interaction.png"
    fig1.savefig(fig1_path, dpi=200)
    plt.close(fig1)

    # fig2: SST conductance, rates, 12-ch LFP
    fig2, ax2 = plt.subplots(1, 3, figsize=(15.5, 4.5), constrained_layout=True)
    cells = ("A0_B0_C0", "A1_B0_C0", "A0_B0_C1", "A1_B0_C1")
    xc = np.arange(4)
    ax2[0].bar(xc, [co["S_E_g_SST_dend_nS"][c]["mean"] for c in cells], color=["#90a4ae", "#4caf50", "#ff9800", "#2e7d32"])
    ax2[0].set_xticks(xc, ["A0_C0", "A1_C0", "A0_C1", "A1_C1"], fontsize=8.0)
    ax2[0].set_ylabel("S_E g_SST_dend (nS)")
    ax2[0].set_title("A: Dendritic SST Conductance", fontsize=8.5, fontweight="bold")
    ax2[0].grid(alpha=0.25, axis="y")

    ax2[1].bar(xc - 0.18, [co["S_E_hz"][c]["mean"] for c in cells], width=0.36, color="#1565c0", label="S_E (Hz)")
    ax2[1].bar(xc + 0.18, [co["S_SOM_hz"][c]["mean"] / 10.0 for c in cells], width=0.36, color="#ff9800", label="S_SOM / 10 (Hz)")
    ax2[1].set_xticks(xc, ["A0_C0", "A1_C0", "A0_C1", "A1_C1"], fontsize=8.0)
    ax2[1].set_ylabel("Firing Rate (Hz)")
    ax2[1].set_title("B: Layer-S E & SOM Rates", fontsize=8.5, fontweight="bold")
    ax2[1].legend(fontsize=7.3, frameon=True)
    ax2[1].grid(alpha=0.25, axis="y")

    gt_ab = [co["lfp_12ch_comp"]["ref_guide_tube_200um"]["r_ab"][c]["mean"] for c in cells]
    gt_gm = [co["lfp_12ch_comp"]["ref_guide_tube_200um"]["r_gm"][c]["mean"] for c in cells]
    ax2[2].bar(xc - 0.18, gt_ab, width=0.36, color="#78909c", label="gt200 r_ab")
    ax2[2].bar(xc + 0.18, gt_gm, width=0.36, color="#6a1b9a", label="gt200 r_gm")
    ax2[2].axhline(0.0, color="#444444", lw=0.7)
    ax2[2].axhline(0.6, color="#c62828", ls="--", lw=0.8)
    ax2[2].set_ylim(-0.68, 0.80)
    ax2[2].set_xticks(xc, ["A0_C0", "A1_C0", "A0_C1", "A1_C1"], fontsize=8.0)
    ax2[2].set_ylabel("12-ch Forward LFP r")
    ax2[2].set_title("C: 12-ch Forward LFP (gt200)", fontsize=8.5, fontweight="bold")
    ax2[2].legend(fontsize=7.3, frameon=True, loc="upper right")
    ax2[2].grid(alpha=0.25, axis="y")
    if cl1f.check_text_overlaps(fig2):
        raise RuntimeError("Stage 2A fig2 text overlap")
    fig2_path = VIZ_DIR / "fig2_stage2a_sst_conductance_and_lfp.png"
    fig2.savefig(fig2_path, dpi=200)
    plt.close(fig2)

    atlas_p = VIZ_DIR / "atlas" / "index.html"
    atlas_p.parent.mkdir(parents=True, exist_ok=True)
    atlas_p.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>H_CL1_T3 Stage 2A Atlas</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;max-width:1200px;color:#1a1a1a}}img{{max-width:100%;border:1px solid #ccc;margin:8px 0 20px 0}}pre{{background:#f6f8fa;padding:12px;border-radius:6px}}</style></head>
<body><h1>H_CL1_T3 Stage 2A Atlas (2x2 A x C Shunting-Shielding)</h1>
<p><strong>Outcome:</strong> {summary['outcome']['classification']} | <strong>C1 Dose:</strong> +{summary['chosen_i_som_s_pA']:g} pA</p>
<h2>V0, V1, V2</h2><img src="../jaxfne_network_hspice.png"><img src="../raster_initial_1000ms.png"><img src="../raster_final.png">
<h2>V3 Diagnostics</h2><img src="../fig1_stage2a_shunting_interaction.png"><img src="../fig2_stage2a_sst_conductance_and_lfp.png">
<h2>Gates</h2><pre>{json.dumps(summary['gates'], indent=2)}</pre></body></html>""", encoding="utf-8")
    return {"V2": str(v2_path), "fig1": str(fig1_path), "fig2": str(fig2_path), "V3": str(atlas_p)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("run", "calibrate", "wave", "analyze", "viz"), required=True)
    ap.add_argument("--arm", choices=tuple(C1_ARMS), default="A0_B0_C1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--duration-s", type=float, default=1.0)
    ap.add_argument("--i-som", type=float, default=None)
    ap.add_argument("--out-dir", type=Path, default=OUT_CALIB)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.mode == "run":
        run_single_c1(args.arm, args.seed, args.duration_s, float(args.i_som or 60.0), args.out_dir)
    elif args.mode == "calibrate":
        doc = run_calibrate()
        if not doc["gates"]["all_ok"]:
            sys.exit(1)
    elif args.mode == "wave":
        run_wave(args.workers, args.i_som)
    elif args.mode == "analyze":
        doc = analyze_stage2a()
        if not doc["gates"]["all_ok"]:
            sys.exit(1)
    elif args.mode == "viz":
        res = generate_viz()
        print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
