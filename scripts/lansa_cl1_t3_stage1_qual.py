#!/usr/bin/env python3
"""H_CL1_T3 Stage 1 Pre-Execution Qualification & Transfer-Estimator Driver.

Modes:
  --mode parity   Run canonical JaxFNE 3153d973 pin & delta-parity audit only.
  --mode v0       Generate V0 HSPICE-style Stage 1 schematic (no simulation).
  --mode run      Execute one bounded simulation (--arm ... --seed N --duration-s T --a-tone P --out-dir DIR).
  --mode smoke    Calibrate weak probe amplitude, run 5 bounded 1.0 s smoke arms, V0/V1, and analyze.
  --mode analyze  Re-run parity + synthetic checks + smoke analysis and write stage1_qual_summary.json.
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
TIER2_JAXFNE = Path("/mnt/d/repos/_work/_temp_jaxfne_adex2comp")
PHASE_B_CODE_SHA = "3153d973b49503f512409839d6431c306ce12f90"
PY_058 = "/home/hamm/.venvs/jomission058/bin/python"

if os.environ.get("JAXFNE_SITE"):
    _jf_site = os.environ["JAXFNE_SITE"]
    if _jf_site not in sys.path:
        sys.path.insert(0, _jf_site)

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jaxfne as jtfne  # noqa: E402
from jaxfne import _construct_adex as ca  # noqa: E402
from jaxfne import _construct_adex2comp as ca2  # noqa: E402
from jaxfne import emitters_adex as ea  # noqa: E402
from jaxfne import emitters_adex2comp as ea2  # noqa: E402
from jomission.laminar import caminos_e0 as c0  # noqa: E402
from jomission.laminar import caminos_stack as cs  # noqa: E402

import e2_scorer as sc  # noqa: E402
import lansa_cl1_closed_loop_2x2 as cl1  # noqa: E402
import lansa_cl1_figures as cl1f  # noqa: E402
import lansa_cl1_tier2_run as t2r  # noqa: E402
import lansa_forward_lfp_route_a as ra  # noqa: E402
import lansa_node0_qual as n0q  # noqa: E402
import lansa_node0_replay as n0r  # noqa: E402
import lansa_node0b_source_decomp as n0b  # noqa: E402
import lansa_node0c_factorial as n0c  # noqa: E402
import lansa_nulls_rws_scan as rws  # noqa: E402

OUT_SMOKE = ROOT / "outputs" / "lansa_cl1_t3_stage1_qual" / "smoke"
VIZ_DIR = ROOT / "results" / "viz" / "lansa_cl1_tier3_stage1"
SUMMARY_OUT = ROOT / "results" / "lansa_nulls" / "cl1_tier3_stage1_qual" / "stage1_qual_summary.json"

LAYOUT_D0 = cl1.CL1_DRIVE_LAYOUTS["D0_canonical"]
MODULES = ("S", "M", "D")
POPS = ("E", "PV", "SOM")
TYPE_COLOR = {"E": "#8e24aa", "PV": "#1565c0", "SOM": "#ff9800"}
RASTER_N = {"E": 200, "PV": 50, "SOM": 50}

DT_MS = 0.1
GC_PHYS_NS = 20.0
ALPHA_SOMA_E = 0.5
EXT_COMP = 0
V_REF_MV = -65.0
FREQS = sc.F.astype(np.float64)

T_PERIOD_S = 0.4
DF_HZ = 2.5
F_M_AB = (10.0, 17.5, 20.0, 27.5)
F_M_GM = (50.0, 57.5, 60.0, 67.5, 70.0, 77.5, 80.0, 87.5, 90.0, 97.5)
F_S_AB = (12.5, 15.0, 22.5, 25.0)
F_S_GM = (52.5, 55.0, 62.5, 65.0, 72.5, 75.0, 82.5, 85.0, 92.5, 95.0)
F_NOISE_GM = (40.0, 42.5, 45.0, 47.5, 102.5, 105.0, 107.5, 110.0)
F_NOISE_AB = (5.0, 7.5, 32.5, 35.0)

FF_RULES = ("x_M_S_e_e", "x_M_S_e_pv", "x_M_S_e_som", "x_M_D_e_e", "x_M_D_e_pv", "x_M_D_e_som")
FB_RULES = ("x_S_M_e_e", "x_S_M_e_pv", "x_S_M_e_som", "x_D_M_e_e", "x_D_M_e_pv", "x_D_M_e_som")

STAGE1_ARMS = {
    "A0_UNPERT": {"label": "A0 baseline (unperturbed)", "ff_comp": 1, "fb_comp": 1, "gc_nS": GC_PHYS_NS, "perturbed": False},
    "A0_B0_C0": {"label": "A0 baseline (FF -> dend)", "ff_comp": 1, "fb_comp": 1, "gc_nS": GC_PHYS_NS, "perturbed": True},
    "A1_B0_C0": {"label": "A1 intervention (FF -> soma)", "ff_comp": 0, "fb_comp": 1, "gc_nS": GC_PHYS_NS, "perturbed": True},
    "CTRL_GC0": {"label": "Control g_c=0 (decoupled)", "ff_comp": 1, "fb_comp": 1, "gc_nS": 0.0, "perturbed": True},
    "CTRL_SWAP": {"label": "Control swapped (FF->dend, FB->soma)", "ff_comp": 1, "fb_comp": 0, "gc_nS": GC_PHYS_NS, "perturbed": True},
}

STOP_RATE_RANGE_HZ = (0.1, 100.0)
STOP_VM_RANGE_MV = (-95.0, -30.0)


def read_proc_mem_mb() -> dict[str, float]:
    """Read current process VmHWM and PSS (MiB) from /proc/self."""
    vmhwm = float(n0b.read_proc_vmhwm_mb())
    pss = float("nan")
    smaps = Path("/proc/self/smaps_rollup")
    if smaps.is_file():
        for line in smaps.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("Pss:"):
                pss = float(line.split()[1]) / 1024.0
                break
    return {"vmhwm_mb": round(vmhwm, 2), "pss_mb": round(pss, 2) if np.isfinite(pss) else None}


def _swap_jaxfne(repo_path: Path, need_ca2: bool = True):
    for k in [k for k in sys.modules if k == "jaxfne" or k.startswith("jaxfne.")]:
        del sys.modules[k]
    repo_s = str(repo_path)
    sys.path[:] = [repo_s] + [p for p in sys.path if p != repo_s]
    import jaxfne as jf_mod
    import jaxfne._construct_adex as ca_mod
    ca2_mod = None
    if need_ca2:
        import jaxfne._construct_adex2comp as ca2_mod
    import jaxfne.emitters_adex as ea_mod
    import jaxfne.emitters_adex2comp as ea2_mod
    return jf_mod, ca_mod, ca2_mod, ea_mod, ea2_mod


def audit_canonical_phase_b_pin() -> dict:
    """Pin JaxFNE 3153d973 code + 755e999e gL_exp_nS spec alignment + delta parity."""
    head_sha = subprocess.run(["git", "-C", str(CANONICAL_JAXFNE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    orig_sha = subprocess.run(["git", "-C", str(CANONICAL_JAXFNE), "rev-parse", "origin/dev"], capture_output=True, text=True).stdout.strip()
    is_anc = subprocess.run(
        ["git", "-C", str(CANONICAL_JAXFNE), "merge-base", "--is-ancestor", PHASE_B_CODE_SHA, "HEAD"],
        capture_output=True, text=True,
    ).returncode == 0
    code_diff = subprocess.run(
        ["git", "-C", str(CANONICAL_JAXFNE), "diff", "--stat", f"{PHASE_B_CODE_SHA}..HEAD", "--", "jaxfne/"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    spec_path = CANONICAL_JAXFNE / "artifacts" / "programme" / "design" / "plans" / "adex2comp" / "adex2comp_design_spec.md"
    spec_line43 = spec_path.read_text(encoding="utf-8").splitlines()[42]
    spec_gl_exp_aligned = ("g_{L,\\mathrm{exp},i}" in spec_line43) and ("g_{L,s,i} + g_{L,d,i}" in spec_line43)

    pb_receipt_p = CANONICAL_JAXFNE / "artifacts" / "programme" / "design" / "plans" / "adex2comp" / "adex2comp_phase_b_receipt.json"
    pb_receipt = json.loads(pb_receipt_p.read_text(encoding="utf-8"))
    prior_parity_p = ROOT / "results" / "lansa_nulls" / "cl1_tier3_prep" / "phase_b_consumer_parity.json"
    prior_parity = json.loads(prior_parity_p.read_text(encoding="utf-8"))

    # N=12 S/M/D micro-network delta-parity on canonical JaxFNE (3153d973 code)
    jf, _, ca2_m, _, ea2_m = _swap_jaxfne(CANONICAL_JAXFNE, need_ca2=True)
    n = 12
    rows = []
    nid = 0
    for m in MODULES:
        for ct in ("E", "E", "PV", "SOM"):
            rows.append({"neuron_id": nid, "area": "V1", "layer": m, "cell_type": ct})
            nid += 1

    cfg = (
        jf.Configuration()
        .network(name="lansa_stage1_delta", n=n, cell_types={"E": 0.5, "PV": 0.25, "SOM": 0.25})
        .emitter(family="adex2comp", adex_decay="exp", adex_step_order="default")
        .runtime(seed=7)
        .cell_params({"cell_type": "E"}, {"alpha_soma": 0.5, "g_c_nS": 20.0})
        .cell_params({"cell_type": "PV"}, {"alpha_soma": 1.0, "g_c_nS": 0.0})
        .cell_params({"cell_type": "SOM"}, {"alpha_soma": 1.0, "g_c_nS": 0.0})
        .mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .mechanisms(name="GABA_PV", kind="receptor", params={"tau_ms": 6.0, "reversal_mV": -70.0})
        .mechanisms(name="GABA_SST", kind="receptor", params={"tau_ms": 20.0, "reversal_mV": -70.0})
        .connections(name="ee_ff", source={"cell_type": "E", "layer": "M"}, target={"cell_type": "E", "layer": "S"}, mechanism="AMPA", weight=2.5, probability=1.0, delay_ms=2.0, target_compartment="dendrite")
        .connections(name="ee_fb", source={"cell_type": "E", "layer": "D"}, target={"cell_type": "E", "layer": "S"}, mechanism="AMPA", weight=2.0, probability=1.0, delay_ms=2.0, target_compartment="dendrite")
        .connections(name="pv_e", source={"cell_type": "PV"}, target={"cell_type": "E"}, mechanism="GABA_PV", weight=4.0, probability=1.0, delay_ms=2.0, target_compartment="soma")
        .connections(name="som_e", source={"cell_type": "SOM"}, target={"cell_type": "E"}, mechanism="GABA_SST", weight=3.5, probability=1.0, delay_ms=2.0, target_compartment="dendrite")
        .connectivity(edge_seed=7)
    )
    model = ca2_m.construct_adex2comp_model(cfg, neuron_rows=rows, positions=np.zeros((n, 3)))
    sim = jf.Simulation(
        duration_ms=12.0, dt_ms=0.1,
        poisson_drive={"n_sources": 560, "rate_hz": 4.0, "weight_nS": 3.5, "mechanism": "AMPA", "target_cell_types": ["E", "PV"], "delay_ms": 2.0, "seed": 1, "target_compartment": "soma"},
        axial_source_mode="i_ax_solved",
        runtime=jf.RuntimeConfig(recurrent_backend="edge_list", edge_delivery="event"),
    )
    sig = model.simulate(sim)
    kargs = ca2_m.adex2comp_kernel_args(model, 0.1, dtype="float32")
    ext_kw = ca2_m.adex2comp_external_drive_kwargs(model, sim)
    out_dir = ea2_m.simulate_adex2comp(**kargs, **ext_kw, n_steps=120, dt_ms=0.1, record_v=True, edge_delivery="event")

    diff_sim_vs_direct = {
        "spikes": float(np.max(np.abs(np.asarray(sig.spikes, dtype=np.float64) - np.asarray(out_dir["spikes"], dtype=np.float64)))),
        "V_m": float(np.max(np.abs(np.asarray(sig.V_m, dtype=np.float64) - np.asarray(out_dir["V_s_mV"], dtype=np.float64)))),
        "V_d": float(np.max(np.abs(np.asarray(sig.V_d, dtype=np.float64) - np.asarray(out_dir["V_d_mV"], dtype=np.float64)))),
        "I_ax_solved": float(np.max(np.abs(np.asarray(sig.I_ax_solved, dtype=np.float64) - np.asarray(out_dir["I_ax_solved_pA"], dtype=np.float64)))),
    }

    # edge_compartment == receptor_comp=(1,0,1) parity
    kargs_rc = dict(kargs)
    kargs_rc.pop("edge_compartment", None)
    params_p2 = kargs_rc.pop("params")
    out_rc = ea2_m.simulate_adex2comp(params_p2, **kargs_rc, **ext_kw, receptor_comp=(1, 0, 1), n_steps=120, dt_ms=0.1, record_v=True, edge_delivery="event")
    diff_ecomp_vs_rc = {
        "spikes": float(np.max(np.abs(np.asarray(out_dir["spikes"], dtype=np.float64) - np.asarray(out_rc["spikes"], dtype=np.float64)))),
        "V_s_mV": float(np.max(np.abs(np.asarray(out_dir["V_s_mV"], dtype=np.float64) - np.asarray(out_rc["V_s_mV"], dtype=np.float64)))),
        "V_d_mV": float(np.max(np.abs(np.asarray(out_dir["V_d_mV"], dtype=np.float64) - np.asarray(out_rc["V_d_mV"], dtype=np.float64)))),
        "I_ax_solved_pA": float(np.max(np.abs(np.asarray(out_dir["I_ax_solved_pA"], dtype=np.float64) - np.asarray(out_rc["I_ax_solved_pA"], dtype=np.float64)))),
    }

    # Flipping M->S AMPA (rule_id == 0) to soma=0 preserves weights, shifts g_mean_nS
    ecomp_flip = np.asarray(kargs["edge_compartment"]).copy()
    st_m = model.static["adex2comp"]
    rule_id_arr = np.asarray(st_m["rule_id"])
    rnames_m = [r[0] for r in st_m["rules"]]
    ff_idx = rnames_m.index("ee_ff")
    ecomp_flip[rule_id_arr == ff_idx] = 0
    kargs_flip = dict(kargs)
    kargs_flip["edge_compartment"] = ecomp_flip
    g_masks = np.zeros((1, n), dtype=bool)
    g_masks[0, [0, 1]] = True  # S_E
    out_base_g = ea2_m.simulate_adex2comp(**kargs, **ext_kw, n_steps=120, dt_ms=0.1, group_masks=g_masks, edge_delivery="event")
    out_flip_g = ea2_m.simulate_adex2comp(**kargs_flip, **ext_kw, n_steps=120, dt_ms=0.1, group_masks=g_masks, edge_delivery="event")
    g_soma_ampa_base = float(np.mean(out_base_g["g_mean_nS"][:, 0, 0]))
    g_soma_ampa_flip = float(np.mean(out_flip_g["g_mean_nS"][:, 0, 0]))

    # g_c=0 decoupling check
    params_gc0 = params_p2._replace(gc_nS=jnp.zeros_like(params_p2.gc_nS))
    kargs_gc0 = dict(kargs)
    kargs_gc0["params"] = params_gc0
    out_gc0 = ea2_m.simulate_adex2comp(**kargs_gc0, **ext_kw, n_steps=120, dt_ms=0.1, record_v=True, edge_delivery="event")
    gc0_max_iax = float(np.max(np.abs(np.asarray(out_gc0["I_ax_solved_pA"], dtype=np.float64))))

    # Parity vs Tier 2 c572d5b7
    _, _, _, ea_t2, ea2_t2 = _swap_jaxfne(TIER2_JAXFNE, need_ca2=False)
    base_t2 = ea_t2.make_adex_params([r["cell_type"] for r in rows])
    base_t2 = ea_t2.AdExParams(*[jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x for x in base_t2])
    is_e = np.array([r["cell_type"] == "E" for r in rows], dtype=bool)
    out_t2 = ea2_t2.simulate_adex2comp(
        base_t2,
        alpha_soma=np.where(is_e, 0.5, 1.0).astype(np.float32),
        g_c_nS=np.where(is_e, 20.0, 0.0).astype(np.float32),
        receptor_comp=(1, 0, 1), ext_comp=0, n_steps=120, dt_ms=0.1,
        edge_pre=kargs_rc["edge_pre"], edge_post=kargs_rc["edge_post"],
        edge_weight_nS=kargs_rc["edge_weight_nS"], edge_receptor=kargs_rc["edge_receptor"],
        edge_delay_steps=kargs_rc["edge_delay_steps"],
        receptor_reversal_mV=kargs_rc["receptor_reversal_mV"], receptor_tau_ms=kargs_rc["receptor_tau_ms"],
        decay=kargs_rc["decay"], step_order=kargs_rc["step_order"],
        ext_targets=ext_kw["ext_targets"], ext_lambda=ext_kw["ext_lambda"],
        ext_weight_nS=ext_kw["ext_weight_nS"], ext_receptor=ext_kw["ext_receptor"],
        ext_delay_steps=ext_kw["ext_delay_steps"], key=ext_kw["key"],
        record_v=True, edge_delivery="event",
    )
    diff_3153_vs_t2 = {
        "spikes": float(np.max(np.abs(np.asarray(out_rc["spikes"], dtype=np.float64) - np.asarray(out_t2["spikes"], dtype=np.float64)))),
        "V_s_mV": float(np.max(np.abs(np.asarray(out_rc["V_s_mV"], dtype=np.float64) - np.asarray(out_t2["V_s_mV"], dtype=np.float64)))),
        "V_d_mV": float(np.max(np.abs(np.asarray(out_rc["V_d_mV"], dtype=np.float64) - np.asarray(out_t2["V_d_mV"], dtype=np.float64)))),
    }

    # Restore canonical jaxfne in sys.modules
    _swap_jaxfne(CANONICAL_JAXFNE, need_ca2=True)

    sources_eq_iax = float(np.max(np.abs(np.asarray(sig.sources) - np.asarray(sig.I_ax_solved)))) == 0.0
    all_ok = bool(
        is_anc
        and code_diff == ""
        and spec_gl_exp_aligned
        and int(np.sum(np.asarray(sig.spikes))) > 0
        and sig.V_d is not None
        and sig.I_ax_solved is not None
        and sources_eq_iax
        and max(diff_sim_vs_direct.values()) == 0.0
        and max(diff_ecomp_vs_rc.values()) == 0.0
        and g_soma_ampa_flip > g_soma_ampa_base
        and gc0_max_iax == 0.0
        and max(diff_3153_vs_t2.values()) == 0.0
        and bool(prior_parity["gates"]["all_ok"])
    )
    return {
        "canonical_jaxfne_code_sha": PHASE_B_CODE_SHA,
        "canonical_jaxfne_head_sha": head_sha,
        "canonical_jaxfne_origin_dev_sha": orig_sha,
        "code_sha_is_ancestor_of_head": is_anc,
        "jaxfne_dir_diff_since_3153d973": code_diff,
        "spec_gl_exp_nS_aligned": spec_gl_exp_aligned,
        "reused_phase_b_receipt_sha": pb_receipt.get("canonical_ff_sha"),
        "reused_phase_b_broad_gate": pb_receipt["verification"]["final_sha_broad_gate"],
        "reused_prior_consumer_parity_all_ok": bool(prior_parity["gates"]["all_ok"]),
        "delta_parity_n12": {
            "total_spikes": int(np.sum(np.asarray(sig.spikes))),
            "sources_equals_I_ax_solved": sources_eq_iax,
            "simulate_vs_direct_max_diff": diff_sim_vs_direct,
            "edge_compartment_vs_receptor_comp_max_diff": diff_ecomp_vs_rc,
            "flip_ff_soma_g_ampa_soma_nS": {"base_dend": g_soma_ampa_base, "flipped_soma": g_soma_ampa_flip},
            "gc0_max_abs_I_ax_solved_pA": gc0_max_iax,
            "parity_3153d973_vs_c572d5b7_max_diff": diff_3153_vs_t2,
        },
        "ok": all_ok,
    }


def build_stage1_edge_compartment(model, rows: list[dict], arm: str) -> tuple[np.ndarray, dict]:
    """Construct per-edge compartment array (0=soma, 1=dendrite) with matched nominal weights."""
    if arm not in STAGE1_ARMS:
        raise ValueError(f"Unknown Stage 1 arm {arm!r}")
    st = model.static["adex"]
    rnames = [r[0] for r in st["rules"]]
    rid = np.asarray(st["rule_id"], dtype=np.int64)
    rec = np.asarray(st["receptor"], dtype=np.int64)
    rec_names = tuple(st["receptor_names"])
    # Baseline: ampa->1 (dend), gaba->0 (soma), gaba_sst->1 (dend)
    base_comp = np.array([1 if rn == "ampa" or rn.startswith("gaba_sst") else 0 for rn in rec_names], dtype=np.int64)
    ecomp = base_comp[rec].copy()

    spec = STAGE1_ARMS[arm]
    flipped_rules: dict[str, int] = {}
    if spec["ff_comp"] == 0:
        for rname in FF_RULES:
            if rname in rnames:
                mask = rid == rnames.index(rname)
                ecomp[mask] = 0
                flipped_rules[rname] = int(np.sum(mask))
    if spec["fb_comp"] == 0:
        for rname in FB_RULES:
            if rname in rnames:
                mask = rid == rnames.index(rname)
                ecomp[mask] = 0
                flipped_rules[rname] = int(np.sum(mask))

    meta = {
        "arm": arm,
        "receptor_names": list(rec_names),
        "n_edges": int(ecomp.size),
        "n_soma_edges": int(np.sum(ecomp == 0)),
        "n_dend_edges": int(np.sum(ecomp == 1)),
        "flipped_rules_edge_counts": flipped_rules,
        "n_flipped_total": int(sum(flipped_rules.values())),
        "n_flipped_E_target": int(sum(v for k, v in flipped_rules.items() if k.endswith("_e_e"))),
    }
    return ecomp, meta


def build_orthogonal_multisine(n_steps: int, dt_ms: float, seed: int, a_tone_pA: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build zero-mean frequency-interleaved Schroeder multisine probes (u_M, u_S) in pA."""
    if a_tone_pA == 0.0:
        z = np.zeros(n_steps, dtype=np.float64)
        return z, z.copy(), {"a_tone_pA": 0.0, "tau_M_s": 0.0, "tau_S_s": 0.0, "crest_M": 0.0, "crest_S": 0.0}

    t_s = np.arange(n_steps, dtype=np.float64) * (dt_ms / 1000.0)
    rng = np.random.default_rng(10_000 + int(seed))
    tau_m = float(rng.uniform(0.0, T_PERIOD_S))
    tau_s = float(rng.uniform(0.0, T_PERIOD_S))

    def _synth(freqs: tuple[float, ...], tau_shift: float) -> np.ndarray:
        k_n = len(freqs)
        sig = np.zeros(n_steps, dtype=np.float64)
        for idx, f_hz in enumerate(freqs):
            phi = -np.pi * idx * (idx + 1) / float(k_n)
            sig += float(a_tone_pA) * np.cos(2.0 * np.pi * f_hz * (t_s - tau_shift) + phi)
        return sig

    f_m = F_M_AB + F_M_GM
    f_s = F_S_AB + F_S_GM
    u_m = _synth(f_m, tau_m)
    u_s = _synth(f_s, tau_s)
    rms_m = float(np.sqrt(np.mean(u_m ** 2)))
    rms_s = float(np.sqrt(np.mean(u_s ** 2)))
    meta = {
        "a_tone_pA": float(a_tone_pA),
        "tau_M_s": tau_m,
        "tau_S_s": tau_s,
        "rms_M_pA": rms_m,
        "rms_S_pA": rms_s,
        "peak_M_pA": float(np.max(np.abs(u_m))),
        "peak_S_pA": float(np.max(np.abs(u_s))),
        "crest_M": float(np.max(np.abs(u_m)) / max(rms_m, 1e-12)),
        "crest_S": float(np.max(np.abs(u_s)) / max(rms_s, 1e-12)),
    }
    return u_m, u_s, meta


def estimate_directional_transfer(
    r_m_1ms: np.ndarray,
    r_s_1ms: np.ndarray,
    u_m_1ms: np.ndarray,
    u_s_1ms: np.ndarray,
) -> dict:
    """Estimate absolute forward |G_{M->S}|, reverse |G_{S->M}|, closed-loop T, DAI, and SNR."""
    step_ep = int(round(T_PERIOD_S * 1000.0))  # 400 ms -> df = 2.5 Hz
    n_ep = int(r_m_1ms.size // step_ep)
    if n_ep < 1 or n_ep * step_ep != r_m_1ms.size:
        raise ValueError(f"Expected integer multiple of {step_ep} 1ms bins, got {r_m_1ms.size}")

    rm_ep = r_m_1ms.reshape(n_ep, step_ep)
    rs_ep = r_s_1ms.reshape(n_ep, step_ep)
    um_ep = u_m_1ms.reshape(n_ep, step_ep)
    us_ep = u_s_1ms.reshape(n_ep, step_ep)

    Rm = np.fft.rfft(rm_ep, axis=1)
    Rs = np.fft.rfft(rs_ep, axis=1)
    Um = np.fft.rfft(um_ep, axis=1)
    Us = np.fft.rfft(us_ep, axis=1)

    def _idx(freqs: tuple[float, ...]) -> np.ndarray:
        return np.array([int(round(f / DF_HZ)) for f in freqs], dtype=np.int64)

    im_gm, is_gm = _idx(F_M_GM), _idx(F_S_GM)
    im_ab, is_ab = _idx(F_M_AB), _idx(F_S_AB)
    in_gm, in_ab = _idx(F_NOISE_GM), _idx(F_NOISE_AB)

    def _band(im: np.ndarray, is_: np.ndarray, inoise: np.ndarray) -> dict:
        su_m = np.mean(np.abs(Um[:, im]) ** 2, axis=0)
        su_s = np.mean(np.abs(Us[:, is_]) ** 2, axis=0)
        if np.any(su_m <= 1e-18) or np.any(su_s <= 1e-18):
            return {"abs_G_MS": 0.0, "abs_G_SM": 0.0, "abs_G_MM": 0.0, "abs_G_SS": 0.0, "abs_T_MS": 0.0, "abs_T_SM": 0.0, "DAI_G": 0.0, "DAI_T": 0.0, "self_snr_M": 0.0, "self_snr_S": 0.0, "cross_snr_MS": 0.0, "cross_snr_SM": 0.0}

        s_rsum = np.mean(Rs[:, im] * np.conj(Um[:, im]), axis=0)
        s_rmum = np.mean(Rm[:, im] * np.conj(Um[:, im]), axis=0)
        s_rmus = np.mean(Rm[:, is_] * np.conj(Us[:, is_]), axis=0)
        s_rsus = np.mean(Rs[:, is_] * np.conj(Us[:, is_]), axis=0)

        g_ms = s_rsum / su_m
        g_mm = s_rmum / su_m
        g_sm = s_rmus / su_s
        g_ss = s_rsus / su_s
        t_ms = s_rsum / np.where(np.abs(s_rmum) > 1e-18, s_rmum, 1e-18 + 0j)
        t_sm = s_rmus / np.where(np.abs(s_rsus) > 1e-18, s_rsus, 1e-18 + 0j)

        ag_ms = float(np.sqrt(np.mean(np.abs(g_ms) ** 2)))
        ag_sm = float(np.sqrt(np.mean(np.abs(g_sm) ** 2)))
        ag_mm = float(np.sqrt(np.mean(np.abs(g_mm) ** 2)))
        ag_ss = float(np.sqrt(np.mean(np.abs(g_ss) ** 2)))
        at_ms = float(np.sqrt(np.mean(np.abs(t_ms) ** 2)))
        at_sm = float(np.sqrt(np.mean(np.abs(t_sm) ** 2)))

        dai_g = float((ag_ms ** 2 - ag_sm ** 2) / max(ag_ms ** 2 + ag_sm ** 2, 1e-30))
        dai_t = float((at_ms ** 2 - at_sm ** 2) / max(at_ms ** 2 + at_sm ** 2, 1e-30))

        pm_noise = float(np.mean(np.abs(Rm[:, inoise]) ** 2))
        ps_noise = float(np.mean(np.abs(Rs[:, inoise]) ** 2))
        self_snr_m = float(np.mean(np.abs(Rm[:, im]) ** 2) / max(pm_noise, 1e-30))
        self_snr_s = float(np.mean(np.abs(Rs[:, is_]) ** 2) / max(ps_noise, 1e-30))
        cross_snr_ms = float(np.mean(np.abs(Rs[:, im]) ** 2) / max(ps_noise, 1e-30))
        cross_snr_sm = float(np.mean(np.abs(Rm[:, is_]) ** 2) / max(pm_noise, 1e-30))

        return {
            "abs_G_MS": ag_ms,
            "abs_G_SM": ag_sm,
            "abs_G_MM": ag_mm,
            "abs_G_SS": ag_ss,
            "abs_T_MS": at_ms,
            "abs_T_SM": at_sm,
            "DAI_G": dai_g,
            "DAI_T": dai_t,
            "self_snr_M": self_snr_m,
            "self_snr_S": self_snr_s,
            "cross_snr_MS": cross_snr_ms,
            "cross_snr_SM": cross_snr_sm,
        }

    return {"n_epochs": n_ep, "gamma_50_100": _band(im_gm, is_gm, in_gm), "alpha_beta_10_30": _band(im_ab, is_ab, in_ab)}


def classify_stage1_outcome(
    delta_g_ff: np.ndarray,
    delta_g_rev: np.ndarray,
    delta_dai: np.ndarray,
    *,
    stop_triggered: bool = False,
    alpha: float = 0.05,
) -> dict:
    """Deterministic Stage 1 outcome classifier separating FF gain from reverse suppression."""
    if stop_triggered:
        return {"classification": "STAGE1_STOP_STATE_TRIGGERED"}
    st_ff = cl1._paired_contrast_stats(delta_g_ff)
    st_rev = cl1._paired_contrast_stats(delta_g_rev)
    st_dai = cl1._paired_contrast_stats(delta_dai)
    holm_p = n0r.holm_bonferroni([st_ff["p_perm_exact"], st_dai["p_perm_exact"]])

    ff_sig = (st_ff["mean"] > 0.0) and (holm_p[0] <= alpha)
    dai_sig = (st_dai["mean"] > 0.0) and (holm_p[1] <= alpha)
    rev_supp = (st_rev["mean"] < 0.0) and (st_rev["p_perm_exact"] <= alpha)

    if ff_sig and dai_sig:
        label = "STAGE1_FF_ENHANCEMENT_SUPPORTED"
    elif dai_sig and (not ff_sig) and rev_supp:
        label = "STAGE1_DAI_VIA_REVERSE_SUPPRESSION_NOT_FF_ENHANCEMENT"
    else:
        label = "STAGE1_NULL_NO_FF_GAIN"

    return {
        "classification": label,
        "primary_holm": {
            "Delta_G_FF_gm": {**st_ff, "p_holm": holm_p[0]},
            "Delta_DAI_MS_gm": {**st_dai, "p_holm": holm_p[1]},
        },
        "reverse_transfer_Delta_G_SM_gm": st_rev,
    }


def verify_transfer_estimator_synthetic() -> dict:
    """Known-positive (FF gain), known-negative (reverse suppression), and decoupled-null synthetic check."""
    n_seeds = 8
    n_steps = 80000  # 8.0 s at 0.1 ms, 2.0 s discard -> 6.0 s = 15 epochs
    dt_ms = 0.1

    def _sim_2node(seed: int, w_ff: float, w_fb: float) -> dict:
        u_m, u_s, _ = build_orthogonal_multisine(n_steps, dt_ms, seed, a_tone_pA=10.0)
        u_m_1ms = u_m[20000:].reshape(6000, 10).mean(axis=1)
        u_s_1ms = u_s[20000:].reshape(6000, 10).mean(axis=1)
        rng = np.random.default_rng(50_000 + seed)
        rm = np.zeros(6000, dtype=np.float64)
        rs = np.zeros(6000, dtype=np.float64)
        nm = rng.normal(0.0, 0.25, size=6000)
        ns = rng.normal(0.0, 0.25, size=6000)
        for t in range(2, 6000):
            rm[t] = 0.55 * rm[t - 1] + 0.08 * u_m_1ms[t - 1] + w_fb * rs[t - 2] + nm[t]
            rs[t] = 0.55 * rs[t - 1] + 0.08 * u_s_1ms[t - 1] + w_ff * rm[t - 2] + ns[t]
        return estimate_directional_transfer(rm, rs, u_m_1ms, u_s_1ms)

    base = [_sim_2node(s, 0.25, 0.20) for s in range(1, n_seeds + 1)]
    ff_up = [_sim_2node(s, 0.45, 0.20) for s in range(1, n_seeds + 1)]
    rev_dn = [_sim_2node(s, 0.21, 0.05) for s in range(1, n_seeds + 1)]
    decoupled = [_sim_2node(s, 0.0, 0.0) for s in range(1, n_seeds + 1)]

    cls_ff = classify_stage1_outcome(
        np.array([a["gamma_50_100"]["abs_G_MS"] - b["gamma_50_100"]["abs_G_MS"] for a, b in zip(ff_up, base)]),
        np.array([a["gamma_50_100"]["abs_G_SM"] - b["gamma_50_100"]["abs_G_SM"] for a, b in zip(ff_up, base)]),
        np.array([a["gamma_50_100"]["DAI_G"] - b["gamma_50_100"]["DAI_G"] for a, b in zip(ff_up, base)]),
    )
    cls_rev = classify_stage1_outcome(
        np.array([a["gamma_50_100"]["abs_G_MS"] - b["gamma_50_100"]["abs_G_MS"] for a, b in zip(rev_dn, base)]),
        np.array([a["gamma_50_100"]["abs_G_SM"] - b["gamma_50_100"]["abs_G_SM"] for a, b in zip(rev_dn, base)]),
        np.array([a["gamma_50_100"]["DAI_G"] - b["gamma_50_100"]["DAI_G"] for a, b in zip(rev_dn, base)]),
    )
    dec_max = float(max(max(d["gamma_50_100"]["abs_G_MS"], d["gamma_50_100"]["abs_G_SM"]) for d in decoupled))
    ok = (
        cls_ff["classification"] == "STAGE1_FF_ENHANCEMENT_SUPPORTED"
        and cls_rev["classification"] == "STAGE1_DAI_VIA_REVERSE_SUPPRESSION_NOT_FF_ENHANCEMENT"
        and dec_max < 0.005
    )
    return {
        "ff_enhanced_case": cls_ff,
        "rev_suppressed_only_case": cls_rev,
        "decoupled_max_abs_G": dec_max,
        "ok": ok,
    }


def run_tag(arm: str, seed: int, duration_s: float) -> str:
    t_tok = f"T{int(round(duration_s))}" if abs(duration_s - round(duration_s)) < 1e-9 else f"T{duration_s:.1f}"
    return f"cl1_t3_s1_{arm}_s{seed}_{t_tok}"


def _validate_run_artifacts(tag: str, out_dir: Path, expected_arm: str, expected_seed: int, expected_T_s: float) -> dict:
    rec = json.loads((out_dir / f"{tag}.json").read_text(encoding="utf-8"))
    if rec.get("arm") != expected_arm or rec.get("seed") != expected_seed:
        raise RuntimeError(f"{tag}: arm/seed mismatch")
    if abs(float(rec.get("T_s", -1.0)) - expected_T_s) > 1e-9:
        raise RuntimeError(f"{tag}: T_s mismatch")

    exp_steps = int(round(expected_T_s * 1000.0 / DT_MS))
    with np.load(out_dir / f"{tag}.npz") as z:
        for k in ("counts", "block_keys", "v_s_mean_mV", "v_d_mean_mV", "g_mean_nS", "gv_mean", "i_syn_sum_pA", "i_ax_raw_sum_pA", "i_ax_active_sum_pA", "i_ax_solved_sum_pA"):
            if k not in z.files:
                raise RuntimeError(f"{tag}: missing {k}")
            if k != "block_keys" and not np.isfinite(z[k]).all():
                raise RuntimeError(f"{tag}: non-finite in {k}")
        if z["counts"].shape != (exp_steps, 9) or z["g_mean_nS"].shape != (exp_steps, 3, 6):
            raise RuntimeError(f"{tag}: shape mismatch")
        keys = [str(k) for k in z["block_keys"]]
        counts = z["counts"]
        vs = z["v_s_mean_mV"]
        vd = z["v_d_mean_mV"]
        iax_solved = z["i_ax_solved_sum_pA"]

    discard_s = 0.2 if expected_T_s < 4.0 else 2.0
    i0 = int(round(discard_s * 1000.0 / DT_MS))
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

    return {
        "tag": tag,
        "arm": expected_arm,
        "seed": expected_seed,
        "a_tone_pA": rec["probe"]["a_tone_pA"],
        "rates_e_hz": rates_e,
        "v_s_mean_mV": vs_m,
        "v_d_mean_mV": vd_m,
        "max_abs_iax_solved_sum_pA": float(np.max(np.abs(iax_solved))),
        "mem": rec["mem"],
        "wall_s": rec["wall_s"],
    }


def run_single(arm: str, seed: int, duration_s: float, a_tone_pA: float, out_dir: Path) -> dict:
    spec = STAGE1_ARMS[arm]
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = run_tag(arm, seed, duration_s)

    sizes, rho, p_inter, depth = cs.layout(LAYOUT_D0)
    mods = cs.variant(LAYOUT_D0)[1]
    tau_sst_e = cs.sst_taus(LAYOUT_D0, sizes)
    names = list(sizes)

    t0 = time.time()
    p_local = cs.local_p(LAYOUT_D0, sizes)
    tdrive = cs.drive_entries(LAYOUT_D0, sizes)
    model, rows = cs.construct(
        seed, sizes, p_inter, p_local,
        tau_sst_e_ms=tau_sst_e, k_scale=mods.get("k", 1.0), triple_drive=tdrive,
    )
    ecomp, ecomp_meta = build_stage1_edge_compartment(model, rows, arm)
    t_construct = time.time() - t0

    jf_sha = subprocess.run(["git", "-C", str(CANONICAL_JAXFNE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    drive = c0.drive_spec(0.07, seed)
    sim = jtfne.Simulation(
        duration_ms=duration_s * 1000.0,
        dt_ms=DT_MS,
        poisson_drive=drive,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list", edge_delivery="event"),
    )
    kargs = ca.adex_kernel_args(model, DT_MS, dtype="float32")
    ext_kw = ca.adex_external_drive_kwargs(model, sim)
    i_ext_const = kargs.pop("I_ext_pA", None)
    for k in ("edge0_pre", "edge0_post", "edge0_weight_nS", "edge0_receptor", "intra_step_rounds"):
        kargs.pop(k, None)

    sl = cs.block_slices(sizes)
    n_tot = len(rows)
    a_eff = float(a_tone_pA) if spec["perturbed"] else 0.0
    u_m, u_s, probe_meta = build_orthogonal_multisine(sim.n_steps, DT_MS, seed, a_eff)

    if i_ext_const is None and a_eff == 0.0:
        i_ext_s = None
    else:
        i_ext_s = np.zeros((sim.n_steps, n_tot), dtype=np.float32)
        if i_ext_const is not None:
            i_ext_s += np.asarray(i_ext_const, dtype=np.float32)[None, :]
        if a_eff != 0.0:
            i_ext_s[:, sl[("M", "E")]] += u_m[:, None].astype(np.float32)
            i_ext_s[:, sl[("S", "E")]] += u_s[:, None].astype(np.float32)

    is_e = np.array([r["cell_type"] == "E" for r in rows], dtype=bool)
    alpha_arr = np.where(is_e, ALPHA_SOMA_E, 1.0).astype(np.float32)
    gc_arr = np.where(is_e, float(spec["gc_nS"]), 0.0).astype(np.float32)

    keys = [(m, t) for m in names for t in cs.POPS]
    g_masks = np.zeros((3, n_tot), dtype=bool)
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
        edge_compartment=ecomp,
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
        pick = np.sort(rng.choice(idx, size=min(RASTER_N[k[1]], idx.size), replace=False))
        st_idx, cell = np.nonzero(spikes[:, pick])
        raster[f"{k[0]}_{k[1]}_t"] = st_idx.astype(np.int32)
        raster[f"{k[0]}_{k[1]}_c"] = cell.astype(np.int16)

    np.savez_compressed(
        out_dir / f"{tag}.npz",
        counts=counts,
        block_keys=np.array([f"{m}_{t}" for m, t in keys]),
        v_s_mean_mV=vs_m,
        v_d_mean_mV=vd_m,
        g_mean_nS=g_mean,
        gv_mean=gv_mean,
        i_syn_sum_pA=i_syn,
        i_ax_raw_sum_pA=iax_raw,
        i_ax_active_sum_pA=iax_act,
        i_ax_solved_sum_pA=iax_sol,
        u_m_pA=u_m.astype(np.float32),
        u_s_pA=u_s.astype(np.float32),
        **raster,
    )

    st = model.static["adex"]
    rec = {
        "experiment": "H_CL1_T3 Stage 1 Qualification",
        "arm": arm,
        "arm_spec": spec,
        "layout": LAYOUT_D0,
        "seed": seed,
        "T_s": duration_s,
        "dt_ms": DT_MS,
        "g_c_nS": float(spec["gc_nS"]),
        "alpha_soma_e": ALPHA_SOMA_E,
        "ext_comp": EXT_COMP,
        "sizes": sizes,
        "edge_compartment_meta": ecomp_meta,
        "probe": probe_meta,
        "receptors": list(st["receptor_names"]),
        "g_reversal_mV": list(st["receptor_reversal_mV"]),
        "mem": read_proc_mem_mb(),
        "wall_s": {"construct": round(t_construct, 3), "simulate": round(t_sim, 3), "total": round(time.time() - t0, 3)},
        "jaxfne_head_sha": jf_sha,
        "jaxfne_code_sha": PHASE_B_CODE_SHA,
        "edge_delivery": "event",
        "jax_devices": [str(x) for x in jax.devices()],
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    summary = _validate_run_artifacts(tag, out_dir, arm, seed, duration_s)
    print(json.dumps(summary), flush=True)
    return summary


def _launch_subprocess_run(arm: str, seed: int, duration_s: float, a_tone_pA: float, out_dir: Path, force: bool = False) -> dict:
    tag = run_tag(arm, seed, duration_s)
    npz_p = out_dir / f"{tag}.npz"
    json_p = out_dir / f"{tag}.json"
    if (not force) and npz_p.is_file() and json_p.is_file():
        res = _validate_run_artifacts(tag, out_dir, arm, seed, duration_s)
        res["skipped"] = True
        return res

    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "JAXFNE_SITE": str(CANONICAL_JAXFNE),
        "JAX_PLATFORMS": "cpu",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    cmd = [
        PY_058, "-u", str(Path(__file__).resolve()),
        "--mode", "run", "--arm", arm, "--seed", str(seed),
        "--duration-s", str(duration_s), "--a-tone", str(a_tone_pA), "--out-dir", str(out_dir),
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


def _load_or_build_kernels(smoke_dir: Path) -> tuple[dict, float, dict, float]:
    """Load or build deterministic Hagen 9-ch Tier 2 and 12-ch Stage 1 kernels."""
    cache_p = smoke_dir / "hagen_kernels_cache.npz"
    if cache_p.is_file():
        with np.load(cache_p) as z:
            k9 = {
                "distal_apical": {
                    "unipolar_inf": z["k9_unipolar_inf"],
                    "ref_guide_tube_200um": z["k9_ref_guide_tube_200um"],
                }
            }
            k12 = {
                "unipolar_inf": z["k12_unipolar_inf"],
                "ref_guide_tube_200um": z["k12_ref_guide_tube_200um"],
            }
            return k9, float(z["kirch9"]), k12, float(z["kirch12"])
    kernels_9, kirch9 = t2r.build_tier2_kernels()
    kernels_12, kirch12 = _build_stage1_12ch_kernels()
    smoke_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_p,
        k9_unipolar_inf=kernels_9["distal_apical"]["unipolar_inf"],
        k9_ref_guide_tube_200um=kernels_9["distal_apical"]["ref_guide_tube_200um"],
        k12_unipolar_inf=kernels_12["unipolar_inf"],
        k12_ref_guide_tube_200um=kernels_12["ref_guide_tube_200um"],
        kirch9=np.array(kirch9, dtype=np.float64),
        kirch12=np.array(kirch12, dtype=np.float64),
    )
    return kernels_9, kirch9, kernels_12, kirch12


def _build_stage1_12ch_kernels() -> tuple[dict[str, np.ndarray], float]:
    """Build 12-channel compartment-matched Hagen H_psi: (S,M,D) x (AMPA_soma, AMPA_dend, GABA_PV, GABA_SST)."""
    cells = {
        mod: n0c.hc.hagen2016_cell(n0r.POP_BY_MODULE[mod], n0q.TARGET_BOUNDS_HAGEN_1750, merge=1)
        for mod in MODULES
    }
    max_kirch = 0.0
    ch_map: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for mod in MODULES:
        rad = n0r.RADII_EPH1[mod]
        cell = cells[mod]
        for label, fn in (
            ("AMPA_soma", lambda c: n0c.targeting_weights(c, "somatic")),
            ("AMPA_dend", lambda c: n0q._hagen_synapse_weights(c, n0r.POP_BY_MODULE[mod], "AMPA")),
            ("GABA_PV", lambda c: n0q._hagen_synapse_weights(c, n0r.POP_BY_MODULE[mod], "GABA_PV")),
            ("GABA_SST", lambda c: n0c.targeting_weights(c, "distal_apical")),
        ):
            w_t = fn(cell)
            ku, kgt, _, ke = n0c._solve_cell_transfer(cell, w_t, 150.0, rad)
            max_kirch = max(max_kirch, ke)
            ch_map[(mod, label)] = (ku, kgt)
    if max_kirch >= 1e-12:
        raise RuntimeError(f"Kirchhoff violation in 12-ch Stage 1 kernels: {max_kirch:.3e}")

    out: dict[str, np.ndarray] = {}
    ch_order_12 = [(m, lbl) for m in MODULES for lbl in ("AMPA_soma", "AMPA_dend", "GABA_PV", "GABA_SST")]
    for ri, ref_name in enumerate(cl1.CL1_FIXED_REFERENCES):
        k_arr = np.zeros((21, FREQS.size, 12), dtype=np.complex128)
        for ci, (mod, lbl) in enumerate(ch_order_12):
            k_arr[:, :, ci] = ch_map[(mod, lbl)][ri]
        out[ref_name] = k_arr
    return out, max_kirch


def _analyze_smoke_arm(arm: str, smoke_dir: Path, kernels_9: dict, kernels_12: dict, discard_s: float = 0.2) -> dict:
    tag = run_tag(arm, 1, 1.0)
    rec = json.loads((smoke_dir / f"{tag}.json").read_text(encoding="utf-8"))
    with np.load(smoke_dir / f"{tag}.npz") as z:
        counts = z["counts"]
        keys = [str(k) for k in z["block_keys"]]
        vs = z["v_s_mean_mV"]
        vd = z["v_d_mean_mV"]
        g_m = z["g_mean_nS"]
        gv_m = z["gv_mean"]
        i_syn = z["i_syn_sum_pA"]
        iax_raw = z["i_ax_raw_sum_pA"]
        iax_sol = z["i_ax_solved_sum_pA"]
        u_m = z["u_m_pA"]
        u_s = z["u_s_pA"]

    i0 = int(round(discard_s * 1000.0 / DT_MS))
    n_post_1ms = (counts.shape[0] - i0) // 10
    dur_s = n_post_1ms * 1e-3

    # 1 ms binned population firing rates (Hz) and probe waveforms
    rates_1ms = {}
    rates_mean_hz = {}
    for m in MODULES:
        for p in POPS:
            n_pop = int(rec["sizes"][m][p])
            c_sub = counts[i0:, keys.index(f"{m}_{p}")].reshape(n_post_1ms, 10).sum(axis=1)
            r_ts = c_sub.astype(np.float64) / (float(n_pop) * 1e-3)
            rates_1ms[f"{m}_{p}"] = r_ts
            rates_mean_hz[f"{m}_{p}"] = float(c_sub.sum() / (float(n_pop) * dur_s))

    u_m_1ms = u_m[i0:].reshape(n_post_1ms, 10).mean(axis=1).astype(np.float64)
    u_s_1ms = u_s[i0:].reshape(n_post_1ms, 10).mean(axis=1).astype(np.float64)
    transfer = estimate_directional_transfer(rates_1ms["M_E"], rates_1ms["S_E"], u_m_1ms, u_s_1ms)

    # Realized charge & -Cov(g, V) per compartment channel (0:ampa_s, 1:pv_s, 2:sst_s, 3:ampa_d, 4:pv_d, 5:sst_d)
    rev_6 = [float(x) for x in rec["g_reversal_mV"]] * 2
    ch_names = ("AMPA_soma", "GABA_PV_soma", "GABA_SST_soma", "AMPA_dend", "GABA_PV_dend", "GABA_SST_dend")
    comp_flag = (0, 0, 0, 1, 1, 1)
    max_cov_err = 0.0
    cov_summary = {}
    for mi, m in enumerate(MODULES):
        n_e = float(rec["sizes"][m]["E"])
        vs_p = vs[i0:, mi].astype(np.float64)
        vd_p = vd[i0:, mi].astype(np.float64)
        cov_summary[m] = {}
        for ci, cname in enumerate(ch_names):
            g_ts = g_m[i0:, mi, ci].astype(np.float64)
            gv_ts = gv_m[i0:, mi, ci].astype(np.float64)
            i_ts = i_syn[i0:, mi, ci].astype(np.float64)
            v_ts = vd_p if comp_flag[ci] == 1 else vs_p
            gb = float(np.mean(g_ts))
            vb = float(np.mean(v_ts))
            cov_gv = float(np.mean(gv_ts)) - gb * vb
            i_cell = float(np.mean(i_ts)) / n_e
            i_decomp = gb * (rev_6[ci] - vb) - cov_gv
            err = abs(i_cell - i_decomp) / max(abs(i_cell), 1.0)
            max_cov_err = max(max_cov_err, err)
            cov_summary[m][cname] = {
                "g_mean_nS": gb,
                "i_syn_per_cell_pA": i_cell,
                "cov_contrib_pA": -cov_gv,
            }

    # Dual-reference forward LFP (9-ch locked Tier 2 H_psi + 12-ch compartment-matched H_psi)
    # 9-ch order: (S,AMPA), (S,PV), (S,SST), (M,AMPA), (M,PV), (M,SST), (D,AMPA), (D,PV), (D,SST)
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

    def _score_lfp(i_arr: np.ndarray, k_map: dict[str, np.ndarray]) -> dict:
        lfp_discard = 0.0 if (i_arr.shape[0] - i0) < 10000 else discard_s
        i_1ms = rws.bin_1ms_post_discard(i_arr, DT_MS, lfp_discard)
        _, f_r = rws.dpss_rfft(i_1ms)
        f_s = f_r[:, :, 1:151, :]
        s_real = np.einsum("wkfi,wkfj->wfij", f_s, f_s.conj()) / float(f_s.shape[1])
        out_r = {}
        if s_real.shape[0] >= 4:
            for ref_name in cl1.CL1_FIXED_REFERENCES:
                sc_f = n0r.score_forward_power(s_real, k_map[ref_name])
                out_r[ref_name] = {k: float(sc_f[k]) for k in ("r_ab", "r_gm", "r_proto", "mid_gamma")}
            return out_r

        # W < 4 (1.0 s smoke): compute r_ab, r_gm, r_proto, mid_gamma without LOO/split-halves
        b_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
        b_gm = (FREQS >= 50.0) & (FREQS <= 150.0)
        channels_grid = n0r.mf.CHANNELS
        proto_target = sc.PROTO
        tgt_ab = proto_target[:, b_ab].mean(axis=1)
        tgt_gm = proto_target[:, b_gm].mean(axis=1)
        mid_sel = (channels_grid >= -0.2) & (channels_grid <= 0.0)
        s_mean = s_real.mean(axis=0)
        for ref_name in cl1.CL1_FIXED_REFERENCES:
            k_ref = k_map[ref_name]
            p_full = np.einsum("dfo,fop,dfp->df", k_ref, s_mean, k_ref.conj()).real
            r_full = p_full / np.maximum(p_full.max(axis=0, keepdims=True), 1e-30)
            out_r[ref_name] = {
                "r_ab": float(n0r.sim.pearson(r_full[:, b_ab].mean(axis=1), tgt_ab)),
                "r_gm": float(n0r.sim.pearson(r_full[:, b_gm].mean(axis=1), tgt_gm)),
                "r_proto": float(n0r._r_over_bins_target(r_full, proto_target)),
                "mid_gamma": float(r_full[np.ix_(mid_sel, b_gm)].mean()),
            }
        return out_r

    return {
        "arm": arm,
        "seed": 1,
        "T_s": 1.0,
        "a_tone_pA": rec["probe"]["a_tone_pA"],
        "edge_compartment_meta": rec["edge_compartment_meta"],
        "rates_hz": rates_mean_hz,
        "v_s_mean_mV": {m: float(np.mean(vs[i0:, mi])) for mi, m in enumerate(MODULES)},
        "v_d_mean_mV": {m: float(np.mean(vd[i0:, mi])) for mi, m in enumerate(MODULES)},
        "iax_solved_rms_pA": {m: float(np.sqrt(np.mean(iax_sol[i0:, mi] ** 2))) for mi, m in enumerate(MODULES)},
        "iax_raw_rms_pA": {m: float(np.sqrt(np.mean(iax_raw[i0:, mi] ** 2))) for mi, m in enumerate(MODULES)},
        "max_abs_iax_solved_sum_pA": float(np.max(np.abs(iax_sol))),
        "cov_identity_max_rel_err": max_cov_err,
        "cov_S_AMPA": {"soma": cov_summary["S"]["AMPA_soma"], "dend": cov_summary["S"]["AMPA_dend"]},
        "transfer": transfer,
        "lfp_9ch_tier2": _score_lfp(i_9, kernels_9),
        "lfp_12ch_comp": _score_lfp(i_12, kernels_12),
        "mem": rec["mem"],
        "wall_s": rec["wall_s"],
    }


def _box(ax, x: float, y: float, w: float, h: float, text: str, fc: str, ec: str = "#222222", fs: float = 7.6, lw: float = 1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=fs, color="#111111")


def _arrow(ax, x0: float, y0: float, x1: float, y1: float, label: str = "", color: str = "#222222", lx: float = 0.0, ly: float = 0.0, fs: float = 7.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=color, lw=1.3))
    if label:
        ax.text(
            (x0 + x1) / 2.0 + lx, (y0 + y1) / 2.0 + ly, label,
            ha="center", va="center", fontsize=fs, color=color, zorder=10,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92),
        )


def generate_v0_schematic(a_tone_pA: float = 5.0, out_path: Path = VIZ_DIR / "jaxfne_network_hspice.png") -> Path:
    """V0 construction schematic for H_CL1_T3 Stage 1 (no simulation)."""
    sizes, rho, _, depth = cs.layout(LAYOUT_D0)
    p_local = cs.local_p(LAYOUT_D0, sizes)
    mods = cs.variant(LAYOUT_D0)[1]
    model, _ = cs.construct(1, sizes, None, p_local, tau_sst_e_ms=cs.sst_taus(LAYOUT_D0, sizes), k_scale=mods.get("k", 1.0))
    edges = cs.edge_table(model)
    n_tot = sum(sum(sizes[m].values()) for m in MODULES)

    fig = plt.figure(figsize=(14.2, 8.0), dpi=180)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.4, 0.95], hspace=0.16)
    ax = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])
    ax.set_xlim(-0.015, 1.015)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.23, 0.06), 0.50, 0.86, boxstyle="round,pad=0.012", fc="#fafafa", ec="#555555", lw=1.4, ls="--"))
    ax.text(
        0.48, 0.968,
        f"H_CL1_T3 Stage 1 Column (N={n_tot:,}, JaxFNE 3153d973, E=2-comp g_c=20 nS alpha=0.5, PV/SOM=1-comp)",
        ha="center", va="center", fontsize=8.6, fontweight="bold",
    )

    _box(
        ax, 0.01, 0.31, 0.175, 0.38,
        f"x: External Inputs\n560 x 4 Hz (ext_comp=0)\nOrthogonal Multisine\n(T_p=0.4 s, df=2.5 Hz,\nA_tone={a_tone_pA:g} pA):\n"
        f"u_M(t) -> M_E soma\nu_S(t) -> S_E soma\nMatched across arms",
        fc="#eef5ff", ec="#1f4e79", fs=7.2,
    )
    _box(
        ax, 0.27, 0.71, 0.42, 0.17,
        f"Layer S (depth={depth['S']}, rho={rho['S']}, p_loc={p_local['S']:.4f})\n"
        f"E(2comp)={sizes['S']['E']:,}, PV={sizes['S']['PV']:,}, SOM={sizes['S']['SOM']:,}",
        fc="#eef6ff", ec="#1565c0", fs=7.5, lw=1.5,
    )
    _box(
        ax, 0.27, 0.41, 0.42, 0.17,
        f"Layer M (depth={depth['M']}, rho={rho['M']}, p_loc={p_local['M']:.4f})\n"
        f"E(2comp)={sizes['M']['E']:,}, PV={sizes['M']['PV']:,}, SOM={sizes['M']['SOM']:,}  [FF Source]",
        fc="#f5f5f5", ec="#555555", fs=7.5,
    )
    _box(
        ax, 0.27, 0.11, 0.42, 0.17,
        f"Layer D (depth={depth['D']}, rho={rho['D']}, p_loc={p_local['D']:.4f})\n"
        f"E(2comp)={sizes['D']['E']:,}, PV={sizes['D']['PV']:,}, SOM={sizes['D']['SOM']:,}",
        fc="#fdeeee", ec="#c62828", fs=7.5, lw=1.5,
    )

    _box(
        ax, 0.77, 0.67, 0.215, 0.22,
        "y1: Directional Transfer\n|G_{M->S}(f)| & |G_{S->M}(f)|\nDAI_{M->S} (50-100 Hz)\nHolm m=2 primary",
        fc="#f1f8e9", ec="#33691e", fs=7.3,
    )
    _box(
        ax, 0.77, 0.39, 0.215, 0.22,
        "y2: Compartment State\nV_s, V_d, I_ax_solved\nAMPA soma vs dend g\n-Cov(g, V) & I_syn",
        fc="#f1f8e9", ec="#558b2f", fs=7.3,
    )
    _box(
        ax, 0.77, 0.11, 0.215, 0.22,
        "y3: Dual-Ref Forward LFP\nref_guide_tube_200um\nunipolar_inf\n(9-ch Tier2 & 12-ch comp)",
        fc="#f1f8e9", ec="#689f38", fs=7.3,
    )

    _arrow(ax, 0.185, 0.56, 0.27, 0.79, "(+) ext + u_S", color="#1f4e79", lx=-0.005, ly=0.04)
    _arrow(ax, 0.185, 0.50, 0.27, 0.50, "(+) ext + u_M", color="#1f4e79", ly=0.03)
    _arrow(ax, 0.185, 0.44, 0.27, 0.20, "(+) ext", color="#1f4e79", lx=-0.005, ly=-0.04)

    ms_e = edges["x_M_S_e_e"] + edges["x_M_S_e_pv"] + edges["x_M_S_e_som"]
    sm_e = edges["x_S_M_e_e"] + edges["x_S_M_e_pv"] + edges["x_S_M_e_som"]
    md_e = edges["x_M_D_e_e"] + edges["x_M_D_e_pv"] + edges["x_M_D_e_som"]
    dm_e = edges["x_D_M_e_e"] + edges["x_D_M_e_pv"] + edges["x_D_M_e_som"]
    _arrow(ax, 0.39, 0.58, 0.39, 0.71, f"FF M->S (+): {ms_e:,}", color="#2e7d32", lx=-0.065)
    _arrow(ax, 0.57, 0.71, 0.57, 0.58, f"FB S->M (+): {sm_e:,}", color="#1565c0", lx=0.065)
    _arrow(ax, 0.39, 0.41, 0.39, 0.28, f"FF M->D (+): {md_e:,}", color="#2e7d32", lx=-0.065)
    _arrow(ax, 0.57, 0.28, 0.57, 0.41, f"FB D->M (+): {dm_e:,}", color="#1565c0", lx=0.065)
    _arrow(ax, 0.69, 0.79, 0.77, 0.78, "r_M, r_S", color="#33691e", ly=0.03)
    _arrow(ax, 0.69, 0.50, 0.77, 0.50, "V_s, V_d, g", color="#558b2f", ly=0.03)
    _arrow(ax, 0.69, 0.20, 0.77, 0.22, "I_syn -> LFP", color="#689f38", ly=0.03)

    ax_tbl.axis("off")
    rows_tbl = [
        ["Arm", "FF Routing (M->S, M->D)", "FB/Return (S->M, D->M)", "g_c (E) & Role"],
        ["A0_B0_C0", "Dendrite (1) [baseline]", "Dendrite (1)", "20 nS | Stage 1 baseline (8 paired seeds)"],
        ["A1_B0_C0", "Soma (0) [intervention]", "Dendrite (1)", "20 nS | Stage 1 Factor A somatic FF"],
        ["CTRL_GC0", "Dendrite (1)", "Dendrite (1)", "0 nS | Decoupled negative control"],
        ["CTRL_SWAP", "Dendrite (1)", "Soma (0) [swapped]", "20 nS | Swapped-routing control"],
    ]
    tbl = ax_tbl.table(cellText=rows_tbl, cellLoc="left", loc="center", colWidths=[0.14, 0.25, 0.23, 0.38])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.2)
    tbl.scale(1.0, 1.32)
    for c_idx in range(4):
        tbl[(0, c_idx)].set_facecolor("#e8eef5")
        tbl[(0, c_idx)].set_text_props(weight="bold")

    overlaps = cl1f.check_text_overlaps(fig)
    if overlaps:
        raise RuntimeError(f"V0 text overlaps detected: {overlaps}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_v1_raster(smoke_dir: Path = OUT_SMOKE, out_path: Path = VIZ_DIR / "raster_initial_1000ms.png") -> Path:
    """V1 initial 1000 ms raster + S_E V_s/V_d traces across perturbed Stage 1 qualification arms."""
    arms = ("A0_B0_C0", "A1_B0_C0", "CTRL_GC0", "CTRL_SWAP")
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 6.8), gridspec_kw={"height_ratios": [2.6, 1.1]}, sharex="col", constrained_layout=True)
    for col, arm in enumerate(arms):
        tag = run_tag(arm, 1, 1.0)
        rec = json.loads((smoke_dir / f"{tag}.json").read_text(encoding="utf-8"))
        with np.load(smoke_dir / f"{tag}.npz") as z:
            arr = {k: z[k] for k in z.files}
        t2r._draw_raster(axes[0, col], rec, arr, 0.0, 1000.0)
        axes[0, col].set_title(STAGE1_ARMS[arm]["label"], fontsize=8.4, fontweight="bold")
        t_ms = np.arange(arr["v_s_mean_mV"].shape[0]) * float(rec["dt_ms"])
        axes[1, col].plot(t_ms, arr["v_s_mean_mV"][:, 0], lw=0.85, color="#1565c0", label="S_E V_s")
        axes[1, col].plot(t_ms, arr["v_d_mean_mV"][:, 0], lw=0.85, color="#d81b60", alpha=0.85, label="S_E V_d")
        axes[1, col].axhline(V_REF_MV, color="#444444", ls="--", lw=0.7)
        axes[1, col].set_ylim(-76.0, -54.0)
        axes[1, col].set_yticks([-75, -70, -65, -60, -55])
        axes[1, col].set_xlabel("Time (ms)", fontsize=8.0)
        axes[1, col].grid(alpha=0.25)
    axes[1, 0].set_ylabel("S_E Mean V (mV)", fontsize=8.0)
    for p in POPS:
        axes[0, 0].scatter([], [], marker="|", color=TYPE_COLOR[p], label=p)
    axes[0, 0].legend(fontsize=7.2, frameon=True, loc="upper right")
    axes[1, 0].legend(fontsize=7.0, frameon=True, loc="lower right")
    fig.suptitle("H_CL1_T3 Stage 1 V1 Initial 1000 ms Rasters & S_E Somatic/Dendritic Voltages (seed 1)", fontsize=10.2, fontweight="bold")
    overlaps = cl1f.check_text_overlaps(fig)
    if overlaps:
        raise RuntimeError(f"V1 text overlaps detected: {overlaps}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def run_smoke_and_calibrate(smoke_dir: Path = OUT_SMOKE) -> dict:
    """Calibrate A_tone (5 pA baseline, adjust only if SNR < 3 or rate distortion >= 5%), run 5 arms."""
    kernels_9, kirch9, kernels_12, kirch12 = _load_or_build_kernels(smoke_dir)

    _launch_subprocess_run("A0_UNPERT", 1, 1.0, 0.0, smoke_dir)
    unp = _analyze_smoke_arm("A0_UNPERT", smoke_dir, {"unipolar_inf": kernels_9["distal_apical"]["unipolar_inf"], "ref_guide_tube_200um": kernels_9["distal_apical"]["ref_guide_tube_200um"]}, kernels_12)

    a_tone = 5.0
    for candidate in (5.0, 10.0, 15.0, 20.0):
        _launch_subprocess_run("A0_B0_C0", 1, 1.0, candidate, smoke_dir, force=(candidate != 5.0))
        a0 = _analyze_smoke_arm("A0_B0_C0", smoke_dir, {"unipolar_inf": kernels_9["distal_apical"]["unipolar_inf"], "ref_guide_tube_200um": kernels_9["distal_apical"]["ref_guide_tube_200um"]}, kernels_12)
        rel_dist = max(abs(a0["rates_hz"][f"{m}_E"] - unp["rates_hz"][f"{m}_E"]) / unp["rates_hz"][f"{m}_E"] for m in MODULES)
        min_snr = min(a0["transfer"]["gamma_50_100"]["self_snr_M"], a0["transfer"]["gamma_50_100"]["self_snr_S"])
        a_tone = candidate
        if rel_dist >= 0.05 and candidate == 5.0:
            a_tone = 2.5
            _launch_subprocess_run("A0_B0_C0", 1, 1.0, a_tone, smoke_dir, force=True)
            break
        if min_snr >= 3.0 or rel_dist >= 0.02:
            break

    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [
            ex.submit(_launch_subprocess_run, arm, 1, 1.0, a_tone, smoke_dir, True)
            for arm in ("A1_B0_C0", "CTRL_GC0", "CTRL_SWAP")
        ]
        for fut in as_completed(futs):
            fut.result()

    v0_p = generate_v0_schematic(a_tone_pA=a_tone)
    v1_p = generate_v1_raster(smoke_dir)
    return analyze_qual(smoke_dir=smoke_dir, v0_path=v0_p, v1_path=v1_p, kernels_9=kernels_9, kirch9=kirch9, kernels_12=kernels_12, kirch12=kirch12)


def analyze_qual(
    smoke_dir: Path = OUT_SMOKE,
    v0_path: Path = VIZ_DIR / "jaxfne_network_hspice.png",
    v1_path: Path = VIZ_DIR / "raster_initial_1000ms.png",
    kernels_9: dict | None = None,
    kirch9: float | None = None,
    kernels_12: dict | None = None,
    kirch12: float | None = None,
) -> dict:
    parity = audit_canonical_phase_b_pin()
    synth = verify_transfer_estimator_synthetic()
    if kernels_9 is None or kernels_12 is None:
        kernels_9, kirch9, kernels_12, kirch12 = _load_or_build_kernels(smoke_dir)
    k9_d = {"unipolar_inf": kernels_9["distal_apical"]["unipolar_inf"], "ref_guide_tube_200um": kernels_9["distal_apical"]["ref_guide_tube_200um"]}

    smoke_arms = {}
    for arm in ("A0_UNPERT", "A0_B0_C0", "A1_B0_C0", "CTRL_GC0", "CTRL_SWAP"):
        smoke_arms[arm] = _analyze_smoke_arm(arm, smoke_dir, k9_d, kernels_12)

    unp = smoke_arms["A0_UNPERT"]
    a0 = smoke_arms["A0_B0_C0"]
    a1 = smoke_arms["A1_B0_C0"]
    gc0 = smoke_arms["CTRL_GC0"]

    rel_rate_dist = {
        m: abs(a0["rates_hz"][f"{m}_E"] - unp["rates_hz"][f"{m}_E"]) / unp["rates_hz"][f"{m}_E"]
        for m in MODULES
    }
    max_rate_dist = max(rel_rate_dist.values())
    min_self_snr_gm = min(a0["transfer"]["gamma_50_100"]["self_snr_M"], a0["transfer"]["gamma_50_100"]["self_snr_S"])

    # Probe bitwise match across perturbed arms
    with np.load(smoke_dir / f"{run_tag('A0_B0_C0', 1, 1.0)}.npz") as z0, \
         np.load(smoke_dir / f"{run_tag('A1_B0_C0', 1, 1.0)}.npz") as z1, \
         np.load(smoke_dir / f"{run_tag('CTRL_GC0', 1, 1.0)}.npz") as zg, \
         np.load(smoke_dir / f"{run_tag('CTRL_SWAP', 1, 1.0)}.npz") as zs:
        probe_match_err = float(max(
            np.max(np.abs(z0["u_m_pA"] - z1["u_m_pA"])),
            np.max(np.abs(z0["u_s_pA"] - z1["u_s_pA"])),
            np.max(np.abs(z0["u_m_pA"] - zg["u_m_pA"])),
            np.max(np.abs(z0["u_m_pA"] - zs["u_m_pA"])),
        ))

    # Resource cost projection for 16 x 8 s Stage 1
    max_vmhwm_1s = max(v["mem"]["vmhwm_mb"] for v in smoke_arms.values())
    mean_sim_1s = float(np.mean([v["wall_s"]["simulate"] for v in smoke_arms.values()]))
    mean_con_1s = float(np.mean([v["wall_s"]["construct"] for v in smoke_arms.values()]))
    # I_ext_s_pA grows from 80000*12000*4B (~0.58 GB at 1s) to ~3.84 GB at 8s; ~6.5 GB/worker -> 4 workers safe on 184 GB RAM
    proj_per_run_s = round(mean_con_1s + 8.0 * mean_sim_1s, 1)
    proj_16_4w_min = round((16.0 / 4.0) * proj_per_run_s / 60.0, 1)

    max_cov_err = max(v["cov_identity_max_rel_err"] for v in smoke_arms.values())
    gates = {
        "canonical_phase_b_pin_ok": parity["ok"],
        "synthetic_estimator_ok": synth["ok"],
        "probe_non_distortion_lt_5pct": bool(max_rate_dist < 0.05),
        "probe_self_snr_ge_3": bool(min_self_snr_gm >= 3.0),
        "probe_matched_across_arms": bool(probe_match_err == 0.0),
        "ctrl_gc0_zero_iax_solved": bool(gc0["max_abs_iax_solved_sum_pA"] == 0.0),
        "a1_soma_ampa_increased": bool(a1["cov_S_AMPA"]["soma"]["g_mean_nS"] > a0["cov_S_AMPA"]["soma"]["g_mean_nS"]),
        "cov_identity_ok": bool(max_cov_err < 1e-4),
        "kirchhoff_ok": bool(kirch9 < 1e-12 and kirch12 < 1e-12),
        "v0_v1_exist": bool(v0_path.is_file() and v1_path.is_file()),
    }
    gates["all_ok"] = bool(all(gates.values()))

    doc = {
        "schema": "jomission.cl1_t3_stage1_qual.v1",
        "status": "PRE_EXECUTION_QUALIFICATION_COMPLETE_AWAITING_AUTHORIZATION",
        "stage1_scope": {
            "n_runs": 16,
            "arms": ["A0_B0_C0", "A1_B0_C0"],
            "n_paired_seeds": 8,
            "seeds": list(range(1, 9)),
            "T_s": 8.0,
            "discard_s": 2.0,
            "dt_ms": DT_MS,
            "tests_routing_x_sst_interaction": False,
            "routing_x_sst_note": "Stage 1 tests Factor A (FF routing) only at baseline SST (B0, C0); routing x SST interaction is reserved for conditional Stage 2.",
        },
        "canonical_jaxfne_pin": parity,
        "synthetic_estimator_verification": synth,
        "probe_qualification": {
            "a_tone_pA": a0["a_tone_pA"],
            "T_period_s": T_PERIOD_S,
            "df_hz": DF_HZ,
            "F_M_ab_hz": list(F_M_AB),
            "F_M_gm_hz": list(F_M_GM),
            "F_S_ab_hz": list(F_S_AB),
            "F_S_gm_hz": list(F_S_GM),
            "relative_rate_distortion_vs_unpert": rel_rate_dist,
            "max_relative_rate_distortion": max_rate_dist,
            "min_self_snr_gamma": min_self_snr_gm,
            "probe_matched_max_diff_pA": probe_match_err,
        },
        "smoke_1s_seed1": smoke_arms,
        "resource_cost_projection_16x8s": {
            "observed_1s_mean_construct_s": round(mean_con_1s, 3),
            "observed_1s_mean_simulate_s": round(mean_sim_1s, 3),
            "observed_1s_max_vmhwm_mb": max_vmhwm_1s,
            "projected_8s_per_run_s": proj_per_run_s,
            "projected_8s_i_ext_array_gb": round(80000 * 14251 * 4 / (1024 ** 3), 2),
            "recommended_parallel_workers": 4,
            "projected_16_runs_wall_min_at_4_workers": proj_16_4w_min,
        },
        "visualization": {
            "V0": str(v0_path.relative_to(ROOT)),
            "V1": str(v1_path.relative_to(ROOT)),
            "V2": "pending_authorized_stage1_execution",
            "V3": "pending_authorized_stage1_execution",
        },
        "gates": gates,
    }
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps({"written": str(SUMMARY_OUT), "gates": gates}, indent=1), flush=True)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("parity", "v0", "run", "smoke", "analyze"), required=True)
    ap.add_argument("--arm", choices=tuple(STAGE1_ARMS), default="A0_B0_C0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--duration-s", type=float, default=1.0)
    ap.add_argument("--a-tone", type=float, default=5.0)
    ap.add_argument("--out-dir", type=Path, default=OUT_SMOKE)
    args = ap.parse_args()

    if args.mode == "parity":
        res = audit_canonical_phase_b_pin()
        print(json.dumps(res, indent=1))
        if not res["ok"]:
            sys.exit(1)
    elif args.mode == "v0":
        p = generate_v0_schematic(a_tone_pA=args.a_tone)
        print(json.dumps({"v0": str(p)}))
    elif args.mode == "run":
        run_single(args.arm, args.seed, args.duration_s, args.a_tone, args.out_dir)
    elif args.mode == "smoke":
        doc = run_smoke_and_calibrate(args.out_dir)
        if not doc["gates"]["all_ok"]:
            sys.exit(1)
    elif args.mode == "analyze":
        doc = analyze_qual(args.out_dir)
        if not doc["gates"]["all_ok"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
