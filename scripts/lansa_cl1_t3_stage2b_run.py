#!/usr/bin/env python3
"""H_CL1_T3 Stage 2B: 2x2 (Factor A: FF Routing x Factor B: FB Routing at baseline C0).

Nomenclature mapping:
  B_dend (fb_comp=1): FB rules x_S_M_e_* and x_D_M_e_* target dendrite (reused sealed Stage 1 B0 runs).
  B_soma (fb_comp=0): FB rules flipped to soma (new Stage 2B control runs: A0_Bsoma_C0, A1_Bsoma_C0).

Modes:
  --mode run      Execute one B_soma simulation (--arm A0_Bsoma_C0|A1_Bsoma_C0 --seed N --duration-s T --out-dir DIR).
  --mode qual     Verify JaxFNE emitter pin, run 1.0 s smoke + synthetic dipole controls, generate V0/V1 -> stage2b_qual_summary.json.
  --mode wave     Execute 16 new 8.0 s B_soma runs (A0_Bsoma_C0, A1_Bsoma_C0 x s1..s8).
  --mode analyze  Analyze 32 runs (16 reused Stage 1 B_dend + 16 Stage 2B B_soma) -> stage2b_summary.json.
  --mode viz      Generate V2 (raster_final.png), fig1, fig2, and V3 (atlas/index.html).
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
from matplotlib.patches import FancyBboxPatch  # noqa: E402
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
import lansa_nulls_rws_scan as rws  # noqa: E402

jax = s1q.jax
jtfne, ca, ea2 = s1q.jtfne, s1q.ca, s1q.ea2
c0 = s1q.c0
cs = s1q.cs

OUT_QUAL = ROOT / "outputs" / "lansa_cl1_t3_stage2b" / "qual"
OUT_PROD = ROOT / "outputs" / "lansa_cl1_t3_stage2b" / "prod"
VIZ_DIR = ROOT / "results" / "viz" / "lansa_cl1_tier3_stage2b"
QUAL_OUT = ROOT / "results" / "lansa_nulls" / "cl1_tier3_stage2b_qual" / "stage2b_qual_summary.json"
SUMMARY_OUT = ROOT / "results" / "lansa_nulls" / "cl1_tier3_stage2b" / "stage2b_summary.json"

BSOMA_ARMS = {
    "A0_Bsoma_C0": {"ff_comp": 1, "fb_comp": 0, "stage1_bdend": "A0_B0_C0", "label": "A0_Bsoma (FF->dend, FB->soma)"},
    "A1_Bsoma_C0": {"ff_comp": 0, "fb_comp": 0, "stage1_bdend": "A1_B0_C0", "label": "A1_Bsoma (FF->soma, FB->soma)"},
}
SEEDS = tuple(range(1, 9))
T_PROD_S = 8.0
DISCARD_S = 2.0
A_TONE_PA = 2.5
EMITTER_PIN_FILES = ("jaxfne/emitters_adex2comp.py", "jaxfne/emitters_adex.py", "jaxfne/_construct_adex.py")


def run_tag_s2b(arm: str, seed: int, duration_s: float) -> str:
    t_tok = f"T{int(round(duration_s))}" if abs(duration_s - round(duration_s)) < 1e-9 else f"T{duration_s:.1f}"
    return f"cl1_t3_s2b_{arm}_s{seed}_{t_tok}"


def audit_canonical_emitter_pin() -> dict:
    """Verify execution-path JaxFNE files (emitters_adex2comp, emitters_adex, _construct_adex) match 3153d973."""
    head_sha = subprocess.run(
        ["git", "-C", str(CANONICAL_JAXFNE), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    is_anc = subprocess.run(
        ["git", "-C", str(CANONICAL_JAXFNE), "merge-base", "--is-ancestor", s1q.PHASE_B_CODE_SHA, "HEAD"],
        capture_output=True, text=True,
    ).returncode == 0
    em_diff = subprocess.run(
        ["git", "-C", str(CANONICAL_JAXFNE), "diff", "--stat", f"{s1q.PHASE_B_CODE_SHA}..HEAD", "--", *EMITTER_PIN_FILES],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {
        "canonical_jaxfne_emitter_code_sha": s1q.PHASE_B_CODE_SHA,
        "canonical_jaxfne_head_sha": head_sha,
        "code_sha_is_ancestor_of_head": bool(is_anc),
        "emitter_pin_files": list(EMITTER_PIN_FILES),
        "emitter_kernel_diff_since_3153d973": em_diff,
        "ok": bool(is_anc and em_diff == ""),
    }


def build_stage2b_edge_compartment(model, arm: str) -> tuple[np.ndarray, dict]:
    """Construct per-edge compartment array (0=soma, 1=dendrite) for Stage 2B B_soma arms."""
    if arm not in BSOMA_ARMS:
        raise ValueError(f"Unknown Stage 2B B_soma arm {arm!r}")
    st = model.static["adex"]
    rnames = [r[0] for r in st["rules"]]
    rid = np.asarray(st["rule_id"], dtype=np.int64)
    rec = np.asarray(st["receptor"], dtype=np.int64)
    rec_names = tuple(st["receptor_names"])
    base_comp = np.array([1 if rn == "ampa" or rn.startswith("gaba_sst") else 0 for rn in rec_names], dtype=np.int64)
    ecomp = base_comp[rec].copy()

    spec = BSOMA_ARMS[arm]
    flipped_rules: dict[str, int] = {}
    if spec["ff_comp"] == 0:
        for rname in s1q.FF_RULES:
            if rname in rnames:
                mask = rid == rnames.index(rname)
                ecomp[mask] = 0
                flipped_rules[rname] = int(np.sum(mask))
    if spec["fb_comp"] == 0:
        for rname in s1q.FB_RULES:
            if rname in rnames:
                mask = rid == rnames.index(rname)
                ecomp[mask] = 0
                flipped_rules[rname] = int(np.sum(mask))

    meta = {
        "arm": arm,
        "ff_comp": spec["ff_comp"],
        "fb_comp": spec["fb_comp"],
        "receptor_names": list(rec_names),
        "n_edges": int(ecomp.size),
        "n_soma_edges": int(np.sum(ecomp == 0)),
        "n_dend_edges": int(np.sum(ecomp == 1)),
        "flipped_rules_edge_counts": flipped_rules,
        "n_flipped_total": int(sum(flipped_rules.values())),
        "n_flipped_E_target": int(sum(v for k, v in flipped_rules.items() if k.endswith("_e_e"))),
    }
    return ecomp, meta


def estimate_fb_dipole_phase(iax_m_1ms: np.ndarray, r_s_1ms: np.ndarray, u_s_1ms: np.ndarray) -> dict:
    """Compute complex instrumental T_{Iax,M <- r_S}(f) and direct H_{Iax,M <- u_S}(f) at S_E-driven bins."""
    step_ep = int(round(s1q.T_PERIOD_S * 1000.0))
    n_ep = int(iax_m_1ms.size // step_ep)
    if n_ep < 1 or n_ep * step_ep != iax_m_1ms.size:
        raise ValueError(f"Expected integer multiple of {step_ep} 1ms bins, got {iax_m_1ms.size}")

    Im = np.fft.rfft(iax_m_1ms.reshape(n_ep, step_ep), axis=1)
    Rs = np.fft.rfft(r_s_1ms.reshape(n_ep, step_ep), axis=1)
    Us = np.fft.rfft(u_s_1ms.reshape(n_ep, step_ep), axis=1)

    def _band(freqs: tuple[float, ...]) -> dict:
        idx = np.array([int(round(f / s1q.DF_HZ)) for f in freqs], dtype=np.int64)
        su = np.mean(np.abs(Us[:, idx]) ** 2, axis=0)
        num = np.mean(Im[:, idx] * np.conj(Us[:, idx]), axis=0)
        den = np.mean(Rs[:, idx] * np.conj(Us[:, idx]), axis=0)
        t_inst = num / np.where(np.abs(den) > 1e-18, den, 1e-18 + 0j)
        h_dir = num / np.where(su > 1e-18, su, 1e-18)
        return {
            "freqs_hz": list(freqs),
            "T_real": np.real(t_inst).tolist(),
            "T_imag": np.imag(t_inst).tolist(),
            "H_real": np.real(h_dir).tolist(),
            "H_imag": np.imag(h_dir).tolist(),
        }

    return {
        "n_epochs": n_ep,
        "alpha_beta_10_30": _band(s1q.F_S_AB),
        "gamma_50_100": _band(s1q.F_S_GM),
    }


def compare_dipole_phase(spec_dend: dict, spec_soma: dict, key: str = "T") -> dict:
    """Compare complex dipole transfer between paired B_dend and B_soma runs."""
    td = np.asarray(spec_dend[f"{key}_real"], dtype=np.float64) + 1j * np.asarray(spec_dend[f"{key}_imag"], dtype=np.float64)
    ts = np.asarray(spec_soma[f"{key}_real"], dtype=np.float64) + 1j * np.asarray(spec_soma[f"{key}_imag"], dtype=np.float64)
    inner = np.sum(td * np.conj(ts))
    denom = float(np.sqrt(np.sum(np.abs(td) ** 2) * np.sum(np.abs(ts) ** 2)))
    cos_dphi = float(np.real(inner) / max(denom, 1e-30))
    dphi_deg = float(np.angle(inner, deg=True))
    return {"cos_dphi": cos_dphi, "dphi_deg": dphi_deg, "abs_T_dend_rms": float(np.sqrt(np.mean(np.abs(td) ** 2))), "abs_T_soma_rms": float(np.sqrt(np.mean(np.abs(ts) ** 2)))}


def verify_dipole_phase_estimator_synthetic() -> dict:
    """Known positive (180 deg inverted) and negative (0 deg in-phase) synthetic controls for T_{Iax,M <- r_S}."""
    n_steps_1ms = 6000
    t_s = np.arange(n_steps_1ms, dtype=np.float64) * 1e-3
    rng = np.random.default_rng(2026)
    u_s = np.zeros(n_steps_1ms, dtype=np.float64)
    for idx, f_hz in enumerate(s1q.F_S_AB + s1q.F_S_GM):
        phi = -np.pi * idx * (idx + 1) / float(len(s1q.F_S_AB) + len(s1q.F_S_GM))
        u_s += 2.5 * np.cos(2.0 * np.pi * f_hz * t_s + phi)
    r_s = 1.0 + 0.12 * u_s + 0.05 * rng.standard_normal(n_steps_1ms)
    iax_pos = +1500.0 * r_s + 50.0 * rng.standard_normal(n_steps_1ms)
    iax_inv = -1500.0 * r_s + 50.0 * rng.standard_normal(n_steps_1ms)
    iax_pos2 = +1500.0 * r_s + 50.0 * rng.standard_normal(n_steps_1ms)

    est_d = estimate_fb_dipole_phase(iax_inv, r_s, u_s)
    est_s = estimate_fb_dipole_phase(iax_pos, r_s, u_s)
    est_s2 = estimate_fb_dipole_phase(iax_pos2, r_s, u_s)

    c_flip = compare_dipole_phase(est_d["alpha_beta_10_30"], est_s["alpha_beta_10_30"])
    c_same = compare_dipole_phase(est_s["alpha_beta_10_30"], est_s2["alpha_beta_10_30"])
    ok = bool(c_flip["cos_dphi"] < -0.95 and abs(c_flip["dphi_deg"]) > 165.0 and c_same["cos_dphi"] > 0.95 and abs(c_same["dphi_deg"]) < 15.0)
    if not ok:
        raise AssertionError(f"Synthetic dipole check failed: flip={c_flip}, same={c_same}")
    return {"inverted_180_ctrl": c_flip, "inphase_0_ctrl": c_same, "ok": ok}


def _validate_s2b_artifacts(tag: str, out_dir: Path, expected_arm: str, expected_seed: int, expected_T_s: float) -> dict:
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

    return {
        "tag": tag, "arm": expected_arm, "seed": expected_seed,
        "rates_e_hz": rates_e, "m_e_g_ampa_soma_nS": float(np.mean(g_m[i0:, 1, 0])),
        "v_s_mean_mV": vs_m, "v_d_mean_mV": vd_m, "mem": rec["mem"], "wall_s": rec["wall_s"],
    }


def run_single_bsoma(arm: str, seed: int, duration_s: float, out_dir: Path) -> dict:
    """Execute one B_soma run (identical to Stage 1 except FB rules flipped to soma=0)."""
    if arm not in BSOMA_ARMS:
        raise ValueError(f"Unknown Stage 2B B_soma arm {arm!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = run_tag_s2b(arm, seed, duration_s)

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
    ecomp, ecomp_meta = build_stage2b_edge_compartment(model, arm)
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
        "experiment": "H_CL1_T3 Stage 2B (Factor A x Factor B)",
        "arm": arm, "arm_spec": BSOMA_ARMS[arm],
        "layout": s1q.LAYOUT_D0, "seed": seed, "T_s": duration_s, "dt_ms": s1q.DT_MS,
        "g_c_nS": s1q.GC_PHYS_NS, "alpha_soma_e": s1q.ALPHA_SOMA_E,
        "ext_comp": s1q.EXT_COMP, "sizes": sizes, "edge_compartment_meta": ecomp_meta,
        "probe": probe_meta, "receptors": list(st["receptor_names"]),
        "g_reversal_mV": list(st["receptor_reversal_mV"]),
        "mem": s1q.read_proc_mem_mb(),
        "wall_s": {"construct": round(t_construct, 3), "simulate": round(t_sim, 3), "total": round(time.time() - t0, 3)},
        "jaxfne_head_sha": jf_sha, "jaxfne_code_sha": s1q.PHASE_B_CODE_SHA,
        "edge_delivery": "event", "jax_devices": [str(x) for x in jax.devices()],
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    summary = _validate_s2b_artifacts(tag, out_dir, arm, seed, duration_s)
    print(json.dumps(summary), flush=True)
    return summary


def _launch_bsoma_subprocess(arm: str, seed: int, duration_s: float, out_dir: Path) -> dict:
    tag = run_tag_s2b(arm, seed, duration_s)
    npz_p, json_p = out_dir / f"{tag}.npz", out_dir / f"{tag}.json"
    if npz_p.is_file() and json_p.is_file():
        res = _validate_s2b_artifacts(tag, out_dir, arm, seed, duration_s)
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
        "--duration-s", str(duration_s), "--out-dir", str(out_dir),
    ]
    log_p = out_dir / f"{tag}.log"
    with log_p.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0 or not (npz_p.is_file() and json_p.is_file()):
        tail = log_p.read_text(encoding="utf-8", errors="ignore")[-800:]
        raise RuntimeError(f"Subprocess {tag} failed (rc={proc.returncode}):\n{tail}")
    res = _validate_s2b_artifacts(tag, out_dir, arm, seed, duration_s)
    res["skipped"] = False
    return res


def _generate_v0_s2b() -> Path:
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
    ax.text(0.48, 0.968, f"H_CL1_T3 Stage 2B 2x2 Column (N={n_tot:,}, JaxFNE 3153d973, Factor A x Factor B at C0)", ha="center", va="center", fontsize=8.6, fontweight="bold")
    s1q._box(ax, 0.01, 0.30, 0.175, 0.40, "x: External Inputs\n560 x 4 Hz (ext_comp=0)\nOrthogonal Multisine\n(A_tone=2.5 pA): u_M, u_S\nFactor C fixed at C0\n(+0 pA on S_SOM)", fc="#eef5ff", ec="#1f4e79", fs=7.2)
    s1q._box(ax, 0.27, 0.71, 0.42, 0.17, f"Layer S (depth={depth['S']}, rho={rho['S']}, p_loc={p_local['S']:.4f})\nE(2comp)={sizes['S']['E']:,}, PV={sizes['S']['PV']:,}, SOM={sizes['S']['SOM']:,}  [FB Source]", fc="#eef6ff", ec="#1565c0", fs=7.4, lw=1.5)
    s1q._box(ax, 0.27, 0.41, 0.42, 0.17, f"Layer M (depth={depth['M']}, rho={rho['M']}, p_loc={p_local['M']:.4f})\nE(2comp)={sizes['M']['E']:,}, PV={sizes['M']['PV']:,}, SOM={sizes['M']['SOM']:,}  [FF Source / FB Target]", fc="#fff8e1", ec="#ef6c00", fs=7.4, lw=1.5)
    s1q._box(ax, 0.27, 0.11, 0.42, 0.17, f"Layer D (depth={depth['D']}, rho={rho['D']}, p_loc={p_local['D']:.4f})\nE(2comp)={sizes['D']['E']:,}, PV={sizes['D']['PV']:,}, SOM={sizes['D']['SOM']:,}  [FB Source]", fc="#fdeeee", ec="#c62828", fs=7.4, lw=1.5)
    s1q._box(ax, 0.77, 0.67, 0.215, 0.22, "y1: FB Alpha-Beta Comm.\nDelta_G_FB_ab (|G_{S->M}|)\nDelta_DAI_SM_ab (-DAI_G)\nHolm m=3 (p_holm<=0.05)", fc="#f1f8e9", ec="#33691e", fs=7.2)
    s1q._box(ax, 0.77, 0.39, 0.215, 0.22, "y2: FB Dipole Polarity\nT_{Iax,M <- r_S}(f) (10-30 Hz)\nCos_Dipole_Flip_ab (<0)\nM_E AMPA_soma/dend, V_s/V_d", fc="#f1f8e9", ec="#558b2f", fs=7.2)
    s1q._box(ax, 0.77, 0.11, 0.215, 0.22, "y3: Dual-Ref Forward LFP\nref_guide_tube_200um\nunipolar_inf\n(9-ch & 12-ch, r_ab, P_D/P_S)", fc="#f1f8e9", ec="#689f38", fs=7.2)

    s1q._arrow(ax, 0.185, 0.56, 0.27, 0.79, "(+) ext + u_S", color="#1f4e79", lx=-0.005, ly=0.04)
    s1q._arrow(ax, 0.185, 0.50, 0.27, 0.50, "(+) ext + u_M", color="#1f4e79", ly=0.03)
    s1q._arrow(ax, 0.185, 0.44, 0.27, 0.20, "(+) ext", color="#1f4e79", lx=-0.005, ly=-0.04)
    ms_e = edges["x_M_S_e_e"] + edges["x_M_S_e_pv"] + edges["x_M_S_e_som"]
    sm_e = edges["x_S_M_e_e"] + edges["x_S_M_e_pv"] + edges["x_S_M_e_som"]
    md_e = edges["x_M_D_e_e"] + edges["x_M_D_e_pv"] + edges["x_M_D_e_som"]
    dm_e = edges["x_D_M_e_e"] + edges["x_D_M_e_pv"] + edges["x_D_M_e_som"]
    s1q._arrow(ax, 0.39, 0.58, 0.39, 0.71, f"FF M->S (+): {ms_e:,}", color="#2e7d32", lx=-0.065)
    s1q._arrow(ax, 0.57, 0.71, 0.57, 0.58, f"FB S->M (+): {sm_e:,}", color="#e65100", lx=0.065)
    s1q._arrow(ax, 0.39, 0.41, 0.39, 0.28, f"FF M->D (+): {md_e:,}", color="#2e7d32", lx=-0.065)
    s1q._arrow(ax, 0.57, 0.28, 0.57, 0.41, f"FB D->M (+): {dm_e:,}", color="#e65100", lx=0.065)
    s1q._arrow(ax, 0.69, 0.79, 0.77, 0.78, "r_M, r_S", color="#33691e", ly=0.03)
    s1q._arrow(ax, 0.69, 0.50, 0.77, 0.50, "I_ax,M, I_syn", color="#558b2f", ly=0.03)
    s1q._arrow(ax, 0.69, 0.20, 0.77, 0.22, "I_syn -> LFP", color="#689f38", ly=0.03)

    ax_tbl.axis("off")
    rows_tbl = [
        ["Cell", "FF Routing (Factor A)", "FB Routing (Factor B)", "Provenance & Role"],
        ["A0_B0_C0 (B_dend)", "Dendrite (1)", "Dendrite (1)", "Reused sealed Stage 1 (8 paired seeds)"],
        ["A1_B0_C0 (B_dend)", "Soma (0)", "Dendrite (1)", "Reused sealed Stage 1 (8 paired seeds)"],
        ["A0_Bsoma_C0 (B_soma)", "Dendrite (1)", "Soma (0) [CTRL_SWAP]", "New Stage 2B B_soma control (8 paired seeds)"],
        ["A1_Bsoma_C0 (B_soma)", "Soma (0)", "Soma (0) [Both somatic]", "New Stage 2B B_soma control (8 paired seeds)"],
    ]
    tbl = ax_tbl.table(cellText=rows_tbl, cellLoc="left", loc="center", colWidths=[0.18, 0.17, 0.23, 0.42])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.2)
    tbl.scale(1.0, 1.32)
    for c_idx in range(4):
        tbl[(0, c_idx)].set_facecolor("#e8eef5")
        tbl[(0, c_idx)].set_text_props(weight="bold")
    if cl1f.check_text_overlaps(fig):
        raise RuntimeError("Stage 2B V0 text overlap")
    out_p = VIZ_DIR / "jaxfne_network_hspice.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_p


def _generate_v1_s2b() -> Path:
    panels = [
        ("A0_Bsoma_C0", OUT_QUAL, run_tag_s2b("A0_Bsoma_C0", 1, 1.0), "A0_Bsoma (FF->d, FB->s)"),
        ("A1_Bsoma_C0", OUT_QUAL, run_tag_s2b("A1_Bsoma_C0", 1, 1.0), "A1_Bsoma (FF->s, FB->s)"),
        ("A0_B0_C0", s1q.OUT_SMOKE, s1q.run_tag("A0_B0_C0", 1, 1.0), "A0_Bdend (FF->d, FB->d)"),
        ("A1_B0_C0", s1q.OUT_SMOKE, s1q.run_tag("A1_B0_C0", 1, 1.0), "A1_Bdend (FF->s, FB->d)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 6.8), gridspec_kw={"height_ratios": [2.6, 1.1]}, sharex="col", constrained_layout=True)
    for col, (_, ddir, tag, title) in enumerate(panels):
        rec = json.loads((ddir / f"{tag}.json").read_text(encoding="utf-8"))
        with np.load(ddir / f"{tag}.npz") as z:
            arr = {k: z[k] for k in z.files}
        t2r._draw_raster(axes[0, col], rec, arr, 0.0, 1000.0)
        axes[0, col].set_title(title, fontsize=8.4, fontweight="bold")
        t_ms = np.arange(arr["v_s_mean_mV"].shape[0]) * float(rec["dt_ms"])
        axes[1, col].plot(t_ms, arr["v_s_mean_mV"][:, 1], lw=0.85, color="#1565c0", label="M_E V_s")
        axes[1, col].plot(t_ms, arr["v_d_mean_mV"][:, 1], lw=0.85, color="#ef6c00", alpha=0.85, label="M_E V_d")
        axes[1, col].axhline(s1q.V_REF_MV, color="#444444", ls="--", lw=0.7)
        axes[1, col].set_ylim(-77.0, -50.0)
        axes[1, col].set_yticks([-75, -70, -65, -60, -55, -50])
        axes[1, col].set_xticks([200, 400, 600, 800, 1000])
        axes[1, col].set_xlabel("Time (ms)", fontsize=8.0)
        axes[1, col].grid(alpha=0.25)
    axes[1, 0].set_ylabel("M_E Mean V (mV)", fontsize=8.0)
    for p in s1q.POPS:
        axes[0, 0].scatter([], [], marker="|", color=s1q.TYPE_COLOR[p], label=p)
    axes[0, 0].legend(fontsize=7.2, frameon=True, loc="upper right")
    axes[1, 0].legend(fontsize=7.0, frameon=True, loc="lower right")
    fig.suptitle("H_CL1_T3 Stage 2B V1 Initial 1000 ms Rasters & M_E Voltages (seed 1)", fontsize=10.0, fontweight="bold")
    if cl1f.check_text_overlaps(fig):
        raise RuntimeError("Stage 2B V1 text overlap")
    out_p = VIZ_DIR / "raster_initial_1000ms.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def run_qual() -> dict:
    """Verify JaxFNE emitter pin, run 1.0 s B_soma smoke + synthetic dipole controls, build V0/V1."""
    pin = audit_canonical_emitter_pin()
    if not pin["ok"]:
        raise RuntimeError(f"Canonical JaxFNE emitter pin failed: {pin}")
    synth = verify_dipole_phase_estimator_synthetic()

    OUT_QUAL.mkdir(parents=True, exist_ok=True)
    smoke = {}
    max_probe_diff = 0.0
    max_cov_err = 0.0
    with np.load(s1q.OUT_SMOKE / f"{s1q.run_tag('A0_B0_C0', 1, 1.0)}.npz") as z0:
        um0, us0 = z0["u_m_pA"], z0["u_s_pA"]

    for arm in ("A0_Bsoma_C0", "A1_Bsoma_C0"):
        res = _launch_bsoma_subprocess(arm, 1, 1.0, OUT_QUAL)
        tag = run_tag_s2b(arm, 1, 1.0)
        rec = json.loads((OUT_QUAL / f"{tag}.json").read_text(encoding="utf-8"))
        with np.load(OUT_QUAL / f"{tag}.npz") as z:
            max_probe_diff = max(max_probe_diff, float(np.max(np.abs(um0 - z["u_m_pA"]))), float(np.max(np.abs(us0 - z["u_s_pA"]))))
            i0 = int(round(0.2 * 1000.0 / s1q.DT_MS))
            rev_6 = [float(x) for x in rec["g_reversal_mV"]] * 2
            for ci in range(6):
                v_ts = z["v_d_mean_mV"][i0:, 1].astype(np.float64) if ci >= 3 else z["v_s_mean_mV"][i0:, 1].astype(np.float64)
                gb = float(np.mean(z["g_mean_nS"][i0:, 1, ci]))
                vb = float(np.mean(v_ts))
                cov_gv = float(np.mean(z["gv_mean"][i0:, 1, ci])) - gb * vb
                i_cell = float(np.mean(z["i_syn_sum_pA"][i0:, 1, ci])) / float(rec["sizes"]["M"]["E"])
                err = abs(i_cell - (gb * (rev_6[ci] - vb) - cov_gv)) / max(abs(i_cell), 1.0)
                max_cov_err = max(max_cov_err, err)
            res["m_e_ampa_soma_pA_per_cell"] = float(np.mean(z["i_syn_sum_pA"][i0:, 1, 0])) / float(rec["sizes"]["M"]["E"])
        smoke[arm] = res

    v0_p = _generate_v0_s2b()
    v1_p = _generate_v1_s2b()
    gates = {
        "canonical_emitter_pin_ok": bool(pin["ok"]),
        "synthetic_dipole_phase_ok": bool(synth["ok"]),
        "probe_matched_diff_0": bool(max_probe_diff == 0.0),
        "m_e_ampa_soma_positive_both": bool(smoke["A0_Bsoma_C0"]["m_e_ampa_soma_pA_per_cell"] > 0.0 and smoke["A1_Bsoma_C0"]["m_e_ampa_soma_pA_per_cell"] > 0.0),
        "cov_identity_ok": bool(max_cov_err < 1e-4),
        "v0_v1_exist": bool(v0_p.is_file() and v1_p.is_file()),
    }
    gates["all_ok"] = bool(all(gates.values()))
    doc = {
        "schema": "jomission.cl1_t3_stage2b_qual.v1",
        "status": "PRE_EXECUTION_SEAL_CANDIDATE",
        "nomenclature_mapping": {
            "B_dend": "fb_comp=1 (Stage 1 A0_B0_C0 and A1_B0_C0, FB rules on dendrite)",
            "B_soma": "fb_comp=0 (Stage 2B A0_Bsoma_C0 and A1_Bsoma_C0, FB rules flipped to soma)",
        },
        "canonical_emitter_pin": pin,
        "synthetic_dipole_phase_check": synth,
        "smoke_1s_seed1": smoke,
        "visualization": {"V0": str(v0_p.relative_to(ROOT)), "V1": str(v1_p.relative_to(ROOT))},
        "gates": {**gates, "max_probe_diff_pA": max_probe_diff, "max_cov_identity_rel_err": max_cov_err},
    }
    QUAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    QUAL_OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps({"written": str(QUAL_OUT), "gates": doc["gates"]}, indent=1), flush=True)
    return doc


def run_wave(workers: int = 4) -> list[dict]:
    OUT_PROD.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, seed, T_PROD_S) for seed in SEEDS for arm in ("A0_Bsoma_C0", "A1_Bsoma_C0")]
    w = min(max(1, int(workers)), 4, len(jobs))
    results = []
    with ThreadPoolExecutor(max_workers=w) as ex:
        futs = {ex.submit(_launch_bsoma_subprocess, a, s, d, OUT_PROD): (a, s) for a, s, d in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            print(json.dumps(res), flush=True)
            results.append(res)
    return results


def _analyze_run_from_dir(arm: str, seed: int, out_dir: Path, tag: str, kernels_9: dict, kernels_12: dict) -> dict:
    rec = json.loads((out_dir / f"{tag}.json").read_text(encoding="utf-8"))
    if abs(float(rec["T_s"]) - T_PROD_S) > 1e-9:
        raise RuntimeError(f"{tag}: T_s mismatch")
    with np.load(out_dir / f"{tag}.npz") as z:
        counts, keys = z["counts"], [str(k) for k in z["block_keys"]]
        vs, vd, g_m, gv_m, i_syn = z["v_s_mean_mV"], z["v_d_mean_mV"], z["g_mean_nS"], z["gv_mean"], z["i_syn_sum_pA"]
        iax_sol = z["i_ax_solved_sum_pA"]
        u_m, u_s = z["u_m_pA"], z["u_s_pA"]

    i0 = int(round(DISCARD_S * 1000.0 / s1q.DT_MS))
    n_post_1ms = (counts.shape[0] - i0) // 10
    dur_s = n_post_1ms * 1e-3
    counts_1ms = counts[i0:].reshape(n_post_1ms, 10, len(keys)).sum(axis=1)
    rates_1ms = {f"{m}_{p}": counts_1ms[:, keys.index(f"{m}_{p}")].astype(np.float64) / (float(rec["sizes"][m][p]) * 1e-3) for m in s1q.MODULES for p in s1q.POPS}
    rates_mean_hz = {f"{m}_{p}": float(counts_1ms[:, keys.index(f"{m}_{p}")].sum() / (float(rec["sizes"][m][p]) * dur_s)) for m in s1q.MODULES for p in s1q.POPS}

    for u in s1q.MODULES:
        r_e = rates_mean_hz[f"{u}_E"]
        if r_e < s1q.STOP_RATE_RANGE_HZ[0] or r_e > s1q.STOP_RATE_RANGE_HZ[1]:
            raise RuntimeError(f"{tag}: stop state {u}_E={r_e:.4f} Hz")

    u_m_1ms = u_m[i0:].reshape(n_post_1ms, 10).mean(axis=1).astype(np.float64)
    u_s_1ms = u_s[i0:].reshape(n_post_1ms, 10).mean(axis=1).astype(np.float64)
    iax_m_1ms = iax_sol[i0:, 1].reshape(n_post_1ms, 10).mean(axis=1).astype(np.float64)
    transfer = s1q.estimate_directional_transfer(rates_1ms["M_E"], rates_1ms["S_E"], u_m_1ms, u_s_1ms)
    dipole_tf = estimate_fb_dipole_phase(iax_m_1ms, rates_1ms["S_E"], u_s_1ms)

    rev_6 = [float(x) for x in rec["g_reversal_mV"]] * 2
    ch_names = ("AMPA_soma", "GABA_PV_soma", "GABA_SST_soma", "AMPA_dend", "GABA_PV_dend", "GABA_SST_dend")
    comp_flag = (0, 0, 0, 1, 1, 1)
    max_cov_err = 0.0
    cov_m = {}
    for ci, cname in enumerate(ch_names):
        g_ts = g_m[i0:, 1, ci].astype(np.float64)
        gv_ts = gv_m[i0:, 1, ci].astype(np.float64)
        i_ts = i_syn[i0:, 1, ci].astype(np.float64)
        v_ts = vd[i0:, 1].astype(np.float64) if comp_flag[ci] == 1 else vs[i0:, 1].astype(np.float64)
        gb, vb = float(np.mean(g_ts)), float(np.mean(v_ts))
        cov_gv = float(np.mean(gv_ts)) - gb * vb
        i_cell = float(np.mean(i_ts)) / float(rec["sizes"]["M"]["E"])
        err = abs(i_cell - (gb * (rev_6[ci] - vb) - cov_gv)) / max(abs(i_cell), 1.0)
        max_cov_err = max(max_cov_err, err)
        cov_m[cname] = {"g_mean_nS": gb, "i_syn_per_cell_pA": i_cell, "cov_contrib_pA": -cov_gv}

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
    b_ab = (s1q.FREQS >= 10.0) & (s1q.FREQS <= 30.0)
    b_gm = (s1q.FREQS >= 50.0) & (s1q.FREQS <= 150.0)
    tgt_ab, tgt_gm = n0r.sc.PROTO[:, b_ab].mean(axis=1), n0r.sc.PROTO[:, b_gm].mean(axis=1)
    ch_deep = n0r.mf.CHANNELS < -0.2
    ch_sup = n0r.mf.CHANNELS > 0.0

    lfps = {}
    for lbl, arr, kmap in (("9ch", i_9, kernels_9), ("12ch", i_12, kernels_12)):
        i_1ms = s1r.rws.bin_1ms_post_discard(arr, s1q.DT_MS, DISCARD_S)
        _, f_r = s1r.rws.dpss_rfft(i_1ms)
        f_s = f_r[:, :, 1:151, :]
        s_real = np.einsum("wkfi,wkfj->wfij", f_s, f_s.conj()) / float(f_s.shape[1])
        res_r = {}
        for rn in cl1.CL1_FIXED_REFERENCES:
            kr = kmap[rn]
            if lbl == "9ch":
                sc_f = n0r.score_forward_power(s_real, kr)
                max_decomp_err = max(max_decomp_err, float(sc_f["decomp_rel_err"]))
                p_full = np.einsum("cfi,wfij,cfj->wcf", kr, s_real, kr.conj()).real.mean(axis=0)
                p_d = float(np.mean(p_full[np.ix_(ch_deep, b_ab)]))
                p_s = float(np.mean(p_full[np.ix_(ch_sup, b_ab)]))
                res_r[rn] = {"r_ab": sc_f["r_ab"], "r_gm": sc_f["r_gm"], "P_D_over_P_S_ab": p_d / max(p_s, 1e-30)}
            else:
                p_full = np.einsum("cfi,wfij,cfj->wcf", kr, s_real, kr.conj()).real.mean(axis=0)
                r_full = p_full / np.maximum(p_full.max(axis=0, keepdims=True), 1e-30)
                p_d = float(np.mean(p_full[np.ix_(ch_deep, b_ab)]))
                p_s = float(np.mean(p_full[np.ix_(ch_sup, b_ab)]))
                res_r[rn] = {
                    "r_ab": float(n0r.sim.pearson(r_full[:, b_ab].mean(axis=1), tgt_ab)),
                    "r_gm": float(n0r.sim.pearson(r_full[:, b_gm].mean(axis=1), tgt_gm)),
                    "P_D_over_P_S_ab": p_d / max(p_s, 1e-30),
                }
        lfps[lbl] = res_r

    return {
        "arm": arm, "seed": seed, "jaxfne_head_sha": rec["jaxfne_head_sha"],
        "rates_hz": rates_mean_hz,
        "v_s_mean_mV": {m: float(np.mean(vs[i0:, mi])) for mi, m in enumerate(s1q.MODULES)},
        "v_d_mean_mV": {m: float(np.mean(vd[i0:, mi])) for mi, m in enumerate(s1q.MODULES)},
        "iax_solved_rms_pA": {m: float(np.sqrt(np.mean(iax_sol[i0:, mi] ** 2))) for mi, m in enumerate(s1q.MODULES)},
        "cov_identity_max_rel_err": max_cov_err, "max_decomp_rel_err": max_decomp_err,
        "cov_M": cov_m, "transfer": transfer, "dipole_tf": dipole_tf,
        "lfp_9ch_tier2": lfps["9ch"], "lfp_12ch_comp": lfps["12ch"],
        "mem": rec["mem"], "wall_s": rec["wall_s"], "u_m_pA": u_m, "u_s_pA": u_s,
    }


def classify_stage2b_outcome(
    a0_bd_g: np.ndarray, a1_bd_g: np.ndarray, a0_bs_g: np.ndarray, a1_bs_g: np.ndarray,
    a0_bd_dsm: np.ndarray, a1_bd_dsm: np.ndarray, a0_bs_dsm: np.ndarray, a1_bs_dsm: np.ndarray,
    a0_cos_ab: np.ndarray, a1_cos_ab: np.ndarray,
    m_ampa_soma_a0_diff: np.ndarray, m_ampa_soma_a1_diff: np.ndarray,
    *, stop_triggered: bool = False, alpha: float = 0.05,
) -> dict:
    """Deterministic 2x2 Stage 2B outcome classifier (m=3 Holm-Bonferroni)."""
    delta_g_fb = 0.5 * ((a0_bd_g - a0_bs_g) + (a1_bd_g - a1_bs_g))
    delta_dai_sm = 0.5 * ((a0_bd_dsm - a0_bs_dsm) + (a1_bd_dsm - a1_bs_dsm))
    cos_flip = 0.5 * (a0_cos_ab + a1_cos_ab)

    st_g = cl1._paired_contrast_stats(delta_g_fb)
    st_dai = cl1._paired_contrast_stats(delta_dai_sm)
    st_cos = cl1._paired_contrast_stats(cos_flip)
    holm_p = n0r.holm_bonferroni([st_g["p_perm_exact"], st_dai["p_perm_exact"], st_cos["p_perm_exact"]])

    st_m0 = cl1._paired_contrast_stats(m_ampa_soma_a0_diff)
    st_m1 = cl1._paired_contrast_stats(m_ampa_soma_a1_diff)
    m_ok = bool(st_m0["mean"] > 0.0 and st_m0["p_perm_exact"] <= alpha and st_m1["mean"] > 0.0 and st_m1["p_perm_exact"] <= alpha)

    if stop_triggered or (not m_ok):
        label = "STAGE2B_STOP_STATE_TRIGGERED"
    else:
        g_sig = bool(st_g["mean"] < 0.0 and holm_p[0] <= alpha)
        dai_sig = bool(st_dai["mean"] < 0.0 and holm_p[1] <= alpha)
        cos_sig = bool(st_cos["mean"] < 0.0 and holm_p[2] <= alpha)
        if g_sig and dai_sig and cos_sig:
            label = "STAGE2B_FB_ATTENUATION_AND_DIPOLE_FLIP_SUPPORTED"
        elif g_sig and dai_sig:
            label = "STAGE2B_FB_ATTENUATION_NO_DIPOLE_FLIP"
        elif (not g_sig) and (not dai_sig) and cos_sig:
            label = "STAGE2B_DIPOLE_FLIP_ONLY"
        elif g_sig != dai_sig:
            label = "STAGE2B_PARTIAL_FB_EFFECT"
        else:
            label = "STAGE2B_FB_ROUTING_NULL"

    return {
        "classification": label,
        "m_soma_ampa_ok": m_ok,
        "primary_holm": {
            "Delta_G_FB_ab": {**st_g, "p_holm": holm_p[0]},
            "Delta_DAI_SM_ab": {**st_dai, "p_holm": holm_p[1]},
            "Cos_Dipole_Flip_ab": {**st_cos, "p_holm": holm_p[2]},
        },
        "m_soma_ampa_check": {"A0_Bsoma_minus_Bdend": st_m0, "A1_Bsoma_minus_Bdend": st_m1},
    }


def analyze_stage2b() -> dict:
    pin = audit_canonical_emitter_pin()
    if not pin["ok"]:
        raise RuntimeError(f"Canonical JaxFNE emitter pin failed: {pin}")
    kernels_9, kirch9, kernels_12, kirch12 = s1q._load_or_build_kernels(s1q.OUT_SMOKE)
    k9_d = {"unipolar_inf": kernels_9["distal_apical"]["unipolar_inf"], "ref_guide_tube_200um": kernels_9["distal_apical"]["ref_guide_tube_200um"]}

    runs = {"A0_B0_C0": [], "A1_B0_C0": [], "A0_Bsoma_C0": [], "A1_Bsoma_C0": []}
    max_probe_diff = 0.0
    for s in SEEDS:
        r_a0_bd = _analyze_run_from_dir("A0_B0_C0", s, s1r.OUT_PROD, s1q.run_tag("A0_B0_C0", s, T_PROD_S), k9_d, kernels_12)
        r_a1_bd = _analyze_run_from_dir("A1_B0_C0", s, s1r.OUT_PROD, s1q.run_tag("A1_B0_C0", s, T_PROD_S), k9_d, kernels_12)
        r_a0_bs = _analyze_run_from_dir("A0_Bsoma_C0", s, OUT_PROD, run_tag_s2b("A0_Bsoma_C0", s, T_PROD_S), k9_d, kernels_12)
        r_a1_bs = _analyze_run_from_dir("A1_Bsoma_C0", s, OUT_PROD, run_tag_s2b("A1_Bsoma_C0", s, T_PROD_S), k9_d, kernels_12)

        um0, us0 = r_a0_bd.pop("u_m_pA"), r_a0_bd.pop("u_s_pA")
        for rx in (r_a1_bd, r_a0_bs, r_a1_bs):
            max_probe_diff = max(max_probe_diff, float(np.max(np.abs(um0 - rx.pop("u_m_pA")))), float(np.max(np.abs(us0 - rx.pop("u_s_pA")))))

        for key_band in ("alpha_beta_10_30", "gamma_50_100"):
            r_a0_bs[f"dipole_cmp_{key_band}"] = compare_dipole_phase(r_a0_bd["dipole_tf"][key_band], r_a0_bs["dipole_tf"][key_band], "T")
            r_a1_bs[f"dipole_cmp_{key_band}"] = compare_dipole_phase(r_a1_bd["dipole_tf"][key_band], r_a1_bs["dipole_tf"][key_band], "T")
            r_a0_bs[f"dipole_cmp_H_{key_band}"] = compare_dipole_phase(r_a0_bd["dipole_tf"][key_band], r_a0_bs["dipole_tf"][key_band], "H")
            r_a1_bs[f"dipole_cmp_H_{key_band}"] = compare_dipole_phase(r_a1_bd["dipole_tf"][key_band], r_a1_bs["dipole_tf"][key_band], "H")

        runs["A0_B0_C0"].append(r_a0_bd)
        runs["A1_B0_C0"].append(r_a1_bd)
        runs["A0_Bsoma_C0"].append(r_a0_bs)
        runs["A1_Bsoma_C0"].append(r_a1_bs)

    def _arr(arm: str, fn) -> np.ndarray:
        return np.array([fn(x) for x in runs[arm]], dtype=np.float64)

    a0_bd_g = _arr("A0_B0_C0", lambda x: x["transfer"]["alpha_beta_10_30"]["abs_G_SM"])
    a1_bd_g = _arr("A1_B0_C0", lambda x: x["transfer"]["alpha_beta_10_30"]["abs_G_SM"])
    a0_bs_g = _arr("A0_Bsoma_C0", lambda x: x["transfer"]["alpha_beta_10_30"]["abs_G_SM"])
    a1_bs_g = _arr("A1_Bsoma_C0", lambda x: x["transfer"]["alpha_beta_10_30"]["abs_G_SM"])

    a0_bd_dsm = _arr("A0_B0_C0", lambda x: -x["transfer"]["alpha_beta_10_30"]["DAI_G"])
    a1_bd_dsm = _arr("A1_B0_C0", lambda x: -x["transfer"]["alpha_beta_10_30"]["DAI_G"])
    a0_bs_dsm = _arr("A0_Bsoma_C0", lambda x: -x["transfer"]["alpha_beta_10_30"]["DAI_G"])
    a1_bs_dsm = _arr("A1_Bsoma_C0", lambda x: -x["transfer"]["alpha_beta_10_30"]["DAI_G"])

    a0_cos_ab = _arr("A0_Bsoma_C0", lambda x: x["dipole_cmp_alpha_beta_10_30"]["cos_dphi"])
    a1_cos_ab = _arr("A1_Bsoma_C0", lambda x: x["dipole_cmp_alpha_beta_10_30"]["cos_dphi"])
    a0_dphi_ab = _arr("A0_Bsoma_C0", lambda x: x["dipole_cmp_alpha_beta_10_30"]["dphi_deg"])
    a1_dphi_ab = _arr("A1_Bsoma_C0", lambda x: x["dipole_cmp_alpha_beta_10_30"]["dphi_deg"])

    m_soma_a0 = _arr("A0_Bsoma_C0", lambda x: x["cov_M"]["AMPA_soma"]["i_syn_per_cell_pA"]) - _arr("A0_B0_C0", lambda x: x["cov_M"]["AMPA_soma"]["i_syn_per_cell_pA"])
    m_soma_a1 = _arr("A1_Bsoma_C0", lambda x: x["cov_M"]["AMPA_soma"]["i_syn_per_cell_pA"]) - _arr("A1_B0_C0", lambda x: x["cov_M"]["AMPA_soma"]["i_syn_per_cell_pA"])

    outcome = classify_stage2b_outcome(
        a0_bd_g, a1_bd_g, a0_bs_g, a1_bs_g,
        a0_bd_dsm, a1_bd_dsm, a0_bs_dsm, a1_bs_dsm,
        a0_cos_ab, a1_cos_ab, m_soma_a0, m_soma_a1,
    )

    def _cell_and_simple(fn) -> dict:
        v0d, v1d, v0s, v1s = _arr("A0_B0_C0", fn), _arr("A1_B0_C0", fn), _arr("A0_Bsoma_C0", fn), _arr("A1_Bsoma_C0", fn)
        return {
            "A0_B0_C0": n0r.summarize_series(v0d.tolist()), "A1_B0_C0": n0r.summarize_series(v1d.tolist()),
            "A0_Bsoma_C0": n0r.summarize_series(v0s.tolist()), "A1_Bsoma_C0": n0r.summarize_series(v1s.tolist()),
            "Bdend_minus_Bsoma_in_A0": cl1._paired_contrast_stats(v0d - v0s),
            "Bdend_minus_Bsoma_in_A1": cl1._paired_contrast_stats(v1d - v1s),
            "interaction_AxB": cl1.compute_interaction_contrast(v0s, v1s, v0d, v1d)["interaction_I"],
        }

    def _circ_mean_deg(deg_arr: np.ndarray) -> float:
        rad = np.deg2rad(deg_arr)
        return float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))))

    co_reported = {
        "abs_G_SM_ab": _cell_and_simple(lambda x: x["transfer"]["alpha_beta_10_30"]["abs_G_SM"]),
        "abs_G_MS_ab": _cell_and_simple(lambda x: x["transfer"]["alpha_beta_10_30"]["abs_G_MS"]),
        "DAI_SM_ab": _cell_and_simple(lambda x: -x["transfer"]["alpha_beta_10_30"]["DAI_G"]),
        "abs_T_SM_ab": _cell_and_simple(lambda x: x["transfer"]["alpha_beta_10_30"]["abs_T_SM"]),
        "abs_T_MS_ab": _cell_and_simple(lambda x: x["transfer"]["alpha_beta_10_30"]["abs_T_MS"]),
        "abs_G_SM_gm": _cell_and_simple(lambda x: x["transfer"]["gamma_50_100"]["abs_G_SM"]),
        "abs_G_MS_gm": _cell_and_simple(lambda x: x["transfer"]["gamma_50_100"]["abs_G_MS"]),
        "DAI_G_gm": _cell_and_simple(lambda x: x["transfer"]["gamma_50_100"]["DAI_G"]),
        "M_E_hz": _cell_and_simple(lambda x: x["rates_hz"]["M_E"]),
        "S_E_hz": _cell_and_simple(lambda x: x["rates_hz"]["S_E"]),
        "D_E_hz": _cell_and_simple(lambda x: x["rates_hz"]["D_E"]),
        "M_E_Vs_mV": _cell_and_simple(lambda x: x["v_s_mean_mV"]["M"]),
        "M_E_Vd_mV": _cell_and_simple(lambda x: x["v_d_mean_mV"]["M"]),
        "M_E_AMPA_soma_pA": _cell_and_simple(lambda x: x["cov_M"]["AMPA_soma"]["i_syn_per_cell_pA"]),
        "M_E_AMPA_dend_pA": _cell_and_simple(lambda x: x["cov_M"]["AMPA_dend"]["i_syn_per_cell_pA"]),
        "dipole_phase_ab": {
            "A0_cos_dphi": cl1._paired_contrast_stats(a0_cos_ab),
            "A1_cos_dphi": cl1._paired_contrast_stats(a1_cos_ab),
            "A0_circ_mean_dphi_deg": _circ_mean_deg(a0_dphi_ab),
            "A1_circ_mean_dphi_deg": _circ_mean_deg(a1_dphi_ab),
            "A0_H_cos_dphi": cl1._paired_contrast_stats(_arr("A0_Bsoma_C0", lambda x: x["dipole_cmp_H_alpha_beta_10_30"]["cos_dphi"])),
            "A1_H_cos_dphi": cl1._paired_contrast_stats(_arr("A1_Bsoma_C0", lambda x: x["dipole_cmp_H_alpha_beta_10_30"]["cos_dphi"])),
        },
        "dipole_phase_gm": {
            "A0_cos_dphi": cl1._paired_contrast_stats(_arr("A0_Bsoma_C0", lambda x: x["dipole_cmp_gamma_50_100"]["cos_dphi"])),
            "A1_cos_dphi": cl1._paired_contrast_stats(_arr("A1_Bsoma_C0", lambda x: x["dipole_cmp_gamma_50_100"]["cos_dphi"])),
            "A0_circ_mean_dphi_deg": _circ_mean_deg(_arr("A0_Bsoma_C0", lambda x: x["dipole_cmp_gamma_50_100"]["dphi_deg"])),
            "A1_circ_mean_dphi_deg": _circ_mean_deg(_arr("A1_Bsoma_C0", lambda x: x["dipole_cmp_gamma_50_100"]["dphi_deg"])),
        },
        "lfp_12ch_comp": {
            rn: {obs: _cell_and_simple(lambda x, rn=rn, obs=obs: x["lfp_12ch_comp"][rn][obs]) for obs in ("r_ab", "r_gm", "P_D_over_P_S_ab")}
            for rn in cl1.CL1_FIXED_REFERENCES
        },
        "lfp_9ch_tier2": {
            rn: {obs: _cell_and_simple(lambda x, rn=rn, obs=obs: x["lfp_9ch_tier2"][rn][obs]) for obs in ("r_ab", "r_gm", "P_D_over_P_S_ab")}
            for rn in cl1.CL1_FIXED_REFERENCES
        },
    }

    bs_all = runs["A0_Bsoma_C0"] + runs["A1_Bsoma_C0"]
    all_runs = runs["A0_B0_C0"] + runs["A1_B0_C0"] + bs_all
    max_cov_err = max(x["cov_identity_max_rel_err"] for x in all_runs)
    max_decomp_err = max(x["max_decomp_rel_err"] for x in all_runs)
    gates = {
        "canonical_emitter_pin_ok": bool(pin["ok"]),
        "n_new_bsoma_runs_16": len(bs_all) == 16,
        "probe_matched_across_all_4_arms": bool(max_probe_diff == 0.0),
        "m_soma_ampa_ok": bool(outcome["m_soma_ampa_ok"]),
        "cov_identity_ok": bool(max_cov_err < 1e-4),
        "decomp_rel_err_ok": bool(max_decomp_err < 1e-12),
        "kirchhoff_ok": bool(kirch9 < 1e-12 and kirch12 < 1e-12),
        "no_stop_state": bool(outcome["classification"] != "STAGE2B_STOP_STATE_TRIGGERED"),
    }
    gates["all_ok"] = bool(all(gates.values()))

    doc = {
        "schema": "jomission.cl1_t3_stage2b.v1",
        "seal_doc": "docs/laminar_motif/SEAL_CL1_T3_STAGE2B_2026-12-07.md",
        "nomenclature_mapping": {
            "B_dend": "fb_comp=1 (Stage 1 A0_B0_C0 and A1_B0_C0, FB rules on dendrite)",
            "B_soma": "fb_comp=0 (Stage 2B A0_Bsoma_C0 and A1_Bsoma_C0, FB rules flipped to soma)",
        },
        "canonical_jaxfne_emitter_code_sha": s1q.PHASE_B_CODE_SHA,
        "observed_jaxfne_head_shas": {
            "B_dend_stage1": sorted({x["jaxfne_head_sha"] for x in runs["A0_B0_C0"] + runs["A1_B0_C0"]}),
            "B_soma_stage2b": sorted({x["jaxfne_head_sha"] for x in bs_all}),
        },
        "scope": {"n_new_bsoma_runs": 16, "n_reused_bdend_runs": 16, "total_2x2_runs": 32, "seeds": list(SEEDS), "factor_c_level": "C0 (+0 pA)"},
        "outcome": outcome,
        "per_seed_2x2_arrays": {
            "seeds": list(SEEDS),
            "A0_B0_C0_G_SM_ab": a0_bd_g.tolist(), "A1_B0_C0_G_SM_ab": a1_bd_g.tolist(),
            "A0_Bsoma_C0_G_SM_ab": a0_bs_g.tolist(), "A1_Bsoma_C0_G_SM_ab": a1_bs_g.tolist(),
            "A0_B0_C0_DAI_SM_ab": a0_bd_dsm.tolist(), "A1_B0_C0_DAI_SM_ab": a1_bd_dsm.tolist(),
            "A0_Bsoma_C0_DAI_SM_ab": a0_bs_dsm.tolist(), "A1_Bsoma_C0_DAI_SM_ab": a1_bs_dsm.tolist(),
            "A0_cos_dphi_ab": a0_cos_ab.tolist(), "A1_cos_dphi_ab": a1_cos_ab.tolist(),
            "A0_dphi_deg_ab": a0_dphi_ab.tolist(), "A1_dphi_deg_ab": a1_dphi_ab.tolist(),
            "M_AMPA_soma_A0_Bdend": _arr("A0_B0_C0", lambda x: x["cov_M"]["AMPA_soma"]["i_syn_per_cell_pA"]).tolist(),
            "M_AMPA_soma_A0_Bsoma": _arr("A0_Bsoma_C0", lambda x: x["cov_M"]["AMPA_soma"]["i_syn_per_cell_pA"]).tolist(),
            "M_AMPA_soma_A1_Bdend": _arr("A1_B0_C0", lambda x: x["cov_M"]["AMPA_soma"]["i_syn_per_cell_pA"]).tolist(),
            "M_AMPA_soma_A1_Bsoma": _arr("A1_Bsoma_C0", lambda x: x["cov_M"]["AMPA_soma"]["i_syn_per_cell_pA"]).tolist(),
        },
        "co_reported": co_reported,
        "resource_cost_bsoma_observed": {
            "wall_total_s": n0r.summarize_series([x["wall_s"]["total"] for x in bs_all]),
            "vmhwm_mb": n0r.summarize_series([x["mem"]["vmhwm_mb"] for x in bs_all]),
        },
        "visualization": {
            "V0": "results/viz/lansa_cl1_tier3_stage2b/jaxfne_network_hspice.png",
            "V1": "results/viz/lansa_cl1_tier3_stage2b/raster_initial_1000ms.png",
            "V2": "results/viz/lansa_cl1_tier3_stage2b/raster_final.png",
            "V3": "results/viz/lansa_cl1_tier3_stage2b/atlas/index.html",
            "fig1": "results/viz/lansa_cl1_tier3_stage2b/fig1_stage2b_fb_routing_and_dipole_phase.png",
            "fig2": "results/viz/lansa_cl1_tier3_stage2b/fig2_stage2b_m_layer_currents_and_lfp.png",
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
        ("A0_Bsoma_C0", OUT_PROD, run_tag_s2b("A0_Bsoma_C0", 1, T_PROD_S), "A0_Bsoma (s1)"),
        ("A1_Bsoma_C0", OUT_PROD, run_tag_s2b("A1_Bsoma_C0", 1, T_PROD_S), "A1_Bsoma (s1)"),
        ("A0_B0_C0", s1r.OUT_PROD, s1q.run_tag("A0_B0_C0", 1, T_PROD_S), "A0_Bdend (s1)"),
        ("A1_B0_C0", s1r.OUT_PROD, s1q.run_tag("A1_B0_C0", 1, T_PROD_S), "A1_Bdend (s1)"),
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
        axes[1, col].plot(t_ms[sel], arr["v_s_mean_mV"][sel, 1], lw=0.85, color="#1565c0", label="M_E V_s")
        axes[1, col].plot(t_ms[sel], arr["v_d_mean_mV"][sel, 1], lw=0.85, color="#ef6c00", alpha=0.85, label="M_E V_d")
        axes[1, col].axhline(s1q.V_REF_MV, color="#444444", ls="--", lw=0.7)
        axes[1, col].set_ylim(-77.0, -50.0)
        axes[1, col].set_yticks([-75, -70, -65, -60, -55, -50])
        axes[1, col].set_xticks([2200, 2400, 2600, 2800, 3000])
        axes[1, col].set_xlabel("Time (ms)", fontsize=8.0)
        axes[1, col].grid(alpha=0.25)
    axes[1, 0].set_ylabel("M_E Mean V (mV)", fontsize=8.0)
    for p in s1q.POPS:
        axes[0, 0].scatter([], [], marker="|", color=s1q.TYPE_COLOR[p], label=p)
    axes[0, 0].legend(fontsize=7.2, frameon=True, loc="upper right")
    axes[1, 0].legend(fontsize=7.0, frameon=True, loc="lower right")
    fig.suptitle("H_CL1_T3 Stage 2B V2 Steady-State Rasters & M_E Voltages (2000-3000 ms, seed 1)", fontsize=10.2, fontweight="bold")
    if cl1f.check_text_overlaps(fig):
        raise RuntimeError("Stage 2B V2 text overlap")
    v2_path = VIZ_DIR / "raster_final.png"
    fig.savefig(v2_path, dpi=200)
    plt.close(fig)

    # fig1: 2x2 FB routing & dipole phase flip
    co = summary["co_reported"]
    ph = summary["outcome"]["primary_holm"]
    ps = summary["per_seed_2x2_arrays"]
    fig1, ax1 = plt.subplots(2, 2, figsize=(13.2, 9.0), constrained_layout=True)
    fig1.set_constrained_layout_pads(w_pad=0.08, h_pad=0.08, wspace=0.08, hspace=0.08)

    g_a0 = [co["abs_G_SM_ab"]["A0_Bsoma_C0"]["mean"], co["abs_G_SM_ab"]["A0_B0_C0"]["mean"]]
    g_a1 = [co["abs_G_SM_ab"]["A1_Bsoma_C0"]["mean"], co["abs_G_SM_ab"]["A1_B0_C0"]["mean"]]
    ax1[0, 0].plot([0, 1], g_a0, "o--", color="#777777", label="A0 (FF->dend)")
    ax1[0, 0].plot([0, 1], g_a1, "o-", color="#ef6c00", label="A1 (FF->soma)")
    ax1[0, 0].set_xticks([0, 1], ["B_soma (FB->soma)", "B_dend (FB->dend)"])
    ax1[0, 0].set_xlim(-0.3, 1.3)
    ax1[0, 0].set_ylabel("|G_{S->M}| (10-30 Hz, Hz/pA)")
    ax1[0, 0].set_title(f"A: Alpha-Beta FB Gain (p_holm={ph['Delta_G_FB_ab']['p_holm']:.4f})", fontsize=8.8, fontweight="bold")
    ax1[0, 0].legend(fontsize=7.6, frameon=True, loc="upper right")
    ax1[0, 0].grid(alpha=0.25)

    d_a0 = [co["DAI_SM_ab"]["A0_Bsoma_C0"]["mean"], co["DAI_SM_ab"]["A0_B0_C0"]["mean"]]
    d_a1 = [co["DAI_SM_ab"]["A1_Bsoma_C0"]["mean"], co["DAI_SM_ab"]["A1_B0_C0"]["mean"]]
    ax1[0, 1].plot([0, 1], d_a0, "s--", color="#777777", label="A0 (FF->dend)")
    ax1[0, 1].plot([0, 1], d_a1, "s-", color="#6a1b9a", label="A1 (FF->soma)")
    ax1[0, 1].axhline(0.0, color="#444444", ls=":", lw=0.8)
    ax1[0, 1].set_xticks([0, 1], ["B_soma (FB->soma)", "B_dend (FB->dend)"])
    ax1[0, 1].set_xlim(-0.3, 1.3)
    ax1[0, 1].set_ylim(-1.05, 1.05)
    ax1[0, 1].set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax1[0, 1].set_ylabel("DAI_{S->M} (10-30 Hz)")
    ax1[0, 1].set_title(f"B: FB Directional Asymmetry (p_holm={ph['Delta_DAI_SM_ab']['p_holm']:.4f})", fontsize=8.8, fontweight="bold")
    ax1[0, 1].legend(fontsize=7.6, frameon=True, loc="upper right")
    ax1[0, 1].grid(alpha=0.25)

    ax1[1, 0].axhline(0.0, color="#444444", ls="--", lw=0.8)
    ax1[1, 0].scatter(np.zeros(8) - 0.12, ps["A0_cos_dphi_ab"], color="#1565c0", alpha=0.85, label=f"A0 (mean={np.mean(ps['A0_cos_dphi_ab']):+.3f})")
    ax1[1, 0].scatter(np.ones(8) + 0.12, ps["A1_cos_dphi_ab"], color="#c62828", alpha=0.85, label=f"A1 (mean={np.mean(ps['A1_cos_dphi_ab']):+.3f})")
    ax1[1, 0].set_xticks([0, 1], ["A0 (FF->dend)", "A1 (FF->soma)"])
    ax1[1, 0].set_xlim(-0.5, 1.5)
    ax1[1, 0].set_ylim(-1.12, 1.12)
    ax1[1, 0].set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax1[1, 0].set_ylabel("cos(Delta phi) [T_{Iax,M <- r_S}]")
    ax1[1, 0].set_title(f"C: Dipole Polarity Contrast 10-30 Hz (p_holm={ph['Cos_Dipole_Flip_ab']['p_holm']:.4f})", fontsize=8.8, fontweight="bold")
    ax1[1, 0].legend(fontsize=7.6, frameon=True, loc="lower right")
    ax1[1, 0].grid(alpha=0.25)

    gm_a0 = [co["abs_G_MS_gm"]["A0_Bsoma_C0"]["mean"], co["abs_G_MS_gm"]["A0_B0_C0"]["mean"]]
    gm_a1 = [co["abs_G_MS_gm"]["A1_Bsoma_C0"]["mean"], co["abs_G_MS_gm"]["A1_B0_C0"]["mean"]]
    ax1[1, 1].plot([0, 1], gm_a0, "^--", color="#777777", label="A0 |G_{M->S}|_gm")
    ax1[1, 1].plot([0, 1], gm_a1, "^-", color="#2e7d32", label="A1 |G_{M->S}|_gm")
    ax1[1, 1].set_xticks([0, 1], ["B_soma (FB->soma)", "B_dend (FB->dend)"])
    ax1[1, 1].set_xlim(-0.3, 1.3)
    ax1[1, 1].set_ylabel("|G_{M->S}| (50-100 Hz, Hz/pA)")
    ax1[1, 1].set_title("D: FF Gamma Transfer Cross-Check", fontsize=8.8, fontweight="bold")
    ax1[1, 1].legend(fontsize=7.6, frameon=True)
    ax1[1, 1].grid(alpha=0.25)
    fig1.canvas.draw()
    ov1 = cl1f.check_text_overlaps(fig1)
    if ov1:
        raise RuntimeError(f"Stage 2B fig1 text overlap: {ov1}")
    fig1_path = VIZ_DIR / "fig1_stage2b_fb_routing_and_dipole_phase.png"
    fig1.savefig(fig1_path, dpi=200)
    plt.close(fig1)

    # fig2: M_E currents, M_E V_s/V_d, 12-ch LFP
    fig2, ax2 = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    cells = ("A0_Bsoma_C0", "A0_B0_C0", "A1_Bsoma_C0", "A1_B0_C0")
    lbls = ["A0_Bsoma", "A0_Bdend", "A1_Bsoma", "A1_Bdend"]
    xc = np.arange(4)
    ax2[0].bar(xc - 0.18, [co["M_E_AMPA_soma_pA"][c]["mean"] for c in cells], width=0.36, color="#1565c0", label="M_E AMPA_soma")
    ax2[0].bar(xc + 0.18, [co["M_E_AMPA_dend_pA"][c]["mean"] for c in cells], width=0.36, color="#ef6c00", label="M_E AMPA_dend")
    ax2[0].set_xticks(xc, lbls, fontsize=7.8)
    ax2[0].set_ylabel("Realized Current (pA/cell)")
    ax2[0].set_title("A: M_E Realized AMPA Currents", fontsize=8.5, fontweight="bold")
    ax2[0].legend(fontsize=7.3, frameon=True)
    ax2[0].grid(alpha=0.25, axis="y")

    ax2[1].bar(xc - 0.18, [co["M_E_Vs_mV"][c]["mean"] for c in cells], width=0.36, color="#1565c0", label="M_E V_s")
    ax2[1].bar(xc + 0.18, [co["M_E_Vd_mV"][c]["mean"] for c in cells], width=0.36, color="#ef6c00", label="M_E V_d")
    ax2[1].set_ylim(-70.0, -58.0)
    ax2[1].set_xticks(xc, lbls, fontsize=7.8)
    ax2[1].set_ylabel("Mean Voltage (mV)")
    ax2[1].set_title("B: M_E Compartment Voltages", fontsize=8.5, fontweight="bold")
    ax2[1].legend(fontsize=7.3, frameon=True, loc="lower right")
    ax2[1].grid(alpha=0.25, axis="y")

    gt_ab = [co["lfp_12ch_comp"]["ref_guide_tube_200um"]["r_ab"][c]["mean"] for c in cells]
    gt_gm = [co["lfp_12ch_comp"]["ref_guide_tube_200um"]["r_gm"][c]["mean"] for c in cells]
    ax2[2].bar(xc - 0.18, gt_ab, width=0.36, color="#78909c", label="gt200 r_ab")
    ax2[2].bar(xc + 0.18, gt_gm, width=0.36, color="#6a1b9a", label="gt200 r_gm")
    ax2[2].axhline(0.0, color="#444444", lw=0.7)
    ax2[2].axhline(0.6, color="#c62828", ls="--", lw=0.8)
    ax2[2].set_ylim(-0.72, 0.80)
    ax2[2].set_xticks(xc, lbls, fontsize=7.8)
    ax2[2].set_ylabel("12-ch Forward LFP r")
    ax2[2].set_title("C: 12-ch Forward LFP (gt200)", fontsize=8.5, fontweight="bold")
    ax2[2].legend(fontsize=7.3, frameon=True, loc="upper right")
    ax2[2].grid(alpha=0.25, axis="y")
    if cl1f.check_text_overlaps(fig2):
        raise RuntimeError("Stage 2B fig2 text overlap")
    fig2_path = VIZ_DIR / "fig2_stage2b_m_layer_currents_and_lfp.png"
    fig2.savefig(fig2_path, dpi=200)
    plt.close(fig2)

    atlas_p = VIZ_DIR / "atlas" / "index.html"
    atlas_p.parent.mkdir(parents=True, exist_ok=True)
    atlas_p.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>H_CL1_T3 Stage 2B Atlas</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;max-width:1200px;color:#1a1a1a}}img{{max-width:100%;border:1px solid #ccc;margin:8px 0 20px 0}}pre{{background:#f6f8fa;padding:12px;border-radius:6px}}</style></head>
<body><h1>H_CL1_T3 Stage 2B Atlas (2x2 Factor A x Factor B at C0)</h1>
<p><strong>Outcome:</strong> {summary['outcome']['classification']}</p>
<h2>V0, V1, V2</h2><img src="../jaxfne_network_hspice.png"><img src="../raster_initial_1000ms.png"><img src="../raster_final.png">
<h2>V3 Diagnostics</h2><img src="../fig1_stage2b_fb_routing_and_dipole_phase.png"><img src="../fig2_stage2b_m_layer_currents_and_lfp.png">
<h2>Gates</h2><pre>{json.dumps(summary['gates'], indent=2)}</pre></body></html>""", encoding="utf-8")
    return {"V2": str(v2_path), "fig1": str(fig1_path), "fig2": str(fig2_path), "V3": str(atlas_p)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("run", "qual", "wave", "analyze", "viz"), required=True)
    ap.add_argument("--arm", choices=tuple(BSOMA_ARMS), default="A0_Bsoma_C0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--duration-s", type=float, default=1.0)
    ap.add_argument("--out-dir", type=Path, default=OUT_QUAL)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.mode == "run":
        run_single_bsoma(args.arm, args.seed, args.duration_s, args.out_dir)
    elif args.mode == "qual":
        doc = run_qual()
        if not doc["gates"]["all_ok"]:
            sys.exit(1)
    elif args.mode == "wave":
        run_wave(args.workers)
    elif args.mode == "analyze":
        doc = analyze_stage2b()
        if not doc["gates"]["all_ok"]:
            sys.exit(1)
    elif args.mode == "viz":
        res = generate_viz()
        print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
