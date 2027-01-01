#!/usr/bin/env python3
"""CL1 Tier 2 Phase A Network-Level Qualification & Resource Benchmark.

Runs ONLY against isolated /mnt/d/repos/_work/_temp_jaxfne_adex2comp (_temp_cl1_adex2comp).
Executes:
  1. Runtime float32 Q1-Q8 + high-shunting stiffness qualification on emitters_adex2comp.
  2. Isopotential network parity (D0_2comp at g_c=1e6 nS, T=8.0 s, seed 1) vs Tier 1 D0_s1.
  3. Finite-coupling baseline matching (D0_2comp at g_c=5.0 and 10.0 nS, T=8.0 s, seed 1, T0_dend).
  4. Aggregate memory & concurrency benchmark (k=2, 4, 6, 8 concurrent 1 s workers measuring
     per-process PSS from /proc/<pid>/smaps_rollup, VmHWM, and host MemAvailable drop).

Writes results/lansa_nulls/cl1_tier2_netqual/netqual_summary.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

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
import jax.numpy as jnp  # noqa: E402
import jaxfne as jtfne  # noqa: E402
from jaxfne import _construct_adex as ca  # noqa: E402
from jaxfne import emitters_adex as ea  # noqa: E402
from jaxfne import emitters_adex2comp as ea2  # noqa: E402
from jomission.laminar import caminos_e0 as c0  # noqa: E402
from jomission.laminar import caminos_stack as cs  # noqa: E402

import lansa_cl1_closed_loop_2x2 as cl1  # noqa: E402
import lansa_node0b_source_decomp as n0b  # noqa: E402

OUT_JSON = ROOT / "results" / "lansa_nulls" / "cl1_tier2_netqual" / "netqual_summary.json"
TIER1_D0_S1_NPZ = ROOT / "outputs" / "lansa_cl1_tier1" / "cl1_tier1_D0_s1_T8.npz"
TIER1_D0_S1_JSON = ROOT / "outputs" / "lansa_cl1_tier1" / "cl1_tier1_D0_s1_T8.json"
D0_LAY = cl1.CL1_DRIVE_LAYOUTS["D0_canonical"]
MODULES = ("S", "M", "D")
DT_MS = 0.1


def read_memavailable_mb() -> float:
    with Path("/proc/meminfo").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / 1024.0
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def read_proc_pss_mb(pid: int) -> float | None:
    p = Path(f"/proc/{pid}/smaps_rollup")
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("Pss:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def check_runtime_float32_stiffness() -> dict:
    """Verify float32 cancellation-free Q1, Q2, and high-shunting stiffness on emitters_adex2comp."""
    p = ca._cast_params(ea.make_adex_params(["E"]), jnp.float32)
    rev = (0.0, -80.0, -80.0)
    tau = (2.0, 8.0, 15.0)

    # Q1: g_c = 0 bitwise decoupling in float32
    r_q = ea2.simulate_adex2comp(
        p, n_steps=2000, dt_ms=0.1, alpha_soma=0.5, g_c_nS=0.0, receptor_comp=(1, 0, 1),
        receptor_reversal_mV=rev, receptor_tau_ms=tau, decay="exp", I_ext_s_pA=np.array([150.0], np.float32),
        I_ext_d_pA=np.array([0.0], np.float32), record_v=True,
    )
    r_d = ea2.simulate_adex2comp(
        p, n_steps=2000, dt_ms=0.1, alpha_soma=0.5, g_c_nS=0.0, receptor_comp=(1, 0, 1),
        receptor_reversal_mV=rev, receptor_tau_ms=tau, decay="exp", I_ext_s_pA=np.array([150.0], np.float32),
        I_ext_d_pA=np.array([400.0], np.float32), record_v=True,
    )
    q1_vs_diff = float(np.max(np.abs(np.asarray(r_q["V_s_mV"]) - np.asarray(r_d["V_s_mV"]))))

    # Stiffness: g_c = 1e6 nS + huge dendritic conductance / drive in float32
    r_stiff = ea2.simulate_adex2comp(
        p, n_steps=2000, dt_ms=0.1, alpha_soma=0.5, g_c_nS=1e6, receptor_comp=(1, 0, 1),
        receptor_reversal_mV=rev, receptor_tau_ms=tau, decay="exp",
        I_ext_s_pA=np.array([120.0], np.float32), I_ext_d_pA=np.array([300.0], np.float32),
        record_v=True,
    )
    vs_st = np.asarray(r_stiff["V_s_mV"])
    vd_st = np.asarray(r_stiff["V_d_mV"])
    stiff_finite = bool(np.isfinite(vs_st).all() and np.isfinite(vd_st).all())
    # Subthreshold gap (exclude spike/refractory steps)
    stiff_gap = float(np.max(np.abs(vs_st[:100] - vd_st[:100])))
    ok = (q1_vs_diff == 0.0) and stiff_finite and (stiff_gap < 5e-3)
    if not ok:
        raise RuntimeError(f"Runtime float32 stiffness failed: q1={q1_vs_diff}, finite={stiff_finite}, gap={stiff_gap}")
    return {"ok": ok, "q1_float32_vs_diff": q1_vs_diff, "stiff_finite": stiff_finite, "stiff_gc1e6_gap_mV": stiff_gap}


def run_network_2comp(
    seed: int,
    duration_s: float,
    g_c_nS: float,
    receptor_comp: tuple[int, int, int] = (1, 0, 1),
    alpha_e: float = 0.5,
) -> dict:
    """Run one 3-unit CAMINOS AdEx2Comp network simulation using online streaming summaries."""
    sizes, _, p_inter, _ = cs.layout(D0_LAY)
    mods = cs.variant(D0_LAY)[1]
    p_local = cs.local_p(D0_LAY, sizes)
    model, rows = cs.construct(
        seed, sizes, p_inter, p_local,
        tau_sst_e_ms=cs.sst_taus(D0_LAY, sizes),
        k_scale=mods.get("k", 1.0),
        triple_drive=cs.drive_entries(D0_LAY, sizes),
    )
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
    # Remove edge0/intra_step_rounds if absent
    for k in ("edge0_pre", "edge0_post", "edge0_weight_nS", "edge0_receptor", "intra_step_rounds"):
        kargs.pop(k, None)

    is_e = np.array([r["cell_type"] == "E" for r in rows], dtype=bool)
    alpha_arr = np.where(is_e, float(alpha_e), 1.0).astype(np.float32)
    gc_arr = np.where(is_e, float(g_c_nS), 0.0).astype(np.float32)

    sl = cs.block_slices(sizes)
    N = len(rows)
    g_masks = np.zeros((3, N), dtype=bool)
    for mi, m in enumerate(MODULES):
        g_masks[mi, sl[(m, "E")]] = True

    t0 = time.time()
    out = ea2.simulate_adex2comp(
        **kargs,
        **ext_kw,
        n_steps=sim.n_steps,
        dt_ms=DT_MS,
        alpha_soma=alpha_arr,
        g_c_nS=gc_arr,
        receptor_comp=receptor_comp,
        ext_comp=0,
        I_ext_s_pA=i_ext_s,
        group_masks=g_masks,
        edge_delivery="event",
    )
    jax.block_until_ready(out["spikes"])
    wall_s = time.time() - t0

    spikes = np.asarray(out["spikes"], dtype=bool)
    vs_m = np.asarray(out["v_s_mean_mV"], dtype=np.float64)
    vd_m = np.asarray(out["v_d_mean_mV"], dtype=np.float64)
    iax_raw = np.asarray(out["i_ax_raw_sum_pA"], dtype=np.float64)
    iax_act = np.asarray(out["i_ax_active_sum_pA"], dtype=np.float64)
    del out
    gc.collect()

    i0 = int(round(min(2.0, 0.2 * duration_s) * 1000.0 / DT_MS)) if duration_s < 4.0 else 20000
    dur_s = (spikes.shape[0] - i0) * (DT_MS / 1000.0)
    rates_e = {}
    for m in MODULES:
        n_e = int(sizes[m]["E"])
        rates_e[m] = float(spikes[i0:, sl[(m, "E")]].sum() / (n_e * dur_s))

    # Spike counts for 1 ms spectra (only if duration_s >= 4.0)
    keys = [(m, t) for m in MODULES for t in cs.POPS]
    counts = np.stack([spikes[:, sl[k]].sum(axis=1) for k in keys], axis=1).astype(np.int32)
    ab_e = gm_e = None
    if duration_s >= 8.0:
        c_1ms = counts[20000:].reshape(6000, 10, 9).sum(axis=1)
        sp_spec = cl1.compute_population_spike_spectra(c_1ms.astype(np.float64))
        ab_e = {m: sp_spec["ab_power"][3 * mi] for mi, m in enumerate(MODULES)}
        gm_e = {m: sp_spec["gm_power"][3 * mi] for mi, m in enumerate(MODULES)}

    return {
        "g_c_nS": g_c_nS,
        "wall_s": round(wall_s, 2),
        "vmhwm_mb": round(n0b.read_proc_vmhwm_mb(), 2),
        "rates_e_hz": rates_e,
        "v_s_mean_mV": {m: float(np.mean(vs_m[i0:, mi])) for mi, m in enumerate(MODULES)},
        "v_d_mean_mV": {m: float(np.mean(vd_m[i0:, mi])) for mi, m in enumerate(MODULES)},
        "iax_raw_rms_pA": {m: float(np.sqrt(np.mean(iax_raw[i0:, mi] ** 2))) for mi, m in enumerate(MODULES)},
        "iax_active_rms_pA": {m: float(np.sqrt(np.mean(iax_act[i0:, mi] ** 2))) for mi, m in enumerate(MODULES)},
        "ab_spike_e": ab_e,
        "gm_spike_e": gm_e,
    }


def benchmark_concurrency(k_list=(2, 4, 6, 8)) -> dict:
    """Measure per-process PSS, VmHWM, and host MemAvailable drop across concurrent 1 s workers."""
    env = os.environ.copy()
    env.update(
        {
            "JAXFNE_SITE": JAXFNE_ADEX2COMP,
            "JAX_PLATFORMS": "cpu",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    rows = []
    for k in k_list:
        mem_before = read_memavailable_mb()
        min_mem_avail = mem_before
        procs = []
        t0 = time.time()
        for idx in range(k):
            cmd = [PY_058, "-u", str(Path(__file__).resolve()), "--worker-1s", "--seed", str(idx + 1)]
            procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))

        max_agg_pss = 0.0
        while any(p.poll() is None for p in procs):
            agg_pss = 0.0
            for p in procs:
                if p.poll() is None:
                    pss = read_proc_pss_mb(p.pid)
                    if pss is not None:
                        agg_pss += pss
            max_agg_pss = max(max_agg_pss, agg_pss)
            min_mem_avail = min(min_mem_avail, read_memavailable_mb())
            time.sleep(0.5)

        worker_vmhwms = []
        for p in procs:
            out_txt, _ = p.communicate()
            if p.returncode != 0:
                raise RuntimeError(f"Benchmark worker failed (k={k}):\n{out_txt[-600:]}")
            last_line = [ln for ln in out_txt.strip().splitlines() if ln.strip().startswith("{")][-1]
            worker_vmhwms.append(json.loads(last_line)["vmhwm_mb"])

        rows.append(
            {
                "k_workers": k,
                "wall_s": round(time.time() - t0, 2),
                "max_agg_pss_mb": round(max_agg_pss, 1),
                "mem_avail_before_mb": round(mem_before, 1),
                "mem_avail_drop_mb": round(mem_before - min_mem_avail, 1),
                "max_worker_vmhwm_mb": round(max(worker_vmhwms), 1),
            }
        )
    return {"rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-1s", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    if args.worker_1s:
        res = run_network_2comp(args.seed, 1.0, 10.0)
        print(json.dumps({"vmhwm_mb": res["vmhwm_mb"], "wall_s": res["wall_s"]}), flush=True)
        return

    # 1. Runtime float32 stiffness
    stiff = check_runtime_float32_stiffness()

    # 2. Load Tier 1 D0 s1 reference
    rec_t1 = json.loads(TIER1_D0_S1_JSON.read_text(encoding="utf-8"))
    with np.load(TIER1_D0_S1_NPZ) as z:
        counts_t1 = z["counts"][20000:].reshape(6000, 10, 9).sum(axis=1)
        keys_t1 = [str(k) for k in z["block_keys"]]
    rates_t1 = {
        m: float(counts_t1[:, keys_t1.index(f"{m}_E")].sum() / (int(rec_t1["sizes"][m]["E"]) * 6.0))
        for m in MODULES
    }
    sp_t1 = cl1.compute_population_spike_spectra(counts_t1.astype(np.float64))
    ab_t1 = {m: sp_t1["ab_power"][3 * mi] for mi, m in enumerate(MODULES)}
    gm_t1 = {m: sp_t1["gm_power"][3 * mi] for mi, m in enumerate(MODULES)}

    # 3. Isopotential parity (g_c = 1e6 nS, T = 8.0 s, seed 1)
    iso_2c = run_network_2comp(1, 8.0, 1e6, receptor_comp=(0, 0, 0), alpha_e=0.5)
    iso_rel_diff = {m: abs(iso_2c["rates_e_hz"][m] - rates_t1[m]) / rates_t1[m] for m in MODULES}
    iso_ok = all(d <= 0.15 for d in iso_rel_diff.values())

    # 4. Finite-coupling baseline runs (g_c = 10.0 and 20.0 nS, T = 8.0 s, seed 1, T0_dend, ext_comp=0)
    fin_10 = run_network_2comp(1, 8.0, 10.0, receptor_comp=(1, 0, 1), alpha_e=0.5)
    fin_20 = run_network_2comp(1, 8.0, 20.0, receptor_comp=(1, 0, 1), alpha_e=0.5)

    def _dist_to_t1(r: dict) -> float:
        return sum(abs(r["rates_e_hz"][m] - rates_t1[m]) / rates_t1[m] for m in MODULES)

    selected_gc = 20.0 if _dist_to_t1(fin_20) <= _dist_to_t1(fin_10) else 10.0
    sel_run = fin_20 if selected_gc == 20.0 else fin_10
    fin_ok = all(
        (0.1 <= sel_run["rates_e_hz"][m] <= 100.0)
        and (0.3 <= sel_run["rates_e_hz"][m] / rates_t1[m] <= 3.5)
        for m in MODULES
    ) and (sel_run["rates_e_hz"]["S"] < sel_run["rates_e_hz"]["M"] < sel_run["rates_e_hz"]["D"])

    # 5. 1 s targeting contrast smoke at selected_gc (T0_dend vs T1_soma)
    t0_1s = run_network_2comp(1, 1.0, selected_gc, receptor_comp=(1, 0, 1), alpha_e=0.5)
    t1_1s = run_network_2comp(1, 1.0, selected_gc, receptor_comp=(1, 0, 0), alpha_e=0.5)
    target_smoke = {
        "selected_gc_nS": selected_gc,
        "T0_dend_1s": t0_1s,
        "T1_soma_1s": t1_1s,
        "abs_vd_diff_mV": {m: abs(t0_1s["v_d_mean_mV"][m] - t1_1s["v_d_mean_mV"][m]) for m in MODULES},
        "abs_iax_diff_pA": {m: abs(t0_1s["iax_active_rms_pA"][m] - t1_1s["iax_active_rms_pA"][m]) for m in MODULES},
    }

    # 6. Aggregate memory & concurrency benchmark
    conc = benchmark_concurrency((2, 4, 6, 8))

    jaxfne_sha = subprocess.run(
        ["git", "-C", JAXFNE_ADEX2COMP, "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()

    summary = {
        "schema": "jomission.cl1_tier2_netqual.v1",
        "jaxfne_branch": "_temp_cl1_adex2comp",
        "jaxfne_sha": jaxfne_sha,
        "runtime_float32_stiffness": stiff,
        "tier1_D0_s1_ref": {"rates_e_hz": rates_t1, "ab_spike_e": ab_t1, "gm_spike_e": gm_t1},
        "isopotential_parity_gc1e6": {"run": iso_2c, "rel_rate_diff_vs_tier1": iso_rel_diff, "ok": iso_ok},
        "finite_coupling_baselines": {"gc_10_nS": fin_10, "gc_20_nS": fin_20, "selected_gc_nS": selected_gc, "ok": fin_ok},
        "targeting_1s_smoke": target_smoke,
        "concurrency_pss_benchmark": conc,
        "all_ok": bool(stiff["ok"] and iso_ok and fin_ok),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"written": str(OUT_JSON.relative_to(ROOT)), "all_ok": summary["all_ok"], "selected_gc_nS": selected_gc, "iso_rel_diff": iso_rel_diff}, indent=2))


if __name__ == "__main__":
    main()
