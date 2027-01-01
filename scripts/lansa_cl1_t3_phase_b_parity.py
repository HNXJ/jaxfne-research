#!/usr/bin/env python3
"""Step 2: JaxFNE Phase B (ddeca0a9) consumer parity, gL_exp_nS, and OCMA stiff-coupling qualification."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PHASE_B_REPO = Path("/mnt/e/repos/_jaxfne_adex2comp_phase_a")
TIER2_REPO = Path("/mnt/d/repos/_work/_temp_jaxfne_adex2comp")
OUT_JSON = ROOT / "results" / "lansa_nulls" / "cl1_tier3_prep" / "phase_b_consumer_parity.json"


def _swap_jaxfne(repo_path: Path, need_ca2: bool = True):
    for k in [k for k in sys.modules if k == "jaxfne" or k.startswith("jaxfne.")]:
        del sys.modules[k]
    repo_s = str(repo_path)
    sys.path[:] = [repo_s] + [p for p in sys.path if p != repo_s]
    import jaxfne as jf
    import jaxfne._construct_adex as ca
    ca2 = None
    if need_ca2:
        import jaxfne._construct_adex2comp as ca2
    import jaxfne.emitters_adex as ea
    import jaxfne.emitters_adex2comp as ea2

    return jf, ca, ca2, ea, ea2


def audit_phase_b_consumer_parity() -> dict:
    """End-to-end Configuration/Simulation parity on a 3-layer S/M/D micro-network (N=12, 120 steps)."""
    jf, _, ca2, _, ea2 = _swap_jaxfne(PHASE_B_REPO)

    n = 12  # 4 per layer: 2 E, 1 PV, 1 SOM
    rows = []
    nid = 0
    for m in ("S", "M", "D"):
        for ct in ("E", "E", "PV", "SOM"):
            rows.append({"neuron_id": nid, "area": "V1", "layer": m, "cell_type": ct})
            nid += 1
    cfg = (
        jf.Configuration()
        .network(name="lansa_micro_smd", n=n, cell_types={"E": 0.5, "PV": 0.25, "SOM": 0.25})
        .emitter(family="adex2comp", adex_decay="exp", adex_step_order="default")
        .runtime(seed=7)
        .cell_params({"cell_type": "E"}, {"alpha_soma": 0.5, "g_c_nS": 20.0})
        .cell_params({"cell_type": "PV"}, {"alpha_soma": 1.0, "g_c_nS": 0.0})
        .cell_params({"cell_type": "SOM"}, {"alpha_soma": 1.0, "g_c_nS": 0.0})
        .mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .mechanisms(name="GABA_PV", kind="receptor", params={"tau_ms": 6.0, "reversal_mV": -70.0})
        .mechanisms(name="GABA_SST", kind="receptor", params={"tau_ms": 20.0, "reversal_mV": -70.0})
        .connections(
            name="ee_ff", source={"cell_type": "E", "layer": "M"}, target={"cell_type": "E", "layer": "S"},
            mechanism="AMPA", weight=2.5, probability=1.0, delay_ms=2.0, target_compartment="soma",
        )
        .connections(
            name="ee_fb", source={"cell_type": "E", "layer": "D"}, target={"cell_type": "E", "layer": "S"},
            mechanism="AMPA", weight=2.0, probability=1.0, delay_ms=2.0, target_compartment="dendrite",
        )
        .connections(
            name="pv_e", source={"cell_type": "PV"}, target={"cell_type": "E"},
            mechanism="GABA_PV", weight=4.0, probability=1.0, delay_ms=2.0, target_compartment="soma",
        )
        .connections(
            name="som_e", source={"cell_type": "SOM"}, target={"cell_type": "E"},
            mechanism="GABA_SST", weight=3.5, probability=1.0, delay_ms=2.0, target_compartment="dendrite",
        )
        .connectivity(edge_seed=7)
    )
    model = ca2.construct_adex2comp_model(cfg, neuron_rows=rows, positions=np.zeros((n, 3)))
    sim = jf.Simulation(
        duration_ms=12.0,
        dt_ms=0.1,
        poisson_drive={
            "n_sources": 560, "rate_hz": 4.0, "weight_nS": 3.5,
            "mechanism": "AMPA", "target_cell_types": ["E", "PV"],
            "delay_ms": 2.0, "seed": 1, "target_compartment": "soma",
        },
        axial_source_mode="i_ax_solved",
        runtime=jf.RuntimeConfig(recurrent_backend="edge_list", edge_delivery="event"),
    )
    sig = model.simulate(sim)
    total_spikes = int(np.sum(np.asarray(sig.spikes)))
    has_vd = sig.V_d is not None
    has_iax = sig.I_ax_solved is not None
    sources_eq_iax = float(np.max(np.abs(np.asarray(sig.sources) - np.asarray(sig.I_ax_solved)))) == 0.0

    # Direct simulate_adex2comp comparison on the same model args
    kargs = ca2.adex2comp_kernel_args(model, 0.1, dtype="float32")
    ext_kw = ca2.adex2comp_external_drive_kwargs(model, sim)
    out_dir = ea2.simulate_adex2comp(**kargs, **ext_kw, n_steps=120, dt_ms=0.1, record_v=True, edge_delivery="event")

    diff_vs_direct = {
        "spikes": float(np.max(np.abs(np.asarray(sig.spikes, dtype=np.float64) - np.asarray(out_dir["spikes"], dtype=np.float64)))),
        "V_m": float(np.max(np.abs(np.asarray(sig.V_m, dtype=np.float64) - np.asarray(out_dir["V_s_mV"], dtype=np.float64)))),
        "V_d": float(np.max(np.abs(np.asarray(sig.V_d, dtype=np.float64) - np.asarray(out_dir["V_d_mV"], dtype=np.float64)))),
        "I_ax_solved": float(np.max(np.abs(np.asarray(sig.I_ax_solved, dtype=np.float64) - np.asarray(out_dir["I_ax_solved_pA"], dtype=np.float64)))),
    }

    # Now compare c572d5b7 vs ddeca0a9 on matched Tier 2 receptor_comp=(1,0,1) micro-network
    kargs_t2 = dict(kargs)
    kargs_t2.pop("edge_compartment", None)
    params_p2 = kargs_t2.pop("params")
    out_pb_rc = ea2.simulate_adex2comp(
        params_p2, **kargs_t2, **ext_kw, receptor_comp=(1, 0, 1), n_steps=120, dt_ms=0.1, record_v=True, edge_delivery="event"
    )

    _, _, _, ea_t2, ea2_t2 = _swap_jaxfne(TIER2_REPO, need_ca2=False)
    base_t2 = ea_t2.make_adex_params([r["cell_type"] for r in rows])
    base_t2 = ea_t2.AdExParams(*[jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x for x in base_t2])
    is_e = np.array([r["cell_type"] == "E" for r in rows], dtype=bool)
    alpha_arr = np.where(is_e, 0.5, 1.0).astype(np.float32)
    gc_arr = np.where(is_e, 20.0, 0.0).astype(np.float32)
    out_t2_rc = ea2_t2.simulate_adex2comp(
        base_t2,
        alpha_soma=alpha_arr,
        g_c_nS=gc_arr,
        receptor_comp=(1, 0, 1),
        ext_comp=0,
        n_steps=120,
        dt_ms=0.1,
        edge_pre=kargs_t2["edge_pre"],
        edge_post=kargs_t2["edge_post"],
        edge_weight_nS=kargs_t2["edge_weight_nS"],
        edge_receptor=kargs_t2["edge_receptor"],
        edge_delay_steps=kargs_t2["edge_delay_steps"],
        receptor_reversal_mV=kargs_t2["receptor_reversal_mV"],
        receptor_tau_ms=kargs_t2["receptor_tau_ms"],
        decay=kargs_t2["decay"],
        step_order=kargs_t2["step_order"],
        ext_targets=ext_kw["ext_targets"],
        ext_lambda=ext_kw["ext_lambda"],
        ext_weight_nS=ext_kw["ext_weight_nS"],
        ext_receptor=ext_kw["ext_receptor"],
        ext_delay_steps=ext_kw["ext_delay_steps"],
        key=ext_kw["key"],
        record_v=True,
        edge_delivery="event",
    )
    diff_t2_vs_pb = {
        "spikes": float(np.max(np.abs(np.asarray(out_t2_rc["spikes"], dtype=np.float64) - np.asarray(out_pb_rc["spikes"], dtype=np.float64)))),
        "V_s_mV": float(np.max(np.abs(np.asarray(out_t2_rc["V_s_mV"], dtype=np.float64) - np.asarray(out_pb_rc["V_s_mV"], dtype=np.float64)))),
        "V_d_mV": float(np.max(np.abs(np.asarray(out_t2_rc["V_d_mV"], dtype=np.float64) - np.asarray(out_pb_rc["V_d_mV"], dtype=np.float64)))),
    }

    return {
        "total_spikes": total_spikes,
        "has_V_d": has_vd,
        "has_I_ax_solved": has_iax,
        "sources_equals_I_ax_solved": sources_eq_iax,
        "simulate_vs_direct_max_diff": diff_vs_direct,
        "tier2_c572d5b7_vs_phase_b_ddeca0a9_max_diff": diff_t2_vs_pb,
    }


def audit_ocma_stiff_coupling_correction() -> dict:
    """Compare naive gc*(Vd_solved - Vs_solved) vs OCMA algebraic cancellation-free I_ax_solved across g_c."""
    _, _, _, ea, ea2 = _swap_jaxfne(PHASE_B_REPO)
    base_e = ea.make_adex_params(["E"])
    VT = float(base_e.VT_mV[0])
    Delta = float(base_e.Delta_mV[0])

    results = {}
    h = 0.1
    C_s = C_d = 100.0
    gL_s = gL_d = 5.0
    EL_s = EL_d = -65.0
    g_syn = np.array([5.0, 2.0], dtype=np.float64)
    rev = np.array([0.0, -70.0], dtype=np.float64)
    G_s = float(g_syn[0])
    S_s = float(g_syn[0] * rev[0])
    G_d = float(g_syn[1])
    S_d = float(g_syn[1] * rev[1])
    I_exp_64 = (gL_s + gL_d) * Delta * np.exp((-65.0 - VT) / Delta)

    for gc_val in (20.0, 1000.0, 1.0e6):
        # Reference float64 algebraic identity (including I_exp)
        a11_64 = C_s + h * (gL_s + G_s)
        a22_64 = C_d + h * (gL_d + G_d)
        det_64 = a11_64 * a22_64 + h * gc_val * (a11_64 + a22_64)
        b_s_64 = C_s * (-65.0) + h * (gL_s * EL_s + S_s + I_exp_64)
        b_d_64 = C_d * (-65.0) + h * (gL_d * EL_d + S_d)
        iax_ref_64 = gc_val * (a11_64 * b_d_64 - a22_64 * b_s_64) / det_64

        # Float32 step (subthreshold active step: Vs_new == Vs_solved, Vd_new == Vd_solved)
        p32 = ea2.make_adex2comp_explicit_params(
            ["E"], Cs_pF=[C_s], Cd_pF=[C_d], gLs_nS=[gL_s], gLd_nS=[gL_d], gc_nS=[gc_val],
        )
        p32 = ea2.AdEx2CompParams(*[jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x for x in p32])
        st32 = (jnp.asarray([-65.0], jnp.float32), jnp.asarray([-65.0], jnp.float32), jnp.asarray([0.0], jnp.float32), jnp.asarray([0], jnp.int32))
        st_out32, spk32, diag32 = ea2.adex2comp_step(
            st32,
            jnp.asarray([[g_syn[0], g_syn[1]]], jnp.float32),
            jnp.asarray(rev, jnp.float32),
            jnp.asarray([False, True]),
            jnp.asarray([0.0], jnp.float32),
            jnp.asarray([0.0], jnp.float32),
            p32,
            dt_ms=h,
        )
        assert not bool(spk32[0])
        iax_naive_32 = float(np.float32(gc_val) * (np.float32(st_out32[1][0]) - np.float32(st_out32[0][0])))
        iax_alg_32 = float(diag32["I_ax_solved"][0])

        results[f"gc_{int(gc_val)}"] = {
            "iax_ref_f64_pA": float(iax_ref_64),
            "iax_naive_vd_minus_vs_f32_pA": iax_naive_32,
            "iax_ocma_alg_f32_pA": iax_alg_32,
            "naive_f32_abs_err_pA": float(abs(iax_naive_32 - iax_ref_64)),
            "naive_f32_rel_err": float(abs(iax_naive_32 - iax_ref_64) / max(abs(iax_ref_64), 1e-12)),
            "ocma_alg_f32_abs_err_pA": float(abs(iax_alg_32 - iax_ref_64)),
            "ocma_alg_f32_rel_err": float(abs(iax_alg_32 - iax_ref_64) / max(abs(iax_ref_64), 1e-12)),
        }
    return results


def audit_gl_exp_semantics() -> dict:
    """Quantify gL_exp_nS = gLs + gLd (10 nS) vs spec prose gLs (5 nS) at alpha_soma=0.5."""
    _, _, _, ea, ea2 = _swap_jaxfne(PHASE_B_REPO)
    base = ea.make_adex_params(["E"])
    p_sum = ea2.make_adex2comp_explicit_params(
        ["E"], Cs_pF=[100.0], Cd_pF=[100.0], gLs_nS=[5.0], gLd_nS=[5.0], gc_nS=[1.0e6], gL_exp_nS=[10.0],
    )
    p_soma = ea2.make_adex2comp_explicit_params(
        ["E"], Cs_pF=[100.0], Cd_pF=[100.0], gLs_nS=[5.0], gLd_nS=[5.0], gc_nS=[1.0e6], gL_exp_nS=[5.0],
    )
    # 1-comp AdEx baseline at I_ext = 250 pA, 2.0 s
    i_ext = np.full((20000, 1), 250.0, dtype=np.float64)
    o_1c = ea.simulate_adex(base, n_steps=20000, dt_ms=0.1, decay="exp", I_ext_pA=i_ext)
    o_sum = ea2.simulate_adex2comp(p_sum, n_steps=20000, dt_ms=0.1, decay="exp", I_ext_s_pA=i_ext)
    o_soma = ea2.simulate_adex2comp(p_soma, n_steps=20000, dt_ms=0.1, decay="exp", I_ext_s_pA=i_ext)

    spk_1c = int(np.sum(np.asarray(o_1c["spikes"])))
    spk_sum = int(np.sum(np.asarray(o_sum["spikes"])))
    spk_soma = int(np.sum(np.asarray(o_soma["spikes"])))
    delta_t = float(base.Delta_mV[0])
    analytical_thresh_shift_mV = float(delta_t * np.log(2.0))

    return {
        "delta_T_mV": delta_t,
        "analytical_effective_VT_shift_mV": analytical_thresh_shift_mV,
        "isopotential_1c_spikes_2s": spk_1c,
        "gL_exp_sum_10nS_spikes_2s": spk_sum,
        "gL_exp_soma_5nS_spikes_2s": spk_soma,
        "reconciliation_verdict": (
            "Code semantics gL_exp_nS = gLs + gLd (10 nS) preserves exact isopotential AdEx f-I reduction; "
            "spec prose adex2comp_design_spec.md:43 (g_{L,s,i}) must be updated to g_{L,exp,i} = g_{L,s,i} + g_{L,d,i}."
        ),
    }


def main() -> None:
    pb_sha = subprocess.run(["git", "-C", str(PHASE_B_REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    t2_sha = subprocess.run(["git", "-C", str(TIER2_REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    cons = audit_phase_b_consumer_parity()
    stiff = audit_ocma_stiff_coupling_correction()
    glexp = audit_gl_exp_semantics()

    ok_parity = (
        cons["total_spikes"] > 0
        and cons["has_V_d"]
        and cons["has_I_ax_solved"]
        and cons["sources_equals_I_ax_solved"]
        and max(cons["simulate_vs_direct_max_diff"].values()) == 0.0
        and max(cons["tier2_c572d5b7_vs_phase_b_ddeca0a9_max_diff"].values()) == 0.0
    )
    ok_stiff = bool(
        stiff["gc_20"]["naive_f32_abs_err_pA"] < 1e-3
        and stiff["gc_1000000"]["ocma_alg_f32_rel_err"] < 1e-6
    )
    ok_glexp = glexp["isopotential_1c_spikes_2s"] == glexp["gL_exp_sum_10nS_spikes_2s"]

    doc = {
        "schema": "jomission.cl1_t3_phase_b_consumer_parity.v1",
        "phase_b_sha": pb_sha,
        "tier2_runtime_sha": t2_sha,
        "zero_large_scale_simulations": True,
        "consumer_parity": cons,
        "ocma_stiff_coupling_audit": stiff,
        "gl_exp_semantics_audit": glexp,
        "gates": {
            "consumer_parity_ok": ok_parity,
            "stiff_coupling_audit_ok": ok_stiff,
            "gl_exp_isopotential_ok": ok_glexp,
            "all_ok": bool(ok_parity and ok_stiff and ok_glexp),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps({"written": str(OUT_JSON), "gates": doc["gates"]}))


if __name__ == "__main__":
    main()
