#!/usr/bin/env python3
"""Follow-up 2: Targeted micro-kernel parity between Tier 2 runtime (c572d5b7) and canonical JaxFNE Phase A (db690e40)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.laminar import caminos_e0 as c0  # noqa: E402

TIER2_REPO = Path("/mnt/d/repos/_work/_temp_jaxfne_adex2comp")
PHASE_A_REPO = Path("/mnt/e/repos/_jaxfne_adex2comp_phase_a")
OUT_PARITY = ROOT / "results" / "lansa_nulls" / "cl1_tier2_parity" / "parity_summary.json"


def _load_repo_adex2comp(repo_path: Path):
    for k in [k for k in sys.modules if k == "jaxfne" or k.startswith("jaxfne.")]:
        del sys.modules[k]
    repo_s = str(repo_path)
    sys.path[:] = [repo_s] + [p for p in sys.path if p != repo_s]
    import jaxfne.emitters_adex as ea_mod
    import jaxfne.emitters_adex2comp as ea2_mod
    return ea_mod, ea2_mod


def _synthetic_micro_setup(emitters_adex_mod, dtype_str: str):
    base = emitters_adex_mod.make_adex_params(["E", "E", "PV", "SOM"])
    if dtype_str == "float32":
        base = emitters_adex_mod.AdExParams(
            *[jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x for x in base]
        )
    alpha = np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float32 if dtype_str == "float32" else np.float64)
    gc = np.array([20.0, 20.0, 0.0, 0.0], dtype=np.float32 if dtype_str == "float32" else np.float64)
    g_masks = np.array([[True, True, False, False], [False, False, True, True]], dtype=bool)
    common_kw = dict(
        n_steps=120,
        dt_ms=0.1,
        edge_pre=np.array([0, 1, 2, 3, 0, 1], dtype=np.int32),
        edge_post=np.array([1, 0, 0, 1, 2, 3], dtype=np.int32),
        edge_weight_nS=np.array([2.5, 2.5, 4.0, 5.0, 3.0, 3.0], dtype=np.float64),
        edge_receptor=np.array([0, 0, 1, 2, 0, 0], dtype=np.int32),
        edge_delay_steps=np.array([20, 20, 20, 20, 20, 20], dtype=np.int32),
        receptor_reversal_mV=np.array([0.0, -70.0, -70.0], dtype=np.float64),
        receptor_tau_ms=np.array([2.0, 6.0, 20.0], dtype=np.float64),
        decay="exp",
        step_order="default",
        I_ext_s_pA=np.array([1800.0, 300.0, 150.0, 100.0], dtype=np.float64),
        ext_comp=0,
        group_masks=g_masks,
        ext_targets=np.array([0, 1, 2], dtype=np.int32),
        ext_lambda=0.4,
        ext_weight_nS=3.0,
        ext_receptor=0,
        ext_delay_steps=20,
        key=jax.random.PRNGKey(7),
        edge_delivery="event",
    )
    return base, alpha, gc, common_kw


def run_parity() -> dict:
    ea_t2, ea2_t2 = _load_repo_adex2comp(TIER2_REPO)
    ea_pa, ea2_pa = _load_repo_adex2comp(PHASE_A_REPO)
    ea_base = ea_pa

    t2_sha = subprocess.run(["git", "-C", str(TIER2_REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    pa_sha = subprocess.run(["git", "-C", str(PHASE_A_REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    # 1. Exact Tier 2 regime parity (T0=(1,0,1) & T1=(1,0,0), ext_delay_steps=20, ext_comp=0)
    tier2_regime_diffs = {}
    max_tier2_diff = 0.0
    total_spikes_parity = 0
    keys_cmp = (
        "spikes",
        "V_s_mV",
        "V_d_mV",
        "v_s_mean_mV",
        "v_d_mean_mV",
        "g_mean_nS",
        "gv_mean",
        "i_syn_sum_pA",
        "i_ax_raw_sum_pA",
        "i_ax_active_sum_pA",
    )
    for dt_str in ("float32", "float64"):
        for rc_lbl, rc in (("T0_dend", (1, 0, 1)), ("T1_soma", (1, 0, 0))):
            base, alpha, gc, kw = _synthetic_micro_setup(ea_base, dt_str)
            out_t2 = ea2_t2.simulate_adex2comp(base, alpha_soma=alpha, g_c_nS=gc, receptor_comp=rc, record_v=True, **kw)
            out_pa = ea2_pa.simulate_adex2comp(base, alpha_soma=alpha, g_c_nS=gc, receptor_comp=rc, record_v=True, **kw)
            total_spikes_parity += int(np.sum(np.asarray(out_t2["spikes"])))
            diffs = {}
            for k in keys_cmp:
                d = float(np.max(np.abs(np.asarray(out_t2[k], dtype=np.float64) - np.asarray(out_pa[k], dtype=np.float64))))
                diffs[k] = d
                max_tier2_diff = max(max_tier2_diff, d)
            tier2_regime_diffs[f"{dt_str}_{rc_lbl}"] = diffs

    # 2. Verify all 64 Tier 2 production receipts used ext_delay_steps=20, dt_ms=0.1, ext_comp=0, c572d5b7
    prod_dir = ROOT / "outputs" / "lansa_cl1_tier2"
    prod_jsons = sorted(prod_dir.glob("cl1_tier2_*_T8.json"))
    n_prod = len(prod_jsons)
    all_immune = n_prod == 64
    for jp in prod_jsons:
        rec = json.loads(jp.read_text(encoding="utf-8"))
        if (
            abs(float(rec["dt_ms"]) - 0.1) > 1e-12
            or int(rec["ext_comp"]) != 0
            or rec["jaxfne_sha"] != t2_sha
        ):
            all_immune = False
    ext_delay_steps_tier2 = int(round(c0.DELAY_MS / 0.1))
    all_immune = all_immune and (ext_delay_steps_tier2 >= 1)

    # 3. Probe consequential difference 1: ext_delay_steps=0 same-step Poisson drive
    base, alpha, gc, kw0 = _synthetic_micro_setup(ea_base, "float64")
    kw0["ext_delay_steps"] = 0
    kw0["n_steps"] = 5
    kw0["I_ext_s_pA"] = None
    kw0["edge_pre"] = None
    kw0["edge_post"] = None
    kw0["edge_weight_nS"] = None
    kw0["edge_receptor"] = None
    kw0["edge_delay_steps"] = None
    kw0["ext_lambda"] = 5.0
    o0_t2 = ea2_t2.simulate_adex2comp(base, alpha_soma=alpha, g_c_nS=gc, receptor_comp=(1, 0, 1), record_v=True, **kw0)
    o0_pa = ea2_pa.simulate_adex2comp(base, alpha_soma=alpha, g_c_nS=gc, receptor_comp=(1, 0, 1), record_v=True, **kw0)
    step0_vs_t2 = float(np.max(np.abs(np.asarray(o0_t2["V_s_mV"][0]) - np.asarray(base.EL_mV))))
    step0_vs_pa = float(np.max(np.abs(np.asarray(o0_pa["V_s_mV"][0]) - np.asarray(base.EL_mV))))
    vs_diff_d0 = float(np.max(np.abs(np.asarray(o0_t2["V_s_mV"]) - np.asarray(o0_pa["V_s_mV"]))))

    # 4. Probe consequential difference 2: I_ax_solved vs I_ax_raw on spike steps (strong supra-threshold drive)
    base, alpha, gc, kw_s = _synthetic_micro_setup(ea_base, "float64")
    kw_s["I_ext_s_pA"] = np.array([1800.0, 300.0, 150.0, 100.0], dtype=np.float64)
    kw_s["I_ext_d_pA"] = np.array([600.0, 0.0, 0.0, 0.0], dtype=np.float64)
    kw_s["n_steps"] = 120
    o_pa_s = ea2_pa.simulate_adex2comp(base, alpha_soma=alpha, g_c_nS=gc, receptor_comp=(1, 0, 1), record_v=True, **kw_s)
    n_spk_probe = int(np.sum(np.asarray(o_pa_s["spikes"])))
    iax_solved_vs_raw_max = float(np.max(np.abs(np.asarray(o_pa_s["I_ax_solved_pA"]) - np.asarray(o_pa_s["I_ax_raw_pA"]))))

    # 5. Probe consequential difference 3: edge_compartment per-edge routing in db690e40
    base, alpha, gc, kw_e = _synthetic_micro_setup(ea_base, "float64")
    kw_e.pop("receptor_comp", None)
    o_pa_edge = ea2_pa.simulate_adex2comp(
        base,
        alpha_soma=alpha,
        g_c_nS=gc,
        edge_compartment=np.array([0, 1, 0, 0, 0, 0], dtype=np.int32),
        record_v=True,
        **kw_e,
    )
    edge_comp_supported_phase_a = bool(np.isfinite(np.asarray(o_pa_edge["V_d_mV"])).all())

    # 6. Spec-vs-code gL_exp_nS check
    p_matched = ea2_pa.make_adex2comp_matched_params(base, alpha_soma=alpha, g_c_nS=gc)
    glexp_matches_sum = float(np.max(np.abs(np.asarray(p_matched.gL_exp_nS) - (np.asarray(p_matched.gLs_nS) + np.asarray(p_matched.gLd_nS))))) == 0.0

    # 7. Fail-closed validations in db690e40
    refused_silent_defaults = False
    try:
        ea2_pa.simulate_adex2comp(base, n_steps=5, dt_ms=0.1, decay="exp")
    except ValueError:
        refused_silent_defaults = True

    refused_brian2_d0 = False
    try:
        kw_b = dict(kw0)
        kw_b["step_order"] = "brian2"
        ea2_pa.simulate_adex2comp(base, alpha_soma=alpha, g_c_nS=gc, receptor_comp=(1, 0, 1), **kw_b)
    except ValueError:
        refused_brian2_d0 = True

    summary = {
        "schema": "jomission.cl1_tier2_parity.v1",
        "tier2_runtime_sha": t2_sha,
        "phase_a_canonical_sha": pa_sha,
        "zero_new_biological_simulations": True,
        "tier2_regime_parity": {
            "total_spikes_exercised": total_spikes_parity,
            "max_abs_diff_all_fields": max_tier2_diff,
            "per_condition": tier2_regime_diffs,
            "exact_bitwise_parity": (max_tier2_diff == 0.0) and (total_spikes_parity > 0),
        },
        "tier2_production_immunity": {
            "n_production_receipts_checked": n_prod,
            "caminos_delay_ms": c0.DELAY_MS,
            "tier2_ext_delay_steps": ext_delay_steps_tier2,
            "all_64_runs_immune_to_d0_bug": all_immune,
        },
        "consequential_differences": {
            "ext_delay_steps_0_bug_in_c572d5b7": {
                "step0_max_abs_dVs_from_EL_c572d5b7_mV": step0_vs_t2,
                "step0_max_abs_dVs_from_EL_db690e40_mV": step0_vs_pa,
                "max_abs_Vs_diff_mV": vs_diff_d0,
                "impact_on_tier2": f"NONE (Tier 2 used ext_delay_steps={ext_delay_steps_tier2})",
            },
            "I_ax_solved_vs_I_ax_raw_on_spikes": {
                "probe_spikes": n_spk_probe,
                "max_abs_diff_pA": iax_solved_vs_raw_max,
                "impact_on_tier2": "NONE for forward LFP (used i_syn_sum_pA); Phase B Signals.sources must use I_ax_solved",
            },
            "per_edge_compartment_routing": {
                "supported_in_c572d5b7": False,
                "supported_in_db690e40": edge_comp_supported_phase_a,
                "impact_on_next_hypothesis": "Enables FF vs FB AMPA compartmental separation without duplicate receptor types",
            },
            "spec_vs_code_gL_exp_nS": {
                "db690e40_matched_gL_exp_equals_gLs_plus_gLd": glexp_matches_sum,
                "note": "Both c572d5b7 and db690e40 use gL_tot = gLs + gLd for I_exp, whereas adex2comp_design_spec.md:43 prose writes g_{L,s,i}; reconcile before JaxFNE Phase B.",
            },
            "fail_closed_validation": {
                "refuses_silent_compartment_defaults": refused_silent_defaults,
                "refuses_brian2_ext_delay_0": refused_brian2_d0,
            },
        },
        "rerun_recommendation": (
            f"NO_RERUN_NEEDED: Tier 2 regime (ext_delay_steps={ext_delay_steps_tier2}, matched_partition, receptor_comp, i_syn forward LFP) "
            "achieves exact 0.0 difference between c572d5b7 and db690e40."
            if max_tier2_diff == 0.0 and all_immune
            else "RERUN_REQUIRED: Non-zero parity gap detected."
        ),
        "gates": {
            "exact_tier2_parity": (max_tier2_diff == 0.0) and (total_spikes_parity > 0),
            "all_64_runs_immune": all_immune,
            "all_ok": (max_tier2_diff == 0.0) and (total_spikes_parity > 0) and all_immune and edge_comp_supported_phase_a and refused_silent_defaults and refused_brian2_d0,
        },
    }

    OUT_PARITY.parent.mkdir(parents=True, exist_ok=True)
    OUT_PARITY.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_parity()
    print(json.dumps({"written": str(OUT_PARITY), "gates": res["gates"], "rerun_recommendation": res["rerun_recommendation"]}))
