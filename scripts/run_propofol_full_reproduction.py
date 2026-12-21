#!/usr/bin/env python3
"""Full computational reproduction workflow for SCI-PROPOFOL-MULTISCALE.

Executes model construction, simulation, calibration/firewall verification,
IV dosing prediction with uncertainty propagation, and invariant checks
**from scratch** without reading any pre-existing results/propofol/*.json file.

Usage:
    python scripts/run_propofol_full_reproduction.py --out-json /tmp/propofol_repro.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import jaxfne
from jaxfne.multiscale.observation import (
    combine_multiscale_eeg,
    conserved_dipole_sources,
    laminar_csd_from_dipole,
    onesided_psd_and_bandpower,
    population_dipole_from_psp,
)
from jaxfne.multiscale.pkpd import hill_occupancy
from jomission.propofol_multiscale import (
    compute_var1_tau_and_bands,
    default_macaque_params,
    git_head,
    init_soplata_state,
    make_closed_loop_tc_nmm_runner,
    make_eisen_infusion_mg_s,
    make_macaque_pk_params_exact,
    make_open_loop_nmm_runner,
    make_soplata_tc_runner,
    permutation_entropy,
    phase_shuffle_surrogate,
    simulate_4region_nmm_with_tc,
    simulate_liang_adiabatic_epoch,
    simulate_pk_trajectory,
)
from jomission.propofol_primary_data import (
    make_synthetic_schema_session,
    run_staged_primary_calibration,
    validate_essential_vs_optional_coverage,
    validate_primary_session,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]


def _pk_non_conservation_norm(pk_p) -> float:
    v = np.asarray(pk_p.volumes_L, dtype=np.float64)
    a = np.asarray(pk_p.rate_matrix_per_s, dtype=np.float64)
    # Exact mass balance: (v^T A)_0 == -Cl_1, and (v^T A)_{1:} == 0
    vt_a = v @ a
    return float(np.linalg.norm(vt_a[1:]))


def run_full_reproduction() -> dict[str, Any]:
    t_total = time.time()
    timings: dict[str, float] = {}

    # Stage 1: Exact vs legacy PK mass conservation + Hill autodiff
    t0 = time.time()
    pk_exact = make_macaque_pk_params_exact(weight_kg=6.6, legacy_buggy_matrix=False)
    pk_legacy = make_macaque_pk_params_exact(weight_kg=6.6, legacy_buggy_matrix=True)
    nc_exact = _pk_non_conservation_norm(pk_exact)
    nc_legacy = _pk_non_conservation_norm(pk_legacy)
    t_s = np.arange(0.0, 5400.0 + 30.0, 30.0)
    u_nhp1 = make_eisen_infusion_mg_s(t_s, weight_kg=6.6, load_mg_kg_min=0.58, maint_mg_kg_min=0.32)
    t_s_1s = np.arange(0.0, 600.0 + 1.0, 1.0)
    u_1s = make_eisen_infusion_mg_s(t_s_1s, weight_kg=6.6, load_mg_kg_min=0.58, maint_mg_kg_min=0.32)
    traj_exp = simulate_pk_trajectory(u_1s, 1.0, pk_exact, integrator="exp")
    traj_rk4 = simulate_pk_trajectory(u_1s, 1.0, pk_exact, integrator="rk4")
    rk4_vs_exp = float(np.max(np.abs(traj_exp["c_eff"] - traj_rk4["c_eff"])))
    ec50, hn = jnp.array(2.2, dtype=jnp.float64), jnp.array(2.2, dtype=jnp.float64)
    grad_ad = float(jax.grad(lambda c: hill_occupancy(c, ec50, hn, 1.0))(ec50))
    grad_exact = float(hn / (4.0 * ec50))
    hill_grad_err = abs(grad_ad - grad_exact)
    timings["stage1_pk_pd_s"] = float(time.time() - t0)

    # Stage 2: Reconciled Soplata L1_clean TC-RE & Liang adiabatic PE
    t0 = time.time()
    tc_runner = make_soplata_tc_runner(n_tc=10, n_re=10, dt_ms=0.01, legacy_proto_bugs=False)
    st0 = init_soplata_state(n_tc=10, n_re=10, seed=9101)
    n_ms_tc = 2000
    _, sr_aw, _ = tc_runner(st0, jnp.full((n_ms_tc,), 1.0), jnp.full((n_ms_tc,), 0.0032), jnp.full((n_ms_tc,), 0.30), jnp.full((n_ms_tc,), 0.25))
    vtc_p2, sr_p2, _ = tc_runner(st0, jnp.full((n_ms_tc,), 2.0), jnp.full((n_ms_tc,), 0.0032), jnp.full((n_ms_tc,), 0.30), jnp.full((n_ms_tc,), 0.25))
    aw_rate = float(np.mean(np.asarray(sr_aw)[500:]))
    p2_rate = float(np.mean(np.asarray(sr_p2)[500:]))
    vw = np.asarray(vtc_p2, dtype=np.float64)[500:] - np.mean(np.asarray(vtc_p2, dtype=np.float64)[500:])
    sp = np.abs(np.fft.rfft(vw * np.hanning(vw.size))) ** 2
    fr = np.fft.rfftfreq(vw.size, d=1e-3)
    m_pk = (fr >= 2.0) & (fr <= 30.0)
    tc_peak_hz = float(fr[m_pk][int(np.argmax(sp[m_pk]))])

    seeg_aw = np.asarray(simulate_liang_adiabatic_epoch(jnp.array(1.0), jnp.array(1.0), 0.1, 100, 1000, jax.random.PRNGKey(101)))
    seeg_lc = np.asarray(simulate_liang_adiabatic_epoch(jnp.array(1.49), jnp.array(1.0), 0.1, 100, 1000, jax.random.PRNGKey(102)))
    pe_aw = float(permutation_entropy(seeg_aw, m=6, tau=1))
    pe_lc = float(permutation_entropy(seeg_lc, m=6, tau=1))
    timings["stage2_soplata_liang_s"] = float(time.time() - t0)

    # Stage 3: Live Closed-Loop TC <-> 4-region NMM + replay + phase-shuffle + EEG audit
    t0 = time.time()
    p_nom = default_macaque_params()
    cl_runner = make_closed_loop_tc_nmm_runner(p_nom, n_tc=10, n_re=10, dt_tc_ms=0.01, dt_nmm_ms=0.5, delay_ms=8, cort_to_tc_gain=0.06)
    ol_runner = make_open_loop_nmm_runner(p_nom, dt_nmm_ms=0.5, delay_ms=8)
    n_ms_cl = 2000
    eps_cl = jax.random.normal(jax.random.PRNGKey(9211), (n_ms_cl, 2, 4), dtype=jnp.float64)
    he_m5, qe_m5, vtc_m5, _, sa_m5, _ = cl_runner(st0, 2.5, 0.0032, 1.35, eps_cl)
    he_rep, _ = ol_runner(sa_m5, 1.35, eps_cl)
    replay_max_err = float(jnp.max(jnp.abs(he_rep - he_m5)))
    sa_ps = phase_shuffle_surrogate(np.asarray(sa_m5, dtype=np.float64), seed=9711)
    ps_amp_err = float(np.max(np.abs(np.abs(np.fft.rfft(sa_ps)) - np.abs(np.fft.rfft(np.asarray(sa_m5, dtype=np.float64))))))
    he_dc, _ = ol_runner(jnp.full((n_ms_cl,), float(np.mean(np.asarray(sa_m5)[500:]))), 1.35, eps_cl)
    tau_m5 = compute_var1_tau_and_bands(np.asarray(he_m5), dt_ms=1.0, burn_ms=500.0)["var1_tau_dom_ms"]
    tau_dc = compute_var1_tau_and_bands(np.asarray(he_dc), dt_ms=1.0, burn_ms=500.0)["var1_tau_dom_ms"]

    # EEG provenance & conservation
    i_ax = jnp.asarray(0.05 * (np.asarray(vtc_m5, dtype=np.float64)[500:] + 65.0), dtype=jnp.float64)
    dip_tc = conserved_dipole_sources(i_ax, z_soma_m=0.0, z_dend_m=0.0006)
    _, _, csd_info = laminar_csd_from_dipole(i_ax, dz_bin_m=1e-4, n_bins=12, idx_soma=4, idx_dend=9, sigma_S_m=0.3, column_area_m2=1e-6)
    he_w = np.asarray(he_m5, dtype=np.float64)[500:]
    dip_cort = population_dipole_from_psp(jnp.asarray(np.mean(he_w, axis=1) - np.mean(he_w)), 1e-9, jnp.array([0.0, 0.0, 1.0]))
    z_off = float(np.sqrt(1.0 - 0.4 ** 2))
    sensors = 0.09 * jnp.array([[0.0, 0.0, 1.0], [0.4, 0.0, z_off], [-0.4, 0.0, z_off]], dtype=jnp.float64)
    eeg_tot, prov = combine_multiscale_eeg(
        [dip_tc["dipole_Am"], dip_cort["dipole_Am"]],
        jnp.array([[0.0, 0.0, 0.02], [0.0, 0.0, 0.07]]),
        jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        sensors,
        [dip_tc["source_class"], dip_cort["source_class"]],
    )
    psd_tot = onesided_psd_and_bandpower(eeg_tot[:, 0], dt_s=1e-3, f_lo_hz=8.0, f_hi_hz=14.0)
    kirchhoff_err = float(jnp.max(jnp.abs(dip_tc["net_current_nA"])))
    parseval_err = float(psd_tot["parseval_rel_err"])
    timings["stage3_closed_loop_eeg_s"] = float(time.time() - t0)

    # Stage 4: Staged calibration & empirical firewall test (synthetic schema ONLY)
    t0 = time.time()
    syn_tr = make_synthetic_schema_session(session_id="REPRO_TR_01", animal_id="SYN_A1", weight_kg=6.6, seed=9201)
    syn_ho = make_synthetic_schema_session(session_id="REPRO_HO_01", animal_id="SYN_A2", weight_kg=13.0, seed=9202)
    lit_rejected = False
    try:
        bad = make_synthetic_schema_session(session_id="BAD", animal_id="BAD", seed=1)
        object.__setattr__(bad, "data_source_class", "literature_summary")
        validate_primary_session(bad)
    except ValueError:
        lit_rejected = True
    cov_chk = validate_essential_vs_optional_coverage([syn_tr], [syn_ho])
    cal_out = run_staged_primary_calibration([syn_tr], [syn_ho], maxfev=40)
    timings["stage4_calibration_firewall_s"] = float(time.time() - t0)

    # Stage 5: IV dosing predictions (P1 bolus, P2 slow infusion, P6 steady-state + recovery)
    t0 = time.time()
    w = 6.6
    total_mg = 18.0 * w
    protos = {
        "P1_single_bolus": np.where((t_s >= 60.0) & (t_s < 90.0), (2.5 * w) / 30.0, 0.0),
        "P2_slow_infusion": np.where((t_s >= 0.0) & (t_s < 3600.0), total_mg / 3600.0, 0.0),
        "P6_steady_state_plus_recovery": np.where(t_s < 1800.0, (0.58 * w) / 60.0, np.where(t_s < 3600.0, (0.32 * w) / 60.0, 0.0)),
    }
    pred_summary: dict[str, Any] = {}
    for pname, u_arr in protos.items():
        peak_ces = []
        min_rates = []
        for ke0_m in (0.38, 0.456, 0.54):
            p_k = make_macaque_pk_params_exact(w, k_e0_per_min=ke0_m)
            ce_tr = simulate_pk_trajectory(u_arr, 30.0, p_k)["c_eff"]
            peak_ces.append(float(np.max(ce_tr)))
            sim = simulate_4region_nmm_with_tc(ce_tr[::3], p_nom, dt_ms=0.5, tc_mode="dynamic_surrogate", seed=9150)
            min_rates.append(float(np.min(np.mean(sim["q_e"][5:], axis=1))))
        pred_summary[pname] = {
            "peak_ce_ug_ml_min_med_max": [float(min(peak_ces)), float(np.median(peak_ces)), float(max(peak_ces))],
            "min_rate_hz_min_med_max": [float(min(min_rates)), float(np.median(min_rates)), float(max(min_rates))],
        }
    timings["stage5_iv_predictions_s"] = float(time.time() - t0)
    timings["total_s"] = float(time.time() - t_total)

    invariants = {
        "pk_exact_mass_conservation_lt_1e12": nc_exact < 1e-12,
        "pk_legacy_bug_detected": nc_legacy > 1e-4,
        "pk_rk4_vs_exp_lt_1e7": rk4_vs_exp < 1e-7,
        "hill_grad_err_lt_1e14": hill_grad_err < 1e-14,
        "soplata_awake_silent": aw_rate < 1e-6,
        "soplata_propofol_alpha_peak_8_14hz": 8.0 <= tc_peak_hz <= 14.0,
        "closed_loop_replay_err_lt_1e12": replay_max_err < 1e-12,
        "phase_shuffle_amp_err_lt_1e12": ps_amp_err < 1e-12,
        "eeg_kirchhoff_exact_zero": kirchhoff_err < 1e-15,
        "eeg_parseval_err_lt_1e12": parseval_err < 1e-12,
        "firewall_rejects_literature_summary": lit_rejected,
        "synthetic_not_ready_for_empirical_fit": not cov_chk["ready_for_empirical_fit"],
    }
    all_ok = all(invariants.values())

    return {
        "schema_version": "jaxfne_research.propofol_full_reproduction.v1",
        "mode": "from_scratch_no_archived_receipts_read",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "disclaimer": "Computational reproduction on synthetic/literature models only. NOT primary macaque fitting or clinical prediction.",
        "timings_s": timings,
        "invariants": invariants,
        "all_invariants_passed": all_ok,
        "stage1_pk_pd": {
            "exact_non_conservation_norm_L_s": nc_exact,
            "legacy_non_conservation_norm_L_s": nc_legacy,
            "rk4_vs_exp_max_abs_ce_ug_ml": rk4_vs_exp,
            "hill_grad_err_at_ec50": hill_grad_err,
        },
        "stage2_soplata_liang": {
            "soplata_awake_rate_hz": aw_rate,
            "soplata_spm2_rate_hz": p2_rate,
            "soplata_spm2_alpha_peak_hz": tc_peak_hz,
            "liang_adiabatic_pe_awake": pe_aw,
            "liang_adiabatic_pe_loc": pe_lc,
        },
        "stage3_closed_loop_eeg": {
            "closed_loop_replay_max_abs_err": replay_max_err,
            "phase_shuffle_max_amp_spec_err": ps_amp_err,
            "m5_var1_tau_ms": float(tau_m5),
            "dc_var1_tau_ms": float(tau_dc),
            "kirchhoff_max_abs_net_current_nA": kirchhoff_err,
            "laminar_csd_units": csd_info["csd_units"],
            "eeg_parseval_rel_err": parseval_err,
            "eeg_source_classes": list(prov["source_classes"]),
        },
        "stage4_calibration_firewall": {
            "data_source_classes": cal_out["data_source_classes"],
            "literature_summary_rejected": lit_rejected,
            "ready_for_empirical_fit": cov_chk["ready_for_empirical_fit"],
            "x_hat": cal_out["x_hat"],
            "train_loss": cal_out["train_loss"],
            "fisher_rank": cal_out["fisher_rank"],
            "heldout_metrics": cal_out["heldout_metrics"],
        },
        "stage5_iv_predictions": pred_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Full from-scratch propofol multiscale reproduction.")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("/home/hamm/.cache/claude-tmp/propofol_full_repro_out.json"),
        help="Destination path for structured reproduction receipt JSON.",
    )
    args = ap.parse_args()
    payload = run_full_reproduction()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    status = "PASS" if payload["all_invariants_passed"] else "FAIL"
    print(f"FULL_REPRO_{status} elapsed={payload['timings_s']['total_s']:.1f}s out={args.out_json}")
    if not payload["all_invariants_passed"]:
        failed = [k for k, v in payload["invariants"].items() if not v]
        raise SystemExit(f"Failed invariants: {failed}")


if __name__ == "__main__":
    main()
