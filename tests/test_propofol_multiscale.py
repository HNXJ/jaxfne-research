"""Unit and receipt-integrity tests for SCI-PROPOFOL-MULTISCALE (Stages 0-7)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jomission.propofol_multiscale import (
    make_eisen_infusion_mg_s,
    make_macaque_pk_params_exact,
    simulate_pk_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results" / "propofol"


@pytest.fixture(scope="module", autouse=True)
def _enable_x64():
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_pk_exact_mass_conservation_and_legacy_bug_detection() -> None:
    dt_s = 1.0
    t_s = np.arange(0.0, 1800.0, dt_s)
    u = make_eisen_infusion_mg_s(t_s, weight_kg=6.6, load_mg_kg_min=0.58, maint_mg_kg_min=0.32)
    pk_ok = make_macaque_pk_params_exact(6.6, legacy_buggy_matrix=False)
    pk_bad = make_macaque_pk_params_exact(6.6, legacy_buggy_matrix=True)

    vols_ok = np.asarray(pk_ok.volumes_L, dtype=np.float64)
    A_ok = np.asarray(pk_ok.rate_matrix_per_s, dtype=np.float64)
    # Columns 1 and 2 of V @ A must be identically zero (mass conservation)
    assert np.linalg.norm((vols_ok @ A_ok)[1:]) < 1e-14

    vols_bad = np.asarray(pk_bad.volumes_L, dtype=np.float64)
    A_bad = np.asarray(pk_bad.rate_matrix_per_s, dtype=np.float64)
    # Legacy prototype bug violates mass conservation strongly
    assert np.linalg.norm((vols_bad @ A_bad)[1:]) > 1e-4

    tr_exp = simulate_pk_trajectory(u, dt_s, pk_ok, integrator="exp")
    tr_rk4 = simulate_pk_trajectory(u, dt_s, pk_ok, integrator="rk4")
    assert np.max(np.abs(tr_exp["c_eff"] - tr_rk4["c_eff"])) < 1e-6


@pytest.mark.parametrize(
    "fname",
    [
        "propofol_stage1_component_qual_v1.json",
        "propofol_stage2_empirical_targets_v1.json",
        "propofol_stage3_multiscale_calibration_v1.json",
        "propofol_stage4_mechanistic_discrimination_v1.json",
        "propofol_stage5_dosing_predictions_v1.json",
    ],
)
def test_propofol_stage_receipts_exist(fname: str) -> None:
    p = RES_DIR / fname
    assert p.exists(), f"Missing receipt: {p}"
    data = json.loads(p.read_text())
    assert data.get("programme") == "SCI-PROPOFOL-MULTISCALE"


def test_stage1_mass_balance_receipt_invariant() -> None:
    d = json.loads((RES_DIR / "propofol_stage1_component_qual_v1.json").read_text())
    assert d["part_1a_pkpd_audit"]["exact_mass_conserving"]["non_conservation_norm_L_per_s"] < 1e-14
    assert d["part_1a_pkpd_audit"]["legacy_prototype_bug"]["non_conservation_norm_L_per_s"] > 1e-4
    assert d["part_1a_pkpd_audit"]["hill_grad_abs_err"] < 1e-12


def test_stage5_disclaimer_and_no_clinical_claims() -> None:
    d = json.loads((RES_DIR / "propofol_stage5_dosing_predictions_v1.json").read_text())
    assert "NOT" in d["disclaimer"].upper() or "NO CLINICAL" in d["disclaimer"].upper()
    assert len(d["protocols"]) == 6


def test_notebook_valid_json() -> None:
    nb_path = REPO_ROOT / "notebooks" / "propofol_multiscale_workflow.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text())
    assert nb.get("nbformat") == 4
    assert len(nb.get("cells", [])) >= 4


def test_notebook_executes_clean_cwd() -> None:
    import subprocess
    import sys

    verifier = REPO_ROOT / "scripts" / "verify_propofol_notebook.py"
    res = subprocess.run([sys.executable, str(verifier)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Notebook failed:\n{res.stdout}\n{res.stderr}"
    assert "NOTEBOOK_CLEAN_CWD_OK" in res.stdout


def test_primary_data_firewall_and_synthetic_pipeline() -> None:
    from jomission.propofol_primary_data import (
        make_synthetic_schema_session,
        run_staged_primary_calibration,
        validate_primary_session,
    )

    syn_train = make_synthetic_schema_session(session_id="SYN_TR", animal_id="SYN_A1", seed=9201)
    syn_ho = make_synthetic_schema_session(session_id="SYN_HO", animal_id="SYN_A2", weight_kg=10.0, seed=9202)
    validate_primary_session(syn_train)
    # Firewall MUST reject literature_summary
    lit_bad = syn_train.__class__(**{**syn_train.__dict__, "data_source_class": "literature_summary"})
    with pytest.raises(ValueError, match="FIREWALL VIOLATION"):
        validate_primary_session(lit_bad)
    # Firewall MUST reject overlapping animal_id between train and heldout
    dup_animal = syn_ho.__class__(**{**syn_ho.__dict__, "animal_id": "SYN_A1"})
    with pytest.raises(ValueError, match="overlapping animal_id"):
        run_staged_primary_calibration([syn_train], [dup_animal], maxfev=2)
    # End-to-end synthetic schema test
    out = run_staged_primary_calibration([syn_train], [syn_ho], maxfev=12)
    assert out["data_source_classes"] == ["synthetic_schema_test"]
    assert out["heldout_data_source_classes"] == ["synthetic_schema_test"]
    assert "SYN_HO" in out["heldout_metrics"]
    assert "NOT empirical" in out["disclaimer"]


def test_lane_a_dynamic_tc_eeg_and_oed_receipt() -> None:
    p = RES_DIR / "propofol_lane_a_audit_and_dynamic_tc_v1.json"
    assert p.exists(), f"Missing receipt: {p}"
    d = json.loads(p.read_text())
    assert d["part_a1_literature_target_audit"]["nhp2_heldout_firewall_verified"] is True
    models = d["part_a2_biophys_tc_vs_matched_dc"]["models"]
    assert "M5_biophys_tc_openloop" in models and "M4_matched_dc" in models
    eeg = d["part_a3_eeg_vs_lfp_qualification"]
    assert eeg["kirchhoff_max_abs_net_current_nA"] < 1e-12
    assert eeg["eeg_parseval_rel_err"] < 1e-12
    assert len(d["part_c1_propofol_oed_ranking"]["single_protocols"]) == 6


def test_closed_loop_replay_parity_and_surrogates() -> None:
    from jomission.propofol_multiscale import (
        default_macaque_params,
        iaaft_spectrum_matched_surrogate,
        init_soplata_state,
        make_closed_loop_tc_nmm_runner,
        make_open_loop_nmm_runner,
        phase_shuffle_surrogate,
    )

    p = default_macaque_params()
    st0 = init_soplata_state(n_tc=4, n_re=4, seed=9209)
    n_ms = 200
    nmm_eps = jax.random.normal(jax.random.PRNGKey(9209), (n_ms, 2, 4), dtype=jnp.float64)
    cl_runner = make_closed_loop_tc_nmm_runner(p, n_tc=4, n_re=4, dt_tc_ms=0.02, dt_nmm_ms=0.5, delay_ms=8, cort_to_tc_gain=0.06)
    ol_runner = make_open_loop_nmm_runner(p, dt_nmm_ms=0.5, delay_ms=8)
    he_m5, _, _, _, sa_m5, _ = cl_runner(st0, 2.5, 0.0032, 1.35, nmm_eps)
    he_rep, _ = ol_runner(sa_m5, 1.35, nmm_eps)
    assert float(jnp.max(jnp.abs(he_rep - he_m5))) < 1e-12

    sa_np = np.asarray(sa_m5, dtype=np.float64)
    sa_ps = phase_shuffle_surrogate(sa_np, seed=17)
    amp_err = float(np.max(np.abs(np.abs(np.fft.rfft(sa_ps)) - np.abs(np.fft.rfft(sa_np)))))
    assert amp_err < 1e-12
    assert float(np.max(np.abs(sa_ps - sa_np))) > 1e-4

    sa_ia = iaaft_spectrum_matched_surrogate(sa_np, seed=23, n_iter=25)
    assert np.allclose(np.sort(sa_ia), np.sort(sa_np), atol=1e-12)
    assert np.all(sa_ia >= np.min(sa_np) - 1e-12)


def test_eeg_conductivity_exact_scaling() -> None:
    from jaxfne.multiscale.observation import combine_multiscale_eeg

    dip = jnp.full((8,), 1e-9, dtype=jnp.float64)
    pos = jnp.array([[0.0, 0.0, 0.07]], dtype=jnp.float64)
    ori = jnp.array([[0.0, 0.0, 1.0]], dtype=jnp.float64)
    z_off = float(np.sqrt(1.0 - 0.4 ** 2))
    sens = 0.09 * jnp.array([[0.0, 0.0, 1.0], [0.4, 0.0, z_off], [-0.4, 0.0, z_off]], dtype=jnp.float64)
    prods = []
    for sig in (0.20, 0.33, 0.45):
        v, _ = combine_multiscale_eeg([dip], pos, ori, sens, ["physical_dipolar"], sigma_S_m=sig)
        prods.append(float(v[0, 0]) * sig)
    assert max(prods) - min(prods) < 1e-13 * max(abs(p) for p in prods)


def test_essential_vs_optional_coverage_firewall() -> None:
    from jomission.propofol_primary_data import (
        make_synthetic_schema_session,
        validate_essential_vs_optional_coverage,
    )

    syn_tr = make_synthetic_schema_session(session_id="COV_TR", animal_id="SYN_1", seed=9201)
    syn_ho = make_synthetic_schema_session(session_id="COV_HO", animal_id="SYN_2", seed=9202)
    res_syn = validate_essential_vs_optional_coverage([syn_tr], [syn_ho])
    assert res_syn["ready_for_empirical_fit"] is False
    assert "authorized_primary_source_class" in res_syn["missing_essential"]

    # Mock object tagged authorized_primary passes only when every essential field holds
    auth_tr = syn_tr.__class__(**{**syn_tr.__dict__, "data_source_class": "authorized_primary"})
    auth_ho = syn_ho.__class__(**{**syn_ho.__dict__, "data_source_class": "authorized_primary"})
    res_ok = validate_essential_vs_optional_coverage([auth_tr], [auth_ho])
    assert res_ok["ready_for_empirical_fit"] is True
    assert res_ok["missing_essential"] == []

    # Public preprocessed empirical with session metadata schedule is distinct from authorized_primary
    pub_tr = syn_tr.__class__(
        **{**syn_tr.__dict__, "data_source_class": "public_preprocessed_empirical", "dosing_schedule_provenance": "session_metadata_schedule"}
    )
    pub_ho = syn_ho.__class__(
        **{**syn_ho.__dict__, "data_source_class": "public_preprocessed_empirical", "dosing_schedule_provenance": "session_metadata_schedule"}
    )
    res_pub = validate_essential_vs_optional_coverage([pub_tr], [pub_ho])
    assert res_pub["ready_for_empirical_fit"] is False
    assert res_pub["ready_for_public_empirical_calibration"] is True
    assert res_pub["nominal_dosing_caveat"] is True


def test_public_empirical_inventory_and_calibration_receipts() -> None:
    inv_p = RES_DIR / "propofol_public_data_inventory_v1.json"
    cal_p = RES_DIR / "propofol_empirical_calibration_v1.json"
    assert inv_p.exists() and cal_p.exists()
    inv = json.loads(inv_p.read_text())
    assert inv["abastos_elife60824"]["n_sua_files"] == 21
    assert inv["abastos_elife60824"]["n_coh_files"] == 21
    assert inv["abastos_elife60824"]["dosing_schedule_provenance"] == "session_metadata_schedule"
    assert inv["eisen_zenodo11167883"]["data_source_class"] == "code_and_summary_only"
    cal = json.loads(cal_p.read_text())
    assert cal["data_source_class"] == "public_preprocessed_empirical"
    assert cal["dosing_schedule_provenance"] == "session_metadata_schedule"
    assert cal["partition_c_chrono_70_30"]["heldout_metrics"]["n_sessions"] == 6
    assert cal["coherence_audit_21_sessions"]["n_sessions_total"] == 21
    assert len(cal["empirically_constrained_dosing_p1_p6"]["protocols"]) == 6


def test_v2_conductance_tonic_gabaa_silencing_and_replay_parity() -> None:
    from jomission.propofol_multiscale import (
        default_conductance_nmm_params,
        init_soplata_state,
        make_conductance_multimodel_runner,
        solve_awake_area_offsets,
        solve_conductance_fp_batch,
    )

    p = default_conductance_nmm_params()
    x5 = jnp.array([2.4, 2.5, 0.4, 5.5, 0.0], dtype=jnp.float64)
    obs_aw = np.array([8.0, 8.5, 5.7, 5.5], dtype=np.float64)
    hb = solve_awake_area_offsets(obs_aw, np.asarray(x5), p)
    q_aw, _ = solve_conductance_fp_batch(jnp.array([0.0]), x5, jnp.asarray(hb), p)
    q_lc, _ = solve_conductance_fp_batch(jnp.array([15.0]), x5, jnp.asarray(hb), p)
    assert np.allclose(np.asarray(q_aw[0]), obs_aw, atol=0.15)
    sup_db = float(10.0 * np.log10(max(float(np.mean(q_lc[0])), 1e-6) / float(np.mean(q_aw[0]))))
    assert sup_db <= -8.0, f"Expected tonic GABA_A silencing <= -8 dB, got {sup_db:.2f} dB"

    # Closed-loop M4 -> open-loop M3 replay parity (< 1e-12)
    st0 = init_soplata_state(n_tc=4, n_re=4, seed=9611)
    k1, k2 = jax.random.split(jax.random.PRNGKey(9611), 2)
    eps_t = jax.random.normal(k1, (150, 2, 4), dtype=jnp.float64)
    sh_t = jax.random.normal(k2, (150, 2), dtype=jnp.float64)
    m4 = make_conductance_multimodel_runner("M4", p, hb, n_tc=4, n_re=4, dt_tc_ms=0.02, dt_nmm_ms=0.5, delay_ms=8)
    m3 = make_conductance_multimodel_runner("M3", p, hb, n_tc=4, n_re=4, dt_tc_ms=0.02, dt_nmm_ms=0.5, delay_ms=8)
    he_m4, _, _, _, sa_m4, _ = m4(st0, 0.85, eps_t, sh_t, None)
    he_rep, _, _, _, _, _ = m3(st0, 0.85, eps_t, sh_t, sa_m4)
    assert float(jnp.max(jnp.abs(he_rep - he_m4))) < 1e-12


def test_v2_receipts_integrity_and_honesty_invariants() -> None:
    d_p = RES_DIR / "propofol_v2_mechanistic_discovery_v1.json"
    b_p = RES_DIR / "propofol_v2_bootstrap_and_dosing_v1.json"
    w_p = RES_DIR / "propofol_v2_agentic_workflow_comparison_v1.json"
    assert d_p.exists() and b_p.exists() and w_p.exists()

    d = json.loads(d_p.read_text())
    assert d["dbs_coherence_audit_21_sessions"]["n_sessions_dbs_in_awake"] == 0
    pc = d["action1_silencing_repair"]["partition_c_chrono_70_30"]
    assert pc["jax_grad_vs_fd_check"]["rel_err"] < 1e-5
    assert pc["heldout_metrics"]["pred_mean_suppression_dB"] <= -8.0
    assert pc["heldout_metrics"]["overall_r2"] > 0.70
    assert set(d["actions2_4_m0_m4_ladder"]["models"].keys()) == {"M0", "M1", "M2", "M3", "M4"}

    b = json.loads(b_p.read_text())
    assert b["bootstrap_b50_lbfgsb"]["n_converged"] == 50
    assert b["bootstrap_b50_lbfgsb"]["convergence_rate"] == 1.0
    assert len(b["profile_likelihood_1d"]["parameters"]) == 6
    assert len(b["dosing_p1_p6_3way_decomposition"]["protocols"]) == 6
    for pdata in b["dosing_p1_p6_3way_decomposition"]["protocols"].values():
        vs = pdata["max_suppression_dB"]["variance_shares"]
        assert abs(vs["param"] + vs["structural"] + vs["pk_schedule"] - 1.0) < 1e-9

    w = json.loads(w_p.read_text())
    assert len(w["arms"]) == 3
    for arm in w["arms"]:
        assert arm["llm_token_cost"] == "unknown"
        assert arm["monetary_cost_usd"] == "unknown"
    assert len(w["defect_ledger"]) == 9


def test_v3_roc_align_identity_and_shift() -> None:
    from jomission.propofol_public_loaders import roc_align_series

    t = np.linspace(-100.0, 100.0, 21)
    ramp = 2.0 * t + 5.0
    out_id = roc_align_series(t, ramp, 0.0, t)
    assert np.allclose(out_id, ramp, atol=1e-12)
    out_sh = roc_align_series(t, ramp, 20.0, np.array([0.0, 10.0]))
    assert np.allclose(out_sh, np.array([45.0, 65.0]), atol=1e-12)


def test_v3_slowwave_and_identifiability_receipt() -> None:
    p = RES_DIR / "propofol_v3_slowwave_and_identifiability_v1.json"
    assert p.exists(), f"Missing v3 receipt: {p}"
    d = json.loads(p.read_text())
    assert d["schema_version"] == "jaxfne_research.propofol_v3_slowwave_and_identifiability.v1"
    assert d["data_source_class"] == "public_preprocessed_empirical"
    assert d["dosing_schedule_provenance"] == "session_metadata_schedule"

    b2 = d["block2_42bin_spectrum_and_tetrads"]
    assert len(b2["freqs_hz"]) == 42
    assert b2["freq_shuffle_null"]["perm_level"] == "within_session_before_grand_mean"
    assert np.isfinite(b2["freq_shuffle_null"]["p_value"])
    assert b2["tetrad_loc_slow"]["tetrad_ratio_max_min"] > 1.0

    b3 = d["block3_per_unit_sua_and_roc"]
    assert 0.0 <= b3["awake_silence_frac"] <= 1.0
    assert 0.0 <= b3["loc_silence_frac"] <= 1.0
    assert b3["loc_silence_frac"] > b3["awake_silence_frac"]
    # Time-shuffled null must NOT show large silencing jump
    assert abs(b3["silence_time_shuffle_control"]["mean"]) < 0.05

    b5 = d["block5_soplata_g4_slow_wave_gate"]
    assert b5["n_configs"] == 36

    b6 = d["block6_statistical_hygiene_audit"]
    assert b6["bugfixed_p6_peak_dsw_param_var"] > 0.0


def test_v4_consistent_allometry_pk_and_heterog_nmm() -> None:
    from jomission.propofol_multiscale import (
        default_heterog_nmm_params,
        make_macaque_pk_params_consistent_allometry,
        solve_heterogeneous_cortical_batch,
    )

    pk_m = make_macaque_pk_params_consistent_allometry(6.6, allometric_exp=0.25)
    pk_j = make_macaque_pk_params_consistent_allometry(13.0, allometric_exp=0.25)
    vols_m = np.asarray(pk_m.volumes_L, dtype=np.float64)
    A_m = np.asarray(pk_m.rate_matrix_per_s, dtype=np.float64)
    # Exact mass conservation (< 1e-14 L/s)
    assert np.linalg.norm((vols_m @ A_m)[1:]) < 1e-14
    # Consistent W^0.75 scaling across BOTH CL_1 and Q_12
    cl_ratio = (float(pk_j.volumes_L[0]) * abs(float(pk_j.rate_matrix_per_s[0, 0]) + float(pk_j.rate_matrix_per_s[1, 0]) + float(pk_j.rate_matrix_per_s[2, 0]))) / (
        float(pk_m.volumes_L[0]) * abs(float(pk_m.rate_matrix_per_s[0, 0]) + float(pk_m.rate_matrix_per_s[1, 0]) + float(pk_m.rate_matrix_per_s[2, 0]))
    )
    q12_ratio = (float(pk_j.volumes_L[0]) * float(pk_j.rate_matrix_per_s[1, 0]) * (float(pk_j.volumes_L[1]) / float(pk_j.volumes_L[0]))) / (
        float(pk_m.volumes_L[0]) * float(pk_m.rate_matrix_per_s[1, 0]) * (float(pk_m.volumes_L[1]) / float(pk_m.volumes_L[0]))
    )
    expected = (13.0 / 6.6) ** 0.75
    assert abs(cl_ratio - expected) < 1e-12
    assert abs(q12_ratio - expected) < 1e-12

    # Heterogeneous Gauss-Hermite NMM monotonicity & CV/silence check
    fp = default_heterog_nmm_params()
    hb = jnp.full((4,), -44.0, dtype=jnp.float64)
    p5 = jnp.array([4.0, 3.0, 0.5, 5.0, 6.0], dtype=jnp.float64)
    q_mu, sil, cv = solve_heterogeneous_cortical_batch(jnp.array([0.0, 10.0]), p5, hb, fp)
    assert float(jnp.mean(q_mu[1])) < float(jnp.mean(q_mu[0]))
    assert float(jnp.mean(sil[1])) > float(jnp.mean(sil[0]))
    assert float(jnp.mean(cv[0])) > 0.05


def test_v4_joint_empirical_qual_receipt() -> None:
    p = RES_DIR / "propofol_v4_joint_empirical_qual_v1.json"
    assert p.exists(), f"Missing v4 receipt: {p}"

    def _reject_const(tok: str):
        raise ValueError(f"Non-strict JSON constant disallowed in receipt: {tok}")

    d = json.loads(p.read_text(), parse_constant=_reject_const)
    assert d["schema_version"] == "jaxfne_research.propofol_v4_joint_empirical_qual.v1"
    assert d["data_source_class"] == "public_preprocessed_empirical"
    ba = d["block_a_empirical_correctness"]
    assert ba["roc_coverage_audit"]["n_sessions_roc_within_sua_window"] == 0
    assert ba["roc_coverage_audit"]["n_sessions_drug_end_within_sua_window"] == 0
    assert ba["cortical_thalamic_coherence_inventory"]["public_cx_thal_coherence_files_available"] == 0
    assert ba["animal_session_hierarchy"]["independent_biological_replicates"] == 2
    assert len(ba["coherence_area_label_audit"]) == 21
    assert ba["sua_area_order_audit"]["canonical_order_preserved"] is True
    assert ba["sua_area_order_audit"]["n_sessions_with_transposed_sessioninfo_areas"] == 10
    bb = d["block_b_heterog_suppression_s0_s3"]
    assert len(bb["variants"]) == 4
    assert bb["selected_variant_by_parsimony"] == "S1_heterog_tonic_only"
    bc = d["block_c_6model_slowwave_ladder"]
    assert len(bc["models"]) == 6
    assert "NOT direct propofol" in bc["gabab_provenance"]
    for mid in ("M3_common_tc_gabab", "M4_bidir_tc_gabab", "M5_mixed_two_gen"):
        assert bc["models"][mid]["sim_tc_matrix_s_ampa_std_loc"] > 1e-3, f"{mid} matrix thalamus inactive"
        assert bc["models"][mid]["sim_thalamocortical_slow_coh_debiased"] is True
    assert bc["models"]["M5_mixed_two_gen"]["sim_tc_core_s_ampa_std_loc"] > 1e-3
    bd = d["block_d_identifiability_and_4way_dosing"]
    assert len(bd["dosing_p1_p6_4way"]) == 6
    assert bd["dosing_p1_p6_4way"]["P6_steady_state_plus_recovery"]["recovery_domain"] == "EXTRAPOLATION"
    for pd in bd["dosing_p1_p6_4way"].values():
        vs = pd["variance_shares_4way"]
        assert abs(sum(vs.values()) - 1.0) < 1e-9
        assert pd["domain_tag"] in ("INTERPOLATION", "EXTRAPOLATION")
        assert pd["observation_model_status"] == "ASSUMED"


def test_v5_poisson_obs_and_slowwave_receipt() -> None:
    p = RES_DIR / "propofol_v5_poisson_obs_and_slowwave_v1.json"
    assert p.exists(), f"Missing v5 receipt: {p}"

    def _reject_const(tok: str):
        raise ValueError(f"Non-strict JSON constant disallowed in receipt: {tok}")

    d = json.loads(p.read_text(), parse_constant=_reject_const)
    assert d["schema_version"] == "jaxfne_research.propofol_v5_poisson_obs_and_slowwave.v1"
    pa = d["part_a_poisson_obs_and_ke0"]
    det = pa["variants"]["S1_det_free_ke0"]
    pois = pa["variants"]["S1_poisson_free_ke0"]
    lit = pa["variants"]["S1_poisson_lit_ke0"]
    assert pois["heldout_strict_oos"]["joint_norm_loss"] < det["heldout_strict_oos"]["joint_norm_loss"]
    assert pois["fitted_params"]["sigma_h_mv"] < 14.0
    assert pois["fitted_params"]["hill_n"] < 5.0
    assert pois["p1_single_bolus"]["reaches_loc_55pct"] is False
    assert lit["p1_single_bolus"]["reaches_loc_55pct"] is True
    pb = d["part_b_calibrated_slowwave_generators"]
    assert pb["n_eval_seeds"] == 12
    assert pb["models"]["M1c_resonant_1p8hz"]["heldout_spec42_rmse_mean"] < pb["models"]["M0_indep"]["heldout_spec42_rmse_mean"]


def test_v6_opus_falsifiers_receipt() -> None:
    p = RES_DIR / "propofol_v6_opus_falsifiers_v1.json"
    assert p.exists(), f"Missing v6 receipt: {p}"

    def _reject_const(tok: str):
        raise ValueError(f"Non-strict JSON constant disallowed in receipt: {tok}")

    d = json.loads(p.read_text(), parse_constant=_reject_const)
    assert d["schema_version"] == "jaxfne_research.propofol_v6_opus_falsifiers.v1"
    b1 = d["block_b1_lag_pretest"]
    assert b1["n_sessions"] == 21
    assert b1["ols_slope_loc_latency"] > 0.5
    pa = d["block_a_and_b2_obs_factorial"]
    assert len(pa["factorial_2x3"]) == 6
    assert pa["factorial_2x3"]["poisson__exp"]["strict_oos_loss_mean"] < pa["factorial_2x3"]["det__sigmoid"]["strict_oos_loss_mean"]
    assert abs(pa["factorial_2x3"]["fano__exp"]["unseen_sigma_log_r_awake"] - pa["obs_meta"]["emp_sigma_log_r_awake_median"]) < 0.05
    pc = d["block_c_nonpeeked_slowwave"]
    assert pc["n_eval_seeds"] == 30
    assert pc["models"]["M1c_res_fit"]["r_pair_slow"] > 0.75
    for k in ("M1c_minus_M1d_ou_fast", "M1c_minus_M0_indep", "M1c_minus_M1e_detuned_low", "M1c_minus_M1e_detuned_high"):
        assert pc["session_bootstrap_contrasts"][k]["excludes_zero"] is True


def test_v6b_b1_unclamped_and_c4_receipt() -> None:
    p = RES_DIR / "propofol_v6b_b1_unclamped_and_c4_v1.json"
    assert p.exists(), f"Missing v6b receipt: {p}"

    def _reject_const(tok: str):
        raise ValueError(f"Non-strict JSON constant disallowed in receipt: {tok}")

    d = json.loads(p.read_text(), parse_constant=_reject_const)
    assert d["schema_version"] == "jaxfne_research.propofol_v6b_b1_unclamped_and_c4.v1"
    b1 = d["b1_unclamped"]
    assert b1["n_at_lower_bound"] == 0 and b1["n_at_upper_bound"] == 0
    assert b1["ols_slope_loc_latency"] > 0.8 and b1["ols_r2"] > 0.9
    c4 = d["c4_equal_inband_power"]
    assert c4["power_match_rel_err"] < 1e-2
    assert c4["contrast_M1c_minus_M1d_eq_power"]["excludes_zero"] is True


def test_v7_automata_qual_receipt_and_zero_leakage() -> None:
    p = RES_DIR / "propofol_v7_automata_qual_v1.json"
    assert p.exists(), f"Missing v7 receipt: {p}"

    def _reject_const(tok: str):
        raise ValueError(f"Non-strict JSON constant disallowed in receipt: {tok}")

    d = json.loads(p.read_text(), parse_constant=_reject_const)
    assert d["schema_version"] == "jaxfne_research.propofol_v7_automata_qual.v1"
    assert d["data_source_class"] == "public_preprocessed_empirical"
    assert d["dosing_schedule_provenance"] == "session_metadata_schedule"

    b1 = d["block1_leakage_free_obs_and_audit"]
    assert b1["zero_heldout_leakage"] is True
    assert b1["train_dispersion_and_nonstat"]["n_sessions"] == 15
    assert b1["heldout_dispersion_and_nonstat_diagnostic_only"]["n_sessions"] == 6
    assert len(b1["cells_5"]) == 5
    f_loc_tr = b1["train_dispersion_and_nonstat"]["fano_local_combined_median"]
    assert abs(b1["cells_5"]["fano_local_train__nb"]["fano_used_train_only"] - f_loc_tr) < 1e-12
    # Must NOT equal held-out Fano
    f_loc_ho = b1["heldout_dispersion_and_nonstat_diagnostic_only"]["fano_local_combined_median"]
    assert abs(f_loc_tr - f_loc_ho) > 1e-6
    for c in b1["paired_contrasts"].values():
        assert c["n_sessions"] == 6
        assert c["min_attainable_p_sf"] == pytest.approx(2.0 / 64.0)

    b2 = d["block2_3mech_slowwave"]
    assert b2["n_eval_seeds"] == 24
    for mid in ("M0_indep", "M1d_ou_fast", "M1c_res_input", "M2_endog_cort_adapt", "M3_tc_feedback_loop"):
        assert mid in b2["models"]
    assert b2["models"]["M2_endog_cort_adapt"]["params"]["exogenous_resonant_osc"] is False
    assert b2["models"]["M3_tc_feedback_loop"]["params"]["exogenous_resonant_osc"] is False
    assert len(b2["primary_contrasts_m3_holm"]) == 3

    b3 = d["block3_dosing_fim_oed"]
    assert b3["n_bootstrap_refits"] == 30
    assert "P7_OED_bolus_pause_ramp" in b3["protocols"]
    for pr in b3["protocols"].values():
        assert pr["domain_regime"] in ("INTERPOLATION", "EXTRAPOLATION")

    b4 = d["block4_convergence_and_nulls"]
    assert b4["pk_expm_vs_rk4"]["dt_1s"]["max_abs_ce_diff_expm_vs_rk4"] < 1e-6
    assert b4["pk_expm_vs_rk4"]["dt_30s"]["expm_mass_balance_rel_err"] < 1e-2
    assert b4["gh15_vs_gh31"]["max_abs_rate_diff_hz"] < 1e-3
    assert b4["gh15_vs_gh31"]["max_abs_silence_diff"] < 1e-3
    # Non-zero because occ_loc > 0 and awake/loc draws use separate PRNG keys
    assert 0.0 < b4["null_sigma0_max_abs_delta_coh"] < 0.10

    # Additive exact Block 4b checks receipt
    p4b = RES_DIR / "propofol_v7_block4_exact_checks_v1.json"
    assert p4b.exists(), f"Missing v7 Block 4b receipt: {p4b}"
    d4b = json.loads(p4b.read_text(), parse_constant=_reject_const)
    assert d4b["schema_version"] == "jaxfne_research.propofol_v7_block4_exact_checks.v1"
    assert d4b["exact_pk_mass_balance_k_plus_3"]["dt_1s"]["exact_mass_balance_rel_err"] < 1e-13
    assert d4b["exact_pk_mass_balance_k_plus_3"]["dt_30s"]["exact_mass_balance_rel_err"] < 1e-13
    assert d4b["paired_brownian_sde_convergence_m3"]["slow_band_abs_mean_diff"] < 1e-2
    assert d4b["matched_prng_null_controls"]["exact_zero_drive_occ0_sig0_max_abs_dcoh"] < 1e-14
    assert d4b["m2_adapt_only_no_shared_ablation"]["delta_slow_mean_no_shared"] < 0.01


def test_v8_endog_bandpass_xanimal_and_oed_receipt() -> None:
    p = RES_DIR / "propofol_v8_automata_qual_v1.json"
    assert p.exists(), f"Missing v8 receipt: {p}"

    def _reject_const(tok: str):
        raise ValueError(f"Non-strict JSON constant disallowed in receipt: {tok}")

    d = json.loads(p.read_text(), parse_constant=_reject_const)
    assert d["schema_version"] == "jaxfne_research.propofol_v8_automata_qual.v1"
    assert d["data_source_class"] == "public_preprocessed_empirical"
    assert d["dosing_schedule_provenance"] == "session_metadata_schedule"

    b1 = d["block1_endog_bandpass"]
    assert b1["n_eval_seeds"] == 24
    # v7 M3 has Q < 1/sqrt(2) (~0.573): no resonant bandpass peak (monotonically low-pass)
    assert b1["eigenvalue_audit"]["v7_M3_overdamped"]["Q_factor"] < (1.0 / (2.0 ** 0.5))
    for mid in ("M0_indep", "M1c_exog_res", "M4_endog_cort_exc_adapt", "M5a_endog_tc_openloop", "M5b_endog_tc_closedloop"):
        assert mid in b1["models"]
    assert b1["models"]["M4_endog_cort_exc_adapt"]["params"]["exogenous_resonant_osc"] is False
    assert b1["models"]["M5a_endog_tc_openloop"]["params"]["exogenous_resonant_osc"] is False
    assert b1["models"]["M5b_endog_tc_closedloop"]["params"]["exogenous_resonant_osc"] is False
    assert len(b1["primary_contrasts_m3_holm"]) == 3
    assert b1["exact_controls_M5b"]["matched_prng_zero_drive_null_max_abs_dcoh"] < 1e-14
    assert b1["exact_controls_M5b"]["paired_brownian_sde_abs_mean_diff"] < 1e-2

    b2 = d["block2_cross_animal_decomp"]
    for k in ("exp_0.00", "exp_0.25", "exp_0.50"):
        assert k in b2["allometric_ablation_causal_anchored"]
    assert "mary_to_mrjones_ec50_only" in b2["one_scalar_ec50_transfer"]

    b3 = d["block3_identifiability_and_p7b_oed"]
    assert "P7b_dopt_6seg" in b3["protocols_cross_ridge"]
    for pname in ("P1_bolus_2p5", "P3_std_inf_0p25", "P7_OED_bolus_pause_ramp", "P7b_dopt_6seg"):
        assert "at_ke0_0p05" in b3["protocols_cross_ridge"][pname]
        assert "at_ke0_0p456" in b3["protocols_cross_ridge"][pname]
    assert b3["protocols_cross_ridge"]["P7b_dopt_6seg"]["at_ke0_0p05"]["domain_regime"] == "INTERPOLATION"
