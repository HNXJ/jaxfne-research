"""Unit tests for Fixation-OGLO Stage 0–1 paradigm, exact oscillator, and invariants."""
from __future__ import annotations

import math

import numpy as np
import pytest

from jomission.fixation_oglo import (
    OGLO_CONF_SEEDS_8,
    OGLO_DEV_SEEDS_8,
    OGLO_STAGE0_ARMS,
    TOKEN_A,
    TOKEN_B,
    TOKEN_X,
    exact_damped_osc_step_np,
    generate_oglo_12cond_block,
    run_oglo_analytical_screen,
    validate_oglo_dev_seeds,
)
from jomission.paradigm.conditions import validate_conditions


def test_canonical_12_conditions_valid() -> None:
    res = validate_conditions()
    assert res["valid"] is True
    assert res["n_conditions"] == 12


def test_oglo_seed_disjointness_guards() -> None:
    validate_oglo_dev_seeds(OGLO_DEV_SEEDS_8)
    assert len(OGLO_DEV_SEEDS_8) == 8
    assert len(OGLO_CONF_SEEDS_8) == 8
    assert set(OGLO_DEV_SEEDS_8).isdisjoint(set(OGLO_CONF_SEEDS_8))
    # Confirmation seeds and Fixation-GLO seeds must be refused in Stage 0
    with pytest.raises(ValueError, match="OGLO_CONF_SEEDS_8"):
        validate_oglo_dev_seeds(OGLO_CONF_SEEDS_8)
    for bad in ([2018], [2026], [2027], [2035]):
        with pytest.raises(ValueError, match="Fixation-GLO"):
            validate_oglo_dev_seeds(bad)


def test_generate_oglo_12cond_stratified_counts_and_counterbalance() -> None:
    hab_tok, hab_om = generate_oglo_12cond_block(OGLO_DEV_SEEDS_8, "habituation", 120, 100)
    assert hab_tok.shape == (120, 8, 4)
    assert np.all(hab_om == 0)
    assert np.all(hab_tok != TOKEN_X)
    # Counterbalanced: even seed index -> AAAB, odd seed index -> BBBA
    assert np.all(hab_tok[:, 0, :3] == TOKEN_A) and np.all(hab_tok[:, 0, 3] == TOKEN_B)
    assert np.all(hab_tok[:, 1, :3] == TOKEN_B) and np.all(hab_tok[:, 1, 3] == TOKEN_A)

    main_tok, main_om = generate_oglo_12cond_block(OGLO_DEV_SEEDS_8, "main", 120, 200)
    for si in range(8):
        assert int(np.sum(main_om[:, si] == 0)) == 84
        for oc, pos in ((1, 1), (2, 2), (3, 3)):
            mk = main_om[:, si] == oc
            assert int(np.sum(mk)) == 12
            assert np.all(main_tok[mk, si, pos] == TOKEN_X)
            other = [j for j in range(4) if j != pos]
            assert np.all(main_tok[mk, si, :][:, other] != TOKEN_X)

    ctrl_tok, ctrl_om = generate_oglo_12cond_block(OGLO_DEV_SEEDS_8, "ctrl", 120, 300)
    for si in range(8):
        assert int(np.sum(ctrl_om[:, si] == 0)) == 84
        for oc, pos in ((1, 1), (2, 2), (3, 3)):
            mk = ctrl_om[:, si] == oc
            assert int(np.sum(mk)) == 12
            assert np.all(ctrl_tok[mk, si, pos] == TOKEN_X)


def test_exact_damped_osc_step_timestep_invariance() -> None:
    x0, y0, drive = 0.73, -0.41, 0.25
    omega = 2.0 * math.pi / 1.0
    tau = 1.6
    dt = 0.04
    x_full, y_full = exact_damped_osc_step_np(x0, y0, drive, dt, omega=omega, tau_osc=tau)
    xh, yh = x0, y0
    for _ in range(20):
        xh, yh = exact_damped_osc_step_np(xh, yh, drive, dt / 20.0, omega=omega, tau_osc=tau)
    assert abs(float(x_full - xh)) < 1e-12
    assert abs(float(y_full - yh)) < 1e-12


def test_analytical_screen_separates_m0_m1_m2() -> None:
    res = run_oglo_analytical_screen(dt_s=0.002)
    assert set(res.keys()) == set(OGLO_STAGE0_ARMS)
    # M0 Sensory-Gating Paradox: zero omission-slot negative-PE gate
    assert res["M0_Frozen_B8A"]["omit_p4_gate_neg"] == 0.0
    # M1 Blank-Delay False-Alarm Trap: always open during blank delays
    assert res["M1_Ungated_NegPE"]["delay_mean_gate_neg"] == 1.0
    assert res["M1_Ungated_NegPE"]["selectivity_p4_minus_delay"] == 0.0
    # M2 Entrained Oscillator: suppresses blank delays relative to M1 while gating omission slot
    assert res["M2_EntrainedOsc_Gate"]["delay_mean_gate_neg"] < 0.35
    assert res["M2_EntrainedOsc_Gate"]["omit_p4_gate_neg"] > 0.40
    assert res["M2_EntrainedOsc_Gate"]["selectivity_p4_minus_delay"] > 0.15


def test_stage0_blind_screen_receipt_invariants() -> None:
    import json
    from pathlib import Path

    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "fixation_oglo"
        / "fixation_oglo_stage0_blind_screen_v1.json"
    )
    assert receipt_path.exists(), f"Missing Stage 0 receipt: {receipt_path}"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))

    # Strict blind firewall & zero-shortcut invariants
    assert data["empirical_omission_data_accessed"] is False
    assert data["oglo_conf_seeds_executed"] is False
    assert data["seed_2026_executed"] is False
    assert data["use_is_stim_flag"] is False
    assert data["v4_direct_bypass"] == 0.0
    assert data["zero_u_ab_oracle_in_pfc"] is True
    assert data["k_v"] == 0.0
    assert data["oglo_dev_seeds_8"] == OGLO_DEV_SEEDS_8
    assert set(data["spiking_arms"].keys()) == set(OGLO_STAGE0_ARMS)

    for arm in OGLO_STAGE0_ARMS:
        ad = data["spiking_arms"][arm]["admissibility"]
        assert ad["all_pass"] is True, f"{arm} failed admissibility: {ad}"

    # Verify M0 paradox, M1 false-alarm trap, and M2/M3 selectivity
    m0 = data["spiking_arms"]["M0_Frozen_B8A"]["blank_delay_diagnostics"]
    m1 = data["spiking_arms"]["M1_Ungated_NegPE"]["blank_delay_diagnostics"]
    m2 = data["spiking_arms"]["M2_EntrainedOsc_Gate"]["blank_delay_diagnostics"]
    m3 = data["spiking_arms"]["M3_CascadeRatio_Gate"]["blank_delay_diagnostics"]
    assert m0["omit_mean_gate_neg"]["mean"] < 0.05
    assert m1["delay_mean_gate_neg"]["mean"] > 0.99
    assert m2["delay_mean_gate_neg"]["mean"] < 0.25
    assert m2["gate_selectivity_omit_minus_delay"]["mean"] > 0.20
    assert m3["delay_mean_gate_neg"]["mean"] < 0.05
    assert m3["gate_selectivity_omit_minus_delay"]["mean"] > 0.20


def test_theorem_oglo1_convexity_breaks_l1_blindness() -> None:
    from jomission.fixation_oglo import verify_theorem_oglo1_convexity_np

    thm = verify_theorem_oglo1_convexity_np(r_bar=0.60, std_ratio=0.90)
    by_nl = thm["by_nonlinearity"]
    # Linear L1 is identity-blind at matched drive and strictly negative under STD
    assert abs(by_nl["linear"]["diff_matched"]) < 1e-12
    assert by_nl["linear"]["diff_std"] < 0.0
    # Smooth quadratic and biophysical threshold strictly break L1 blindness
    assert by_nl["quad"]["diff_matched"] > 0.0
    assert by_nl["quad"]["diff_std"] > 0.0
    assert by_nl["thresh"]["diff_matched"] > 0.0
    assert by_nl["thresh"]["diff_std"] > 0.0


def test_stage1_analytical_screen_quenches_fx_carryover() -> None:
    from jomission.fixation_oglo import (
        OGLO_STAGE1_ARM_NAMES,
        run_oglo_stage1_analytical_screen,
    )

    res = run_oglo_stage1_analytical_screen(dt_s=0.002, n_trials=3, iti_s=2.0)
    assert set(res.keys()) == set(OGLO_STAGE1_ARM_NAMES)
    # Stage 0 baseline (tau_osc=1.6, amp_th=0.05) leaks across ITI into fx
    assert res["S1_M2_Base_Linear"]["fx_post_iti_mean_gate_neg"] > 0.10
    # Quenched oscillator (tau_osc=0.85, amp_th=0.12) suppresses fx while keeping p4 active
    assert res["S1_M2_Quench_Linear"]["fx_post_iti_mean_gate_neg"] < 0.05
    assert res["S1_M2_Quench_Linear"]["omit_p4_gate_neg"] > 0.30


def test_stage1_blind_screen_receipt_invariants() -> None:
    import json
    from pathlib import Path
    from jomission.fixation_oglo import OGLO_STAGE1_ARM_NAMES
    from jomission.fixation_oglo.oglo_mechanisms import SLOT_NAMES

    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "fixation_oglo"
        / "fixation_oglo_stage1_blind_screen_v1.json"
    )
    assert receipt_path.exists(), f"Missing Stage 1 receipt: {receipt_path}"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))

    # Strict blind firewall & zero-shortcut invariants
    assert data["empirical_omission_data_accessed"] is False
    assert data["oglo_conf_seeds_executed"] is False
    assert data["seed_2026_executed"] is False
    assert data["use_is_stim_flag"] is False
    assert data["continuous_prev_ev_iti_decay"] is True
    assert data["v4_direct_bypass"] == 0.0
    assert data["zero_u_ab_oracle_in_pfc"] is True
    assert data["k_v"] == 0.0
    assert data["oglo_dev_seeds_8"] == OGLO_DEV_SEEDS_8
    assert set(data["spiking_arms"].keys()) == set(OGLO_STAGE1_ARM_NAMES)

    for arm in OGLO_STAGE1_ARM_NAMES:
        ad = data["spiking_arms"][arm]["admissibility"]
        assert ad["all_pass"] is True, f"{arm} failed admissibility: {ad}"
        s9 = data["spiking_arms"][arm]["slot_9_diagnostics_intact"]
        for key in ("gate_neg", "err_neg", "pfc_e_hz"):
            assert set(s9[key].keys()) == set(SLOT_NAMES)
        assert data["spiking_arms"][arm]["intact_LO_hz"]["V1"]["mean"] > 1.0

    # Causal frequency-detuning ablation must strongly degrade selectivity and O_temp_vs_delay
    pc = data["paired_contrasts"]
    assert pc["detune_selectivity"]["mean"] > 0.50
    assert pc["detune_selectivity"]["exact_sign_flip_p_two_sided"] < 0.01
    assert pc["detune_O_temp_vs_delay_PFC"]["mean"] > 1.50
    assert pc["detune_O_temp_vs_delay_PFC"]["exact_sign_flip_p_two_sided"] < 0.01

    # Arithmetic check: paired contrast mean == difference of arm means
    q_lin = data["spiking_arms"]["S1_M2_Quench_Linear"]["blank_delay_diagnostics"]["fx_mean_gate_neg"]["mean"]
    b_lin = data["spiking_arms"]["S1_M2_Base_Linear"]["blank_delay_diagnostics"]["fx_mean_gate_neg"]["mean"]
    assert abs(pc["quench_fx_gate_neg"]["mean"] - (q_lin - b_lin)) < 1e-12


def test_stage2_blind_screen_receipt_invariants() -> None:
    import json
    from pathlib import Path
    from jomission.fixation_oglo import OGLO_STAGE2_ARM_NAMES

    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "fixation_oglo"
        / "fixation_oglo_stage2_blind_screen_v1.json"
    )
    assert receipt_path.exists(), f"Missing Stage 2 receipt: {receipt_path}"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))

    # Strict blind firewall & zero-shortcut invariants
    assert data["empirical_omission_data_accessed"] is False
    assert data["oglo_conf_seeds_executed"] is False
    assert data["seed_2026_executed"] is False
    assert data["use_is_stim_flag"] is False
    assert data["symmetric_iti_decay"] is True
    assert data["v4_direct_bypass"] == 0.0
    assert data["zero_u_ab_oracle_in_pfc"] is True
    assert data["k_v"] == 0.0
    assert data["oglo_dev_seeds_8"] == OGLO_DEV_SEEDS_8
    assert set(data["spiking_arms"].keys()) == set(OGLO_STAGE2_ARM_NAMES)

    for arm in OGLO_STAGE2_ARM_NAMES:
        ad = data["spiking_arms"][arm]["admissibility"]
        assert ad["all_pass"] is True, f"{arm} failed admissibility: {ad}"
        assert "fx_t0_ev_sum" in data["spiking_arms"][arm]["fx_onset_diagnostics"]
        assert set(data["spiking_arms"][arm]["pred_diagnostics_by_pos"].keys()) == {"p2", "p3", "p4"}
        if arm != "S2_D_NoSTD_SmoothOnset_Quad":
            assert data["spiking_arms"][arm]["intact_LO_hz"]["V1"]["mean"] > 1.0

    # Key Stage 2 mechanistic findings (8/8 seeds)
    pc = data["paired_contrasts"]
    assert pc["nostd_O_ident_p3_PFC"]["mean"] > 1.0
    assert pc["nostd_O_ident_p3_PFC"]["exact_sign_flip_p_two_sided"] < 0.01
    assert pc["nostd_O_ident_pooled_PFC"]["mean"] > 0.5
    assert pc["nostd_O_ident_pooled_PFC"]["exact_sign_flip_p_two_sided"] < 0.01
    assert pc["detune_smooth_selectivity"]["mean"] > 0.5
    assert pc["detune_smooth_selectivity"]["exact_sign_flip_p_two_sided"] < 0.01

    # Arithmetic check: paired contrast mean == difference of arm means
    s2d_p3 = data["spiking_arms"]["S2_D_NoSTD_SmoothOnset_Quad"]["O_ident_by_pos_hz"]["p3"]["PFC"]["mean"]
    s2c_p3 = data["spiking_arms"]["S2_C_SymITI_SmoothOnset_Quad"]["O_ident_by_pos_hz"]["p3"]["PFC"]["mean"]
    assert abs(pc["nostd_O_ident_p3_PFC"]["mean"] - (s2d_p3 - s2c_p3)) < 1e-12


def test_theorem_oglo2_divnorm_equalizes_dual_bank() -> None:
    from jomission.fixation_oglo import verify_theorem_oglo2_divnorm_np

    res = verify_theorem_oglo2_divnorm_np()
    # Unnormalized dual-bank ctrl inflates norm by sqrt(2)
    assert abs(res["raw_ctrl_over_main_ratio"] - math.sqrt(2.0)) < 1e-12
    # Divisive normalization bounds norms < 1.0 and equalizes ratio near 1.0
    assert res["divnorm_main_norm"] < 1.0
    assert res["divnorm_ctrl_norm"] < 1.0
    assert res["divnorm_ctrl_over_main_ratio"] < 1.05
    assert res["zero_input_divnorm_norm"] == 0.0


def test_stage3_blind_screen_receipt_invariants() -> None:
    import json
    from pathlib import Path
    from jomission.fixation_oglo import OGLO_STAGE3_ARM_NAMES
    from jomission.fixation_oglo.oglo_mechanisms import SLOT_NAMES

    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "fixation_oglo"
        / "fixation_oglo_stage3_blind_screen_v1.json"
    )
    assert receipt_path.exists(), f"Missing Stage 3 receipt: {receipt_path}"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))

    # Strict blind firewall & zero-shortcut invariants
    assert data["empirical_omission_data_accessed"] is False
    assert data["oglo_conf_seeds_executed"] is False
    assert data["seed_2026_executed"] is False
    assert data["use_is_stim_flag"] is False
    assert data["symmetric_iti_decay"] is True
    assert data["continuous_amp_env_iti_decay"] is True
    assert data["v4_direct_bypass"] == 0.0
    assert data["zero_u_ab_oracle_in_pfc"] is True
    assert data["k_v"] == 0.0
    assert data["oglo_dev_seeds_8"] == OGLO_DEV_SEEDS_8
    assert set(data["spiking_arms"].keys()) == set(OGLO_STAGE3_ARM_NAMES)

    for arm in OGLO_STAGE3_ARM_NAMES:
        ad = data["spiking_arms"][arm]["admissibility"]
        assert ad["all_pass"] is True, f"{arm} failed admissibility: {ad}"
        assert set(data["spiking_arms"][arm]["slot_9_diagnostics_intact"]["amp"].keys()) == set(SLOT_NAMES)
        if arm != "S3_D_RelEnv_DivNormH_NoSTD":
            assert data["spiking_arms"][arm]["intact_LO_hz"]["V1"]["mean"] > 1.0

    # Key Stage 3 outcomes
    s3c = data["spiking_arms"]["S3_C_RelEnv_DivNormH_Quad"]
    s3d = data["spiking_arms"]["S3_D_RelEnv_DivNormH_NoSTD"]
    assert s3c["blank_delay_diagnostics"]["fx_mean_gate_neg"]["mean"] < 0.01
    assert s3c["O_temp_vs_fx_hz"]["PFC"]["mean"] > 1.0
    assert s3c["O_ident_pooled_hz"]["PFC"]["mean"] > 0.20
    assert s3d["O_ident_by_pos_hz"]["p2"]["PFC"]["mean"] > 1.0
    assert s3d["O_ident_by_pos_hz"]["p3"]["PFC"]["mean"] > 0.5
    assert s3d["O_ident_by_pos_hz"]["p4"]["PFC"]["mean"] > 0.5

    # Pre-registered paired contrasts (8/8 seeds, exact sign-flip)
    pc = data["paired_contrasts"]
    for key in (
        "divnorm_O_ident_p2_PFC",
        "divnorm_O_ident_p3_PFC",
        "divnorm_O_ident_p4_PFC",
        "divnorm_O_ident_pooled_PFC",
        "detune_s3_selectivity",
        "detune_s3_O_temp_fx_PFC",
        "detune_s3_O_temp_delay_PFC",
    ):
        assert pc[key]["mean"] > 0.0
        assert pc[key]["exact_sign_flip_p_two_sided"] < 0.01

    # Arithmetic check: paired contrast mean == difference of arm means
    s3c_p4 = s3c["O_ident_by_pos_hz"]["p4"]["PFC"]["mean"]
    s3b_p4 = data["spiking_arms"]["S3_B_RelEnv_Quad"]["O_ident_by_pos_hz"]["p4"]["PFC"]["mean"]
    assert abs(pc["divnorm_O_ident_p4_PFC"]["mean"] - (s3c_p4 - s3b_p4)) < 1e-12


def test_prospective_confirm_runner_fail_closed_interlocks(tmp_path) -> None:
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_fixation_oglo_prospective_confirm_v1.py"
    spec = importlib.util.spec_from_file_location("oglo_confirm_runner", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Refuses without explicit authorization flag
    with pytest.raises(SystemExit, match="REFUSED"):
        mod.validate_single_shot_interlocks(authorized=False, out_path=tmp_path / "out.json")

    # 2. Refuses if immutable receipt already exists
    existing = tmp_path / "existing.json"
    existing.write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="Immutable receipt already exists"):
        mod.validate_single_shot_interlocks(authorized=True, out_path=existing)

    # 3. Blocks dev seeds and Fixation-GLO seeds; accepts exact OGLO_CONF_SEEDS_8
    mod.validate_oglo_confirm_seeds(OGLO_CONF_SEEDS_8)
    with pytest.raises(ValueError, match="Forbidden dev/Fixation-GLO"):
        mod.validate_oglo_confirm_seeds(OGLO_DEV_SEEDS_8)
    for bad in ([2018] * 8, [2026] * 8, [2027] * 8, [2035] * 8):
        with pytest.raises(ValueError, match="Forbidden dev/Fixation-GLO"):
            mod.validate_oglo_confirm_seeds(bad)


def test_stage4_dev_qual_receipt_invariants() -> None:
    import json
    from pathlib import Path
    from jomission.fixation_oglo import OGLO_STAGE4_ARM_NAMES

    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "fixation_oglo"
        / "fixation_oglo_stage4_dev_qual_v1.json"
    )
    assert receipt_path.exists(), f"Missing Stage 4 receipt: {receipt_path}"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))

    # Strict blind firewall & zero-shortcut invariants
    assert data["empirical_omission_data_accessed"] is False
    assert data["oglo_conf_seeds_executed"] is False
    assert data["seed_2026_executed"] is False
    assert data["use_is_stim_flag"] is False
    assert data["symmetric_iti_decay"] is True
    assert data["continuous_amp_env_iti_decay"] is True
    assert data["v4_direct_bypass"] == 0.0
    assert data["zero_u_ab_oracle_in_pfc"] is True
    assert data["k_v"] == 0.0
    assert data["oglo_dev_seeds_8"] == OGLO_DEV_SEEDS_8
    assert set(data["spiking_arms"].keys()) == set(OGLO_STAGE4_ARM_NAMES)

    # All non-S4_B arms pass admissibility; S4_B failure (under-driven V4) is preserved verbatim
    for arm in OGLO_STAGE4_ARM_NAMES:
        ad = data["spiking_arms"][arm]["admissibility"]
        if arm == "S4_B_MatchedStaticSTD":
            assert ad["all_pass"] is False
        else:
            assert ad["all_pass"] is True, f"{arm} failed admissibility: {ad}"
        assert set(data["spiking_arms"][arm]["p3_diagnostic_decomp"]["by_position"].keys()) == {"p2", "p3", "p4"}

    # Symmetric entrainment sweep & amplitude-matched no-phase control (all 8/8 p_sf < 0.01)
    pc = data["paired_contrasts"]
    for key in (
        "freq_0p75_selectivity",
        "freq_1p25_selectivity",
        "freq_1p50_selectivity",
        "nophase_selectivity",
        "nophase_O_temp_delay_PFC",
        "nophase_O_temp_fx_PFC",
    ):
        assert pc[key]["mean"] > 0.0
        assert pc[key]["exact_sign_flip_p_two_sided"] < 0.01

    # 531 ms canonical grid preserves key signatures
    s4g = data["spiking_arms"]["S4_G_Grid531ms"]
    assert s4g["blank_delay_diagnostics"]["fx_mean_gate_neg"]["mean"] < 0.01
    assert s4g["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["mean"] > 0.25
    assert s4g["intact_LO_hz"]["V1"]["mean"] > 1.0

    # Exact arithmetic check
    a_sel = data["spiking_arms"]["S4_A_Ref_S3C"]["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["mean"]
    f_sel = data["spiking_arms"]["S4_F_AmpMatched_NoPhase"]["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["mean"]
    assert abs(pc["nophase_selectivity"]["mean"] - (a_sel - f_sel)) < 1e-12


def test_prospective_confirm_receipt_invariants_and_retirement() -> None:
    import importlib.util
    import json
    from pathlib import Path
    from jomission.fixation_oglo import OGLO_STAGE4_ARM_NAMES

    root = Path(__file__).resolve().parents[1]
    receipt_path = root / "results" / "fixation_oglo" / "fixation_oglo_prospective_confirm_v1.json"
    assert receipt_path.exists(), f"Missing confirm receipt: {receipt_path}"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))

    # Strict blind firewall, retirement & zero-shortcut invariants
    assert data["schema"] == "fixation_oglo_prospective_confirm_v1"
    assert data["empirical_omission_data_accessed"] is False
    assert data["oglo_conf_seeds_8"] == OGLO_CONF_SEEDS_8
    assert data["oglo_conf_seeds_permanently_retired"] is True
    assert data["oglo_dev_seeds_executed"] is False
    assert data["seed_2026_executed"] is False
    assert data["use_is_stim_flag"] is False
    assert data["symmetric_iti_decay"] is True
    assert data["continuous_amp_env_iti_decay"] is True
    assert data["static_std_mode"] == "rate_preserving_S3D_0.7517_0.4361"
    assert data["v4_direct_bypass"] == 0.0
    assert data["zero_u_ab_oracle_in_pfc"] is True
    assert data["k_v"] == 0.0
    assert set(data["spiking_arms"].keys()) == set(OGLO_STAGE4_ARM_NAMES)

    # All 7 arms pass admissibility (including rate-preserving static-STD S4_B)
    for arm in OGLO_STAGE4_ARM_NAMES:
        assert data["spiking_arms"][arm]["admissibility"]["all_pass"] is True

    # F1, F2, F3 confirmed under exact Holm-Bonferroni
    holm = data["multiplicity"]["within_family_holm_p_sf"]
    assert all(v < 0.05 for v in holm["F1_TemporalOmission"].values())
    assert all(v < 0.05 for v in holm["F2_IdentityOmission"].values())
    assert all(v < 0.05 for v in holm["F3_LocalOddball"].values())
    # F4 discrete-floor check (m=7, n=8 -> 7/128 = 0.0546875; global BH q < 0.01)
    assert all(abs(v - 7.0 / 128.0) < 1e-6 for v in holm["F4_MechanisticAblations"].values())
    bh = data["multiplicity"]["global_bh_q_p_sf"]
    assert all(v < 0.01 for k, v in bh.items() if k.startswith("F4_MechanisticAblations::"))

    # Confirm runner interlock refuses re-execution against the real immutable receipt
    runner_path = root / "scripts" / "run_fixation_oglo_prospective_confirm_v1.py"
    spec = importlib.util.spec_from_file_location("run_fixation_oglo_prospective_confirm_v1", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit, match="Immutable receipt already exists"):
        mod.validate_single_shot_interlocks(authorized=True, out_path=receipt_path)


def test_oglo5_seed_disjointness_and_stage0_receipt_invariants() -> None:
    import json
    from pathlib import Path
    from jomission.fixation_oglo import (
        AREAS_5,
        OGLO5_CONF_SEEDS_8,
        OGLO5_DEV_SEEDS_8,
        OGLO5_STAGE0_ARM_NAMES,
        validate_oglo5_dev_seeds,
    )

    validate_oglo5_dev_seeds(OGLO5_DEV_SEEDS_8)
    assert set(OGLO5_DEV_SEEDS_8).isdisjoint(set(OGLO5_CONF_SEEDS_8))
    assert set(OGLO5_DEV_SEEDS_8).isdisjoint(set(OGLO_DEV_SEEDS_8) | set(OGLO_CONF_SEEDS_8))
    with pytest.raises(ValueError, match="OGLO5_CONF_SEEDS_8"):
        validate_oglo5_dev_seeds(OGLO5_CONF_SEEDS_8)
    for bad in ([2018], [2026], [3018], [3027]):
        with pytest.raises(ValueError, match="Forbidden"):
            validate_oglo5_dev_seeds(bad)

    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "fixation_oglo"
        / "fixation_oglo_5area_stage0_v1.json"
    )
    assert receipt_path.exists(), f"Missing 5-area Stage 0 receipt: {receipt_path}"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))

    assert data["schema"] == "fixation_oglo_5area_stage0_v1"
    assert data["areas"] == list(AREAS_5)
    assert data["n_neurons_total"] == 480
    assert data["empirical_omission_data_accessed"] is False
    assert data["oglo5_dev_seeds_8"] == OGLO5_DEV_SEEDS_8
    assert data["oglo5_conf_seeds_8_locked"] == OGLO5_CONF_SEEDS_8
    assert data["oglo_dev_or_conf_executed"] is False
    assert data["seed_2026_executed"] is False
    assert data["use_is_stim_flag"] is False
    assert data["v4_direct_bypass"] == 0.0
    assert data["zero_u_ab_oracle_in_pfc"] is True
    assert data["k_v"] == 0.0
    assert set(data["spiking_arms"].keys()) == set(OGLO5_STAGE0_ARM_NAMES)

    # All 4 arms finite; intact p4 PFC E slightly exceeds 20 Hz ceiling (20.31-21.00 Hz)
    for arm in OGLO5_STAGE0_ARM_NAMES:
        ad = data["spiking_arms"][arm]["admissibility"]
        assert ad["finite_all_seeds"] is True
        assert ad["PFC_tgt_dP4_intact_lt_30_hz"] is True
        assert ad["rates_E_in_2_20_hz"] is False
        assert ad["all_pass"] is False

    # All 10 pre-registered paired contrasts 8/8 unanimous (p_sf = 0.0078125)
    pc = data["paired_contrasts"]
    assert len(pc) == 10
    for key, c in pc.items():
        assert c["mean"] > 0.0, f"{key} expected positive"
        assert c["n_seeds_above_null"] == 8, f"{key} expected 8/8"
        assert abs(c["exact_sign_flip_p_two_sided"] - 1.0 / 128.0) < 1e-12


def test_oglo5_stage1_receipt_invariants() -> None:
    import json
    from pathlib import Path
    from jomission.fixation_oglo import OGLO5_CONF_SEEDS_8, OGLO5_DEV_SEEDS_8

    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "fixation_oglo"
        / "fixation_oglo_5area_stage1_v1.json"
    )
    assert receipt_path.exists(), f"Missing 5-area Stage 1 receipt: {receipt_path}"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))

    assert data["schema"] == "fixation_oglo_5area_stage1_v1"
    assert data["primary_family_size_m"] == 6
    assert data["empirical_omission_data_accessed"] is False
    assert data["oglo5_dev_seeds_8"] == OGLO5_DEV_SEEDS_8
    assert data["oglo5_conf_seeds_8_locked"] == OGLO5_CONF_SEEDS_8
    assert data["oglo_dev_or_conf_executed"] is False
    assert data["seed_2026_executed"] is False
    assert data["fb_scales_deferred"] is True
    assert data["tempo_falsifier_triggered"] is False

    # Principal candidate A1 and matched null A2 both pass all admissibility criteria
    assert data["spiking_arms"]["A5_S1_A1_M1_FF2p5"]["admissibility"]["all_pass"] is True
    assert data["spiking_arms"]["A5_S1_A2_M0_FF2p5"]["admissibility"]["all_pass"] is True
    # Sensitivity arm A3 and faster-SOA A4 exceed 20 Hz ceiling (preserved verbatim)
    assert data["spiking_arms"]["A5_S1_A3_M1_INH1p40"]["admissibility"]["all_pass"] is False
    assert data["spiking_arms"]["A5_S1_A4_M1_FF2p5_SOA800ms"]["admissibility"]["all_pass"] is False

    # U-shaped position profile in A1 PFC (p2/p3 < p1, p4)
    pos = data["spiking_arms"]["A5_S1_A1_M1_FF2p5"]["mean_rates_by_pos_intact_hz"]["PFC"]
    assert pos["p2"] < pos["p1"] and pos["p3"] < pos["p4"]

    # 5/6 primary contrasts clear exact Holm < 0.05 (6/128 = 0.046875)
    holm = data["primary_holm_p_sf"]
    assert len(holm) == 6
    n_sig = sum(1 for v in holm.values() if v < 0.05)
    assert n_sig == 5


def test_oglo5_stage2_receipt_invariants() -> None:
    import json
    from pathlib import Path
    from jomission.fixation_oglo import OGLO5_CONF_SEEDS_8, OGLO5_DEV_SEEDS_8

    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "fixation_oglo"
        / "fixation_oglo_5area_stage2_v1.json"
    )
    assert receipt_path.exists(), f"Missing 5-area Stage 2 receipt: {receipt_path}"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))

    assert data["schema"] == "fixation_oglo_5area_stage2_v1"
    assert data["primary_family_size_m"] == 4
    assert data["empirical_omission_data_accessed"] is False
    assert data["oglo5_dev_seeds_8"] == OGLO5_DEV_SEEDS_8
    assert data["oglo5_conf_seeds_8_locked"] == OGLO5_CONF_SEEDS_8
    assert data["oglo_dev_or_conf_executed"] is False
    assert data["seed_2026_executed"] is False

    # All 4 arms pass admissibility
    for arm_d in data["spiking_arms"].values():
        assert arm_d["admissibility"]["all_pass"] is True

    # Fixed 1.00 Hz clock flips negative at 1200 ms SOA; adaptive IOI monotonically tracks tempo
    a1 = data["spiking_arms"]["A5_S2_A1_Fixed1Hz_SOA1200"]
    a2 = data["spiking_arms"]["A5_S2_A2_AdapIOI_Sin_SOA1000"]
    a3 = data["spiking_arms"]["A5_S2_A3_AdapIOI_Sin_SOA1200"]
    a4 = data["spiking_arms"]["A5_S2_A4_AdapIOI_Sin_SOA1500"]
    assert a1["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["mean"] < -0.20
    assert a2["t_hat_final_s"]["mean"] < a3["t_hat_final_s"]["mean"] < a4["t_hat_final_s"]["mean"]

    # 3/4 primary contrasts clear exact Holm < 0.05 (4/128 = 0.03125)
    holm = data["primary_holm_p_sf"]
    assert len(holm) == 4
    assert sum(1 for v in holm.values() if v < 0.05) == 3


def test_oglo5_stage3_receipt_invariants() -> None:
    import json
    from pathlib import Path
    from jomission.fixation_oglo import OGLO5_CONF_SEEDS_8, OGLO5_DEV_SEEDS_8

    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "fixation_oglo"
        / "fixation_oglo_5area_stage3_v1.json"
    )
    assert receipt_path.exists(), f"Missing 5-area Stage 3 receipt: {receipt_path}"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))

    assert data["schema"] == "fixation_oglo_5area_stage3_v1"
    assert data["primary_family_size_m"] == 4
    assert data["empirical_omission_data_accessed"] is False
    assert data["oglo5_dev_seeds_8"] == OGLO5_DEV_SEEDS_8
    assert data["oglo5_conf_seeds_8_locked"] == OGLO5_CONF_SEEDS_8
    assert data["oglo_dev_or_conf_executed"] is False
    assert data["seed_2026_executed"] is False

    for arm_d in data["spiking_arms"].values():
        assert arm_d["admissibility"]["all_pass"] is True
        assert arm_d["blank_delay_diagnostics"]["fx_mean_gate_neg"]["mean"] < 0.002

    a1 = data["spiking_arms"]["A5_S3_A1_Fixed1Hz_SOA1200"]
    a2 = data["spiking_arms"]["A5_S3_A2_SchmittIOI_Sin_SOA1000"]
    a3 = data["spiking_arms"]["A5_S3_A3_SchmittIOI_Sin_SOA1200"]
    a4 = data["spiking_arms"]["A5_S3_A4_SchmittIOI_Sin_SOA1500"]
    assert a1["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["mean"] < -0.20
    assert a2["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["mean"] > 0.40
    assert a3["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["mean"] > 0.30
    assert a4["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["mean"] > 0.10
    assert a2["t_hat_final_s"]["mean"] < a3["t_hat_final_s"]["mean"] < a4["t_hat_final_s"]["mean"]

    holm = data["primary_holm_p_sf"]
    assert len(holm) == 4
    assert sum(1 for v in holm.values() if v < 0.05) == 3
    assert data["primary_contrasts_m4"]["a3_minus_a1_selectivity"]["mean"] > 0.60
