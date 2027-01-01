"""Unit & receipt invariant tests for Westerberg-Xiong (PMC11741236) replication suite."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from jomission.fixation_boat.glo_cascade import (
    C3_BETA,
    C3_TAU1_NP,
    C3_TAU2_NP,
    cascade_impulse_peak_time_s,
    cascade_rbf_features_np,
    exact_cascade_trace_step_np,
)
from jomission.fixation_boat.glo_replication_eval import (
    bivariate_granger_var,
    calibrated_null_prevalence,
    cluster_perm_1d_minlen,
    evaluate_glo_replication_battery,
    grade_p1_to_p10,
    linear_hierarchy_slope,
    moving_mean_last,
    unit_prevalence_and_latency,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "fixation_boat"


def test_moving_mean_preserves_length_and_constant() -> None:
    rng = np.random.default_rng(0)
    x = np.full((3, 50), 7.5)
    y = moving_mean_last(x, k=5)
    assert y.shape == x.shape
    assert np.allclose(y, 7.5)
    z = rng.normal(0.0, 1.0, size=(2, 4, 50))
    assert moving_mean_last(z, k=5).shape == z.shape


def test_cluster_perm_positive_vs_null() -> None:
    rng = np.random.default_rng(42)
    null_d = rng.normal(0.0, 1.0, size=(8, 50))
    res_null = cluster_perm_1d_minlen(null_d, n_perm=200, seed=1)
    assert res_null["sig"] is False

    pos_d = rng.normal(0.0, 0.5, size=(8, 50))
    pos_d[:, 10:25] += 4.0
    res_pos = cluster_perm_1d_minlen(pos_d, n_perm=200, seed=1)
    assert res_pos["sig"] is True
    assert res_pos["onset_ms"] is not None and 80.0 <= res_pos["onset_ms"] <= 130.0
    assert res_pos["dominant_sign"] == 1


def test_unit_prevalence_separates_polarity() -> None:
    rng = np.random.default_rng(7)
    main_d = rng.normal(0.0, 0.5, size=(40, 20, 50))
    ctrl_d = rng.normal(0.0, 0.5, size=(40, 20, 50))
    # First 5 units positive, next 3 negative, remaining 12 null
    main_d[:, :5, 10:20] += 3.0
    main_d[:, 5:8, 15:25] -= 3.0
    out = unit_prevalence_and_latency(main_d, ctrl_d, alpha=0.05, min_bins=3, n_perm=120, rng_seed=7)
    assert out["pct_pos"] == 25.0
    assert out["pct_neg"] == 15.0
    assert out["pct_any"] == 40.0
    assert out["median_onset_ms"] is not None


def test_unit_prevalence_null_fpr_controlled() -> None:
    rng = np.random.default_rng(11)
    # Correlated smoothed noise under exact null: must NOT trigger ~72% false positives!
    main_d = moving_mean_last(rng.normal(0.0, 1.0, size=(30, 40, 50)), k=5)
    ctrl_d = moving_mean_last(rng.normal(0.0, 1.0, size=(30, 40, 50)), k=5)
    out = unit_prevalence_and_latency(main_d, ctrl_d, alpha=0.05, min_bins=3, n_perm=120, rng_seed=11)
    assert out["pct_any"] <= 15.0, f"Null FPR too high: {out['pct_any']}%"


def test_bivariate_granger_detects_known_direction() -> None:
    rng = np.random.default_rng(99)
    n_tr, n_t = 80, 40
    x = rng.normal(0.0, 1.0, size=(n_tr, n_t))
    y = rng.normal(0.0, 0.5, size=(n_tr, n_t))
    # Inject strong directed coupling x(t-2) -> y(t)
    for t in range(2, n_t):
        y[:, t] += 0.9 * x[:, t - 2]
    f_xy = bivariate_granger_var(x, y, order=3)
    f_yx = bivariate_granger_var(y, x, order=3)
    assert f_xy > f_yx + 0.3


def test_linear_hierarchy_slope_exact() -> None:
    assert abs(linear_hierarchy_slope(70.0, 110.0, 150.0) - 40.0) < 1e-12
    assert abs(linear_hierarchy_slope(150.0, 120.0, 90.0) - (-30.0)) < 1e-12
    assert linear_hierarchy_slope(70.0, None, None) is None


def test_synthetic_end_to_end_evaluator_runs() -> None:
    rng = np.random.default_rng(123)
    S, Tm, Tc = 4, 20, 16
    mp3 = rng.normal(5.0, 1.0, size=(S, Tm, 288, 50))
    mp4 = rng.normal(5.0, 1.0, size=(S, Tm, 288, 50))
    mpre = rng.normal(5.0, 1.0, size=(S, Tm, 288, 10))
    cp3 = rng.normal(5.0, 1.0, size=(S, Tc, 288, 50))
    cp4 = rng.normal(5.0, 1.0, size=(S, Tc, 288, 50))
    main_lo = np.tile(np.array([True] * 14 + [False] * 6), (S, 1))
    ctrl_lo = np.tile(np.array([True] * 8 + [False] * 8), (S, 1))
    plo = {a: {"100": [1.0] * S, "80": [1.0] * S, "12.5": [1.0] * S} for a in ("V1", "V4", "PFC")}
    out = evaluate_glo_replication_battery(
        main_p3=mp3,
        main_p4=mp4,
        main_pre4=mpre,
        main_is_lo=main_lo,
        ctrl_p3=cp3,
        ctrl_p4=cp4,
        ctrl_is_lo_ctrl=ctrl_lo,
        plo_means_hz=plo,
        n_perm=100,
    )
    assert set(out["proposition_grades"].keys()) == {f"P{i}" for i in range(1, 11)}
    for pid, gd in out["proposition_grades"].items():
        assert gd["grade"] in {"REPRODUCED", "PARTIAL", "FAILED", "INCONCLUSIVE", "UNASSESSABLE"}


VALID_GRADES = {"REPRODUCED", "PARTIAL", "FAILED", "INCONCLUSIVE", "UNASSESSABLE"}


def test_block1_block2_block3_receipt_invariants() -> None:
    """Verify strict causal, firewall, seed-lock, and ablation invariants across Blocks 1-3."""
    b1 = json.loads((RESULTS / "fixation_glo_orig_baseline_v1.json").read_text(encoding="utf-8"))
    b2 = json.loads((RESULTS / "fixation_glo_orig_mechanistic_screen_v1.json").read_text(encoding="utf-8"))
    b2b = json.loads((RESULTS / "fixation_glo_orig_mechanistic_screen_v2.json").read_text(encoding="utf-8"))
    b3 = json.loads((RESULTS / "fixation_glo_orig_mechanistic_full288_v1.json").read_text(encoding="utf-8"))

    for d in (b1, b2, b2b, b3):
        assert d["seed_2026_executed"] is False
        assert d["zero_omissions_verified"] is True
        assert d["zero_u_ab_oracle_in_pfc"] is True
        assert d["k_v_neural_arms"] == 0.0
        seeds = d.get("dev_seeds_8") or d.get("dev_seeds_screen")
        assert 2026 not in seeds

    assert b1["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert b3["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert b3["v4_direct_bypass"] == 0.0
    assert b3["use_is_stim_flag"] is False
    assert b3["paired_plasticity_control"] is True

    # Verify all arms carry valid P1-P10 grades
    for aname, adata in b3["arms"].items():
        grades = adata["evaluation"]["proposition_grades"]
        assert set(grades.keys()) == {f"P{i}" for i in range(1, 11)}
        for gd in grades.values():
            assert gd["grade"] in VALID_GRADES

    # Verify No_STD ablation decisively collapses V1 & V4 LO relative to Intact
    intact_v1_lo = b3["arms"]["M_Mech_288_Intact"]["evaluation"]["areas"]["V1"]["E"]["LO"]["raw_hz"]["mean"]
    nostd_v1_lo = b3["arms"]["No_STD"]["evaluation"]["areas"]["V1"]["E"]["LO"]["raw_hz"]["mean"]
    assert intact_v1_lo > 1.0 and nostd_v1_lo < 0.0
    intact_v4_lo = b3["arms"]["M_Mech_288_Intact"]["evaluation"]["areas"]["V4"]["E"]["LO"]["raw_hz"]["mean"]
    nostd_v4_lo = b3["arms"]["No_STD"]["evaluation"]["areas"]["V4"]["E"]["LO"]["raw_hz"]["mean"]
    assert intact_v4_lo > 2.0 and nostd_v4_lo < 0.0

    # Autonomous fixation co-verification intact
    af = b3["autonomous_fixation_coverification"]
    assert af["k_v"] == 0.0
    assert af["visual_mechanical_leakage_abs_dr"] == 0.0
    assert af["dev_seeds_8_valid_rate_mean"] >= 0.90


def test_calibrated_null_prevalence_fpr_and_shape() -> None:
    rng = np.random.default_rng(2024)
    ctrl_d = moving_mean_last(rng.normal(0.0, 1.0, size=(32, 36, 50)), k=5)
    out = calibrated_null_prevalence(ctrl_d, alpha=0.05, min_bins=3, n_splits=5, n_perm=80, rng_seed=5)
    assert out["n_splits"] == 5
    assert len(out["pct_any_splits"]) == 5
    assert 0.0 <= out["pct_any_mean"] <= 15.0


def test_hardened_grader_blocks_p6_p7_p9_when_p5_fails() -> None:
    """P6 MUST NOT be REPRODUCED, and P7/P9 MUST be INCONCLUSIVE when P5 == FAILED."""
    rng = np.random.default_rng(321)
    S, Tm, Tc = 4, 20, 16
    mp3 = rng.normal(5.0, 1.0, size=(S, Tm, 288, 50))
    mp4 = rng.normal(5.0, 1.0, size=(S, Tm, 288, 50))
    mpre = rng.normal(5.0, 1.0, size=(S, Tm, 288, 10))
    cp3 = rng.normal(5.0, 1.0, size=(S, Tc, 288, 50))
    cp4 = rng.normal(5.0, 1.0, size=(S, Tc, 288, 50))
    main_lo = np.tile(np.array([True] * 14 + [False] * 6), (S, 1))
    ctrl_lo = np.tile(np.array([True] * 8 + [False] * 8), (S, 1))
    plo = {a: {"100": [1.0] * S, "80": [1.0] * S, "12.5": [1.0] * S} for a in ("V1", "V4", "PFC")}
    res = evaluate_glo_replication_battery(
        main_p3=mp3,
        main_p4=mp4,
        main_pre4=mpre,
        main_is_lo=main_lo,
        ctrl_p3=cp3,
        ctrl_p4=cp4,
        ctrl_is_lo_ctrl=ctrl_lo,
        plo_means_hz=plo,
        n_perm=80,
    )
    # Inject synthetic 5% GO prevalence (which previously would have fooled P6 into REPRODUCED)
    for a in ("V1", "V4", "PFC"):
        res["areas"][a]["E"]["GO"]["unit_prev_20ms"]["pct_any"]["mean"] = 5.0
        res["areas"][a]["E"]["LO"]["unit_prev_20ms"]["pct_any"]["mean"] = 70.0
    res["areas"]["PFC"]["E"]["GO"]["pop_cluster_perm"]["sig"] = False
    res["areas"]["PFC"]["E"]["GO"]["raw_hz"]["mean"] = -0.10
    grades = grade_p1_to_p10(res)
    assert grades["P5"]["grade"] == "FAILED"
    assert grades["P6"]["grade"] == "FAILED"
    assert grades["P6"]["note"] == "unestablished_population_go"
    assert grades["P7"]["grade"] == "INCONCLUSIVE"
    assert grades["P7"]["note"] == "unestablished_population_go"
    assert grades["P9"]["grade"] == "INCONCLUSIVE"
    assert grades["P9"]["note"] == "unestablished_pfc_e_go"


def test_exact_cascade_trace_timestep_invariance_and_iti() -> None:
    """Verify closed-form 2-stage cascade is invariant across dt in {2.0, 1.0, 0.5} ms and 2.0 s ITI."""
    z1_0 = np.zeros_like(C3_TAU1_NP)
    z2_0 = np.zeros_like(C3_TAU2_NP)
    drv = np.zeros_like(C3_TAU1_NP)
    drv[: len(drv) // 2] = 0.70

    # 1) Active drive for 0.50 s comparing dt = 2.0, 1.0, 0.5 ms
    results = {}
    for dt_ms in (2.0, 1.0, 0.5):
        dt_s = dt_ms * 1e-3
        n_steps = int(round(0.50 / dt_s))
        z1, z2 = z1_0.copy(), z2_0.copy()
        for _ in range(n_steps):
            z1, z2 = exact_cascade_trace_step_np(z1, z2, drv, dt_s, clip_bounds=None)
        results[dt_ms] = (z1, z2)

    # Single-step closed-form reference over 0.50 s
    z1_ref, z2_ref = exact_cascade_trace_step_np(z1_0, z2_0, drv, 0.50, clip_bounds=None)
    for dt_ms, (z1, z2) in results.items():
        assert np.max(np.abs(z1 - z1_ref)) < 1e-6, f"z1 drift at dt={dt_ms} ms"
        assert np.max(np.abs(z2 - z2_ref)) < 1e-6, f"z2 drift at dt={dt_ms} ms"

    # 2) Continuous 2.0 s ITI decay (drv=0): exact single-step matches 1000 x 2 ms substeps
    z1_iti_ref, z2_iti_ref = exact_cascade_trace_step_np(z1_ref, z2_ref, np.zeros_like(drv), 2.0, clip_bounds=None)
    z1_s, z2_s = z1_ref.copy(), z2_ref.copy()
    for _ in range(1000):
        z1_s, z2_s = exact_cascade_trace_step_np(z1_s, z2_s, np.zeros_like(drv), 0.002, clip_bounds=None)
    assert np.max(np.abs(z1_s - z1_iti_ref)) < 1e-6
    assert np.max(np.abs(z2_s - z2_iti_ref)) < 1e-6

    # 3) Boundedness and non-empty RBF features under repeated stimulation
    z1, z2 = z1_0.copy(), z2_0.copy()
    for _ in range(4):
        z1, z2 = exact_cascade_trace_step_np(z1, z2, drv, 0.35, clip_bounds=(0.0, 1.0))
        z1, z2 = exact_cascade_trace_step_np(z1, z2, np.zeros_like(drv), 0.65, clip_bounds=(0.0, 1.0))
    assert np.all((z1 >= 0.0) & (z1 <= 1.0))
    assert np.all((z2 >= 0.0) & (z2 <= 1.0))
    h = cascade_rbf_features_np(z2)
    assert np.linalg.norm(h) > 0.0


def test_block4_block5_block6_receipt_invariants() -> None:
    """Verify causal, firewall, seed-lock, and mechanistic double-dissociation invariants (Blocks 4-6)."""
    b4 = json.loads((RESULTS / "fixation_glo_block4_localization_v1.json").read_text(encoding="utf-8"))
    b5 = json.loads((RESULTS / "fixation_glo_block5_screen_v1.json").read_text(encoding="utf-8"))
    b6 = json.loads((RESULTS / "fixation_glo_block6_replication_v1.json").read_text(encoding="utf-8"))

    for d in (b4, b5, b6):
        assert d["seed_2026_executed"] is False
        assert d["zero_omissions_verified"] is True
        assert d["zero_u_ab_oracle_in_pfc"] is True
        assert d["v4_direct_bypass"] == 0.0
        assert d["use_is_stim_flag"] is False
        assert d["k_v_neural_arms"] == 0.0
        assert d["paired_plasticity_control"] is True
        seeds = d.get("dev_seeds_8") or d.get("dev_seeds_screen")
        assert 2026 not in seeds

    assert b4["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert b6["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert b5["selected_winner"] == "B5_B_Cascade_Only"
    assert b6["selected_winner_from_block5"] == "B5_B_Cascade_Only"

    # Block 4 conductance-matched No_STD collapses V1 & V4 LO while matching firing rates
    cm4 = b4["block4_5_no_std_conductance_matched"]["No_STD_ConductanceMatched"]
    assert cm4["LO_E_hz"]["V1"]["mean"] < 0.0
    assert cm4["LO_E_hz"]["V4"]["mean"] < 0.0
    assert cm4["mean_rates_hz_p4"]["V4"]["E"] < 10.0

    # Block 6 valid grades & double dissociation (Intact vs Static_W_pred & SingleStage_Trace_Control)
    for aname, adata in b6["arms"].items():
        grades = adata["evaluation"]["proposition_grades"]
        assert set(grades.keys()) == {f"P{i}" for i in range(1, 11)}
        for gd in grades.values():
            assert gd["grade"] in VALID_GRADES

    intact = b6["arms"]["M_Block6_Intact"]["evaluation"]
    static = b6["arms"]["Static_W_pred"]["evaluation"]
    single = b6["arms"]["SingleStage_Trace_Control"]["evaluation"]
    assert intact["proposition_grades"]["P5"]["grade"] == "REPRODUCED"
    assert intact["areas"]["PFC"]["E"]["GO"]["raw_hz"]["mean"] > 0.5
    assert intact["calibrated_null_go_prev"]["PFC"]["excess_over_null_pct_any"]["mean"] > 5.0
    assert static["proposition_grades"]["P5"]["grade"] == "FAILED"
    assert static["areas"]["PFC"]["E"]["GO"]["raw_hz"]["mean"] < 0.0
    assert single["proposition_grades"]["P5"]["grade"] == "FAILED"
    assert single["areas"]["PFC"]["E"]["GO"]["raw_hz"]["mean"] < 0.0
    # LO preserved across both Static_W_pred and SingleStage_Trace_Control
    assert static["proposition_grades"]["P1"]["grade"] == "REPRODUCED"
    assert single["proposition_grades"]["P1"]["grade"] == "REPRODUCED"


def test_cascade_equal_tau_limit_and_continuity() -> None:
    """Verify exact alpha-function limit, continuity across tau2 == tau1, and dt invariance."""
    z1_0 = np.full_like(C3_TAU1_NP, 0.45)
    z2_0 = np.zeros_like(C3_TAU1_NP)
    zeros = np.zeros_like(C3_TAU1_NP)

    # 1) Exact analytical alpha-function match for drv=0, z2_0=0, tau2=tau1
    for dt_s in (0.002, 0.35, 2.0):
        z1, z2 = exact_cascade_trace_step_np(
            z1_0, z2_0, zeros, dt_s, tau1_s=C3_TAU1_NP, tau2_s=C3_TAU1_NP, clip_bounds=None
        )
        z1_ref = z1_0 * np.exp(-dt_s / C3_TAU1_NP)
        z2_ref = C3_BETA * dt_s * np.exp(-dt_s / C3_TAU1_NP) * z1_0
        assert np.max(np.abs(z1 - z1_ref)) < 1e-12
        assert np.max(np.abs(z2 - z2_ref)) < 1e-12

    # 2) Continuity across tau2/tau1 in (1-1e-7, 1, 1+1e-7) under active drive
    drv = np.full_like(C3_TAU1_NP, 0.70)
    z1_eq, z2_eq = exact_cascade_trace_step_np(
        z1_0, z2_0, drv, 0.50, tau1_s=C3_TAU1_NP, tau2_s=C3_TAU1_NP, clip_bounds=None
    )
    for mult in (1.0 - 1e-7, 1.0 + 1e-7):
        z1_m, z2_m = exact_cascade_trace_step_np(
            z1_0, z2_0, drv, 0.50, tau1_s=C3_TAU1_NP, tau2_s=C3_TAU1_NP * mult, clip_bounds=None
        )
        assert np.max(np.abs(z1_m - z1_eq)) < 1e-6
        assert np.max(np.abs(z2_m - z2_eq)) < 1e-6

    # 3) Timestep-subdivision invariance at tau2 == tau1 (dt = 2.0, 1.0, 0.5 ms)
    for dt_ms in (2.0, 1.0, 0.5):
        dt_s = dt_ms * 1e-3
        z1, z2 = z1_0.copy(), z2_0.copy()
        for _ in range(int(round(0.50 / dt_s))):
            z1, z2 = exact_cascade_trace_step_np(
                z1, z2, drv, dt_s, tau1_s=C3_TAU1_NP, tau2_s=C3_TAU1_NP, clip_bounds=None
            )
        assert np.max(np.abs(z1 - z1_eq)) < 1e-6
        assert np.max(np.abs(z2 - z2_eq)) < 1e-6

    # 4) Impulse peak time continuity at equal tau
    tp_eq = cascade_impulse_peak_time_s(C3_TAU1_NP, C3_TAU1_NP)
    tp_lo = cascade_impulse_peak_time_s(C3_TAU1_NP, C3_TAU1_NP * (1.0 - 1e-6))
    tp_hi = cascade_impulse_peak_time_s(C3_TAU1_NP, C3_TAU1_NP * (1.0 + 1e-6))
    assert np.allclose(tp_eq, C3_TAU1_NP)
    assert np.max(np.abs(tp_lo - tp_eq)) < 1e-4
    assert np.max(np.abs(tp_hi - tp_eq)) < 1e-4


def test_block7_receipt_invariants() -> None:
    """Verify Block 7 causal, firewall, parity, rate-matched No-STD, and factorial invariants."""
    ca = json.loads((RESULTS / "fixation_glo_block7_cascade_analysis_v1.json").read_text(encoding="utf-8"))
    p1 = json.loads((RESULTS / "fixation_glo_block7_part1_mechanisms_v1.json").read_text(encoding="utf-8"))
    p2 = json.loads((RESULTS / "fixation_glo_block7_part2_factorial_fb_v1.json").read_text(encoding="utf-8"))

    assert len(ca["ratio_sweep_tau2_over_tau1"]) == 8
    for d in (p1, p2):
        assert d["seed_2026_executed"] is False
        assert d["zero_omissions_verified"] is True
        assert d["zero_u_ab_oracle_in_pfc"] is True
        assert d["v4_direct_bypass"] == 0.0
        assert d["use_is_stim_flag"] is False
        assert d["k_v_neural_arms"] == 0.0
        assert d["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

    # Exact zero-drift parity vs Block 6
    for k, v in p1["parity_B5_B_vs_Block6"].items():
        assert abs(v) < 1e-6, f"Parity drift {k}={v}"

    # B5_D has 0 FAILED grades across P1-P10 and positive V1 S-M
    b5d_ev = p1["arms"]["B5_D_Cascade_DualSign_V1Laminar"]["evaluation"]
    assert all(g["grade"] != "FAILED" for g in b5d_ev["proposition_grades"].values())
    assert b5d_ev["areas"]["V1"]["laminar_contrasts"]["LO_S_minus_M"]["mean"] > 0.0

    # Part 2 physiological operating-point check (fixes Block 6 P4-only rate confound)
    op = p2["operating_points_2x2"]
    assert op["STD-_Ctx+"]["V4"]["E"] < 10.0
    assert op["STD-_Ctx+"]["PFC"]["E"] < 15.0
    # 2x2 factorial double dissociation: STD drives V1/V4 LO, Context drives PFC GO
    fac = p2["factorial_std_x_context"]
    assert fac["V1_LO"]["cells_mean"]["STD+_Ctx+"] > 1.0
    assert fac["V1_LO"]["cells_mean"]["STD-_Ctx+"] < 0.0
    assert fac["PFC_GO"]["cells_mean"]["STD+_Ctx+"] > 0.5
    assert fac["PFC_GO"]["cells_mean"]["STD-_Ctx+"] > 1.5
    assert fac["PFC_GO"]["cells_mean"]["STD-_Ctx-"] < 0.2
    assert set(p2["paired_feedback_ablations"].keys()) == {
        "B5_B_Intact_minus_Ablate_PFC_to_V4",
        "B5_B_Intact_minus_Ablate_V4_to_V1",
        "B5_C_Intact_minus_Ablate_PFC_to_V4",
        "B5_C_Intact_minus_Ablate_V4_to_V1",
    }


def test_block8_receipt_invariants() -> None:
    """Verify Block 8 selection, admissibility, double dissociation, and confirm-seed lock."""
    scr = json.loads((RESULTS / "fixation_glo_block8_screen_v1.json").read_text(encoding="utf-8"))
    qual = json.loads((RESULTS / "fixation_glo_block8_qualification_v1.json").read_text(encoding="utf-8"))

    for d in (scr, qual):
        assert d["seed_2026_executed"] is False
        assert d["zero_omissions_verified"] is True
        assert d["zero_u_ab_oracle_in_pfc"] is True
        assert d["v4_direct_bypass"] == 0.0
        assert d["use_is_stim_flag"] is False
        assert d["k_v_neural_arms"] == 0.0

    assert qual["fresh_confirmation_executed"] is False
    assert qual["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert scr["selected_winner"] == "B8_A_GainMatched_DualSign"
    assert qual["selected_winner"] == "B8_A_GainMatched_DualSign"

    mc = qual["master_comparison_p1_to_p10"]
    assert set(mc.keys()) == {
        "B5_B_Cascade_Only",
        "M_Block8_Selected",
        "B5_C_Cascade_DualSign_PE",
        "B5_D_Cascade_DualSign_V1Laminar",
    }
    assert mc["M_Block8_Selected"]["physiological_admissible"] is True
    assert mc["M_Block8_Selected"]["grade_counts"]["REPRODUCED"] == 6
    assert mc["M_Block8_Selected"]["PFC_tgt_dP4_hz"] < 30.0
    assert mc["M_Block8_Selected"]["V1_GO_obs_pct"] <= 2.0
    assert mc["B5_C_Cascade_DualSign_PE"]["physiological_admissible"] is False
    assert mc["B5_D_Cascade_DualSign_V1Laminar"]["physiological_admissible"] is False

    # 2x2 factorial double dissociation at physiological operating points
    op = qual["operating_points_2x2"]
    assert op["STD-_Ctx+"]["V4"]["E"] < 10.0
    assert op["STD-_Ctx+"]["PFC"]["E"] < 15.0
    fac = qual["factorial_std_x_context"]
    assert fac["V1_LO"]["cells_mean"]["STD+_Ctx+"] > 1.0
    assert fac["V1_LO"]["cells_mean"]["STD-_Ctx+"] < 0.0
    assert fac["PFC_GO"]["cells_mean"]["STD+_Ctx+"] > 1.0
    assert fac["PFC_GO"]["cells_mean"]["STD+_Ctx-"] < 0.1
    assert fac["PFC_GO"]["cells_mean"]["STD-_Ctx+"] > 2.0
    assert fac["PFC_GO"]["cells_mean"]["STD-_Ctx-"] < 0.1


def test_prospective_confirm_script_guards_and_spec_alignment() -> None:
    """Verify frozen confirmation script interlocks & seed isolation without running GPU/seeds."""
    import sys

    import pytest

    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_fixation_glo_prospective_confirm_v1 as conf  # noqa: E402

    assert conf.CONF_SEEDS_8 == [2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034]
    assert 2026 not in conf.CONF_SEEDS_8
    assert set(conf.CONF_SEEDS_8).isdisjoint(set(conf.DEV_SEEDS_8))
    assert conf.FROZEN_CONF_R["use_cascade"] is True
    assert conf.FROZEN_CONF_R["use_dual_sign_pe"] is True
    assert conf.FROZEN_CONF_R["err_pfc_gain"] == 0.70
    assert conf.FROZEN_CONF_W == {}
    assert conf.OUT_JSON.exists(), "Archived single-shot confirmation receipt must exist"
    with pytest.raises(RuntimeError, match="REFUSED"):
        conf._check_owner_gate(False, conf.OUT_JSON)
    # Permanent retirement interlock: even WITH owner flag, re-execution MUST be refused
    with pytest.raises(RuntimeError, match="REFUSED"):
        conf._check_owner_gate(True, conf.OUT_JSON)


def test_prospective_confirm_receipt_invariants() -> None:
    """Verify archived single-shot CONF_SEEDS_8 receipt metadata, retirement, and completeness."""
    c = json.loads((RESULTS / "fixation_glo_prospective_confirm_v1.json").read_text(encoding="utf-8"))
    assert c["baseline_sha"] == "01c4a7e94956a979ffb49e3f8eadfa213b66ffc6"
    assert c["selected_architecture"] == "B8_A_GainMatched_DualSign"
    assert c["conf_seeds_8"] == [2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034]
    assert c["confirmation_seeds_permanently_retired"] is True
    assert c["seed_2026_executed"] is False
    assert c["zero_omissions_verified"] is True
    assert c["zero_u_ab_oracle_in_pfc"] is True
    assert c["v4_direct_bypass"] == 0.0
    assert c["use_is_stim_flag"] is False
    assert c["k_v_neural_arms"] == 0.0
    assert c["paired_plasticity_control"] is True
    assert c["primary_inferential_unit"] == "independent_network_seed_n8"
    assert c["physiological_admissible"] is True
    assert all(c["admissibility_checks"].values())
    assert set(c["arms"].keys()) == {
        "M_Confirm_Selected",
        "M_Confirm_StaticW",
        "M_Confirm_NoSTD_P1P4Matched",
        "M_Confirm_NoSTD_P1P4Matched_StaticW",
        "M_Confirm_Ablate_PFC_to_V4_FB",
        "M_Confirm_Ablate_V4_to_V1_FB",
    }
    for adata in c["arms"].values():
        grades = adata["evaluation"]["proposition_grades"]
        assert set(grades.keys()) == {f"P{i}" for i in range(1, 11)}
        for gd in grades.values():
            assert gd["grade"] in VALID_GRADES
    assert set(c["factorial_std_x_context"].keys()) == {"V1_LO", "V4_LO", "PFC_LO", "PFC_GO", "PFC_GO_exc_pct"}
    for tag in ("Confirm_Intact_minus_Ablate_PFC_to_V4", "Confirm_Intact_minus_Ablate_V4_to_V1"):
        assert len(c["paired_feedback_ablations"][tag]) == 10
    # Operating-point preservation in P1..P4 matched No-STD arms
    op = c["operating_points_2x2"]
    assert op["STD-_Ctx+"]["V4"]["E"] < 10.0
    assert op["STD-_Ctx+"]["PFC"]["E"] < 15.0


def test_blocks9_10_11_receipt_invariants() -> None:
    """Verify Blocks 9-11 causal mediation, predictions, and identifiability receipts."""
    b9 = json.loads((RESULTS / "fixation_glo_block9_mediation_v1.json").read_text(encoding="utf-8"))
    b10 = json.loads((RESULTS / "fixation_glo_block10_predictions_v1.json").read_text(encoding="utf-8"))
    b11 = json.loads((RESULTS / "fixation_glo_block11_identifiability_v1.json").read_text(encoding="utf-8"))

    for d in (b9, b10, b11):
        assert d["seed_2026_executed"] is False
        assert d["conf_seeds_executed"] is False
    for d in (b9, b10):
        assert d["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
        assert d["zero_omissions_verified"] is True
        assert d["zero_u_ab_oracle_in_pfc"] is True
        assert d["v4_direct_bypass"] == 0.0
        assert d["use_is_stim_flag"] is False
        assert d["k_v_neural_arms"] == 0.0

    # Block 9: exact parity & indirect mediation dominates direct operating-point effect
    assert abs(b9["parity_C11_vs_Block8_PFC_GO_hz"]) < 1e-3
    mg = b9["mediation_decomposition"]["PFC_GO_hz"]
    assert mg["Total_STD_effect"]["mean"] < -1.0
    assert mg["Indirect_drive_at_STD_circuit"]["mean"] < -1.0
    assert abs(mg["Direct_op_point_at_STD_drive"]["mean"]) < 0.2

    # Block 10: all 9 conditions present; P-D paradoxical inversion holds
    sp = b10["part10b_spiking_conditions"]
    assert len(sp) == 9
    assert sp["P_D_FastSTD"]["LO_hz"]["V1"]["mean"] < 0.5
    assert sp["P_D_SlowSTD"]["LO_hz"]["V1"]["mean"] > 3.0
    assert sp["P_D_FastSTD"]["GO_hz"]["PFC"]["mean"] > sp["Nominal"]["GO_hz"]["PFC"]["mean"]
    assert sp["P_D_SlowSTD"]["GO_hz"]["PFC"]["mean"] < 0.2

    # Block 11: D3 strictly improves rank, condition number, logdet, and bounded params over D0
    d0, d3 = b11["designs"]["D0_NominalOnly"], b11["designs"]["D3_Greedy_DOptimal_4Cond"]
    assert d3["rank"] > d0["rank"]
    assert d3["log_det_fim"] > d0["log_det_fim"] + 20.0
    assert d3["condition_number"] < d0["condition_number"] * 1e-4
    n_id_d0 = sum(1 for v in b11["profile_loss_D0"].values() if v["identifiable_95"])
    n_id_d3 = sum(1 for v in b11["profile_loss_D3"].values() if v["identifiable_95"])
    assert n_id_d0 == 0 and n_id_d3 >= 2


def test_prediction_battery_helpers_and_interlocks(tmp_path: Path) -> None:
    """Verify stratified generator, Holm/BH, seed-aware U-1, OOS U-2, and fail-closed runner."""
    import sys
    import pytest

    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from jomission.fixation_boat.glo_prediction_battery import (
        benjamini_hochberg_fdr,
        evaluate_unseen_generalization,
        generate_stratified_nrep_seqs,
        holm_bonferroni_adjust,
        seed_aware_overlap_law,
    )
    import run_fixation_glo_block10_predictions_confirm_v1 as pconf

    # Exact stratified 80/20 main and 50/50 ctrl counts, zero omissions (tokens in {0, 1})
    seeds = [2018, 2019, 2020, 2021]
    main_s = generate_stratified_nrep_seqs(seeds, "main", 100, 4, 123, lo_prob=0.80)
    ctrl_s = generate_stratified_nrep_seqs(seeds, "ctrl", 80, 4, 456)
    assert set(np.unique(main_s)).issubset({0, 1})
    assert set(np.unique(ctrl_s)).issubset({0, 1})
    for si in range(len(seeds)):
        dev_tok = 1 if si % 2 == 0 else 0
        assert int(np.sum(main_s[:, si, -1] == dev_tok)) == 80
        assert int(np.sum(ctrl_s[:, si, -1] == dev_tok)) == 40

    # Holm-Bonferroni & Benjamini-Hochberg exact values
    pvals = {"a": 0.0078125, "b": 0.015625, "c": 0.25}
    h = holm_bonferroni_adjust(pvals)
    q = benjamini_hochberg_fdr(pvals)
    assert abs(h["a"] - 3 * 0.0078125) < 1e-12
    assert abs(h["b"] - 2 * 0.015625) < 1e-12
    assert abs(h["c"] - 0.25) < 1e-12
    assert abs(q["a"] - 0.0234375) < 1e-12
    assert abs(q["b"] - 0.0234375) < 1e-12
    assert abs(q["c"] - 0.25) < 1e-12

    # Seed-aware U-1 & unseen OOS U-2 on synthetic linear data
    rep_c = ["C1", "C2", "C3", "C4", "C5"]
    uns_c = ["U1", "U2"]
    cos_vals = {"C1": 0.2, "C2": 0.4, "C3": 0.6, "C4": 0.8, "C5": 0.9, "U1": 0.3, "U2": 0.7}
    synth: dict = {}
    for nm, cv in cos_vals.items():
        cs = [cv + 0.01 * (s - 3.5) for s in range(8)]
        gs = [3.0 - 3.0 * x for x in cs]
        synth[nm] = {
            "cos_h_pen_fin": {"per_seed": cs, "mean": float(np.mean(cs))},
            "GO_hz": {"PFC": {"per_seed": gs, "mean": float(np.mean(gs)), "exact_sign_flip_p_two_sided": 0.0078125}},
            "LO_hz": {"V1": {"per_seed": [1.0] * 8, "mean": 1.0}},
        }
    u1 = seed_aware_overlap_law(synth, rep_c)
    assert u1["seed_level_pearson_r"]["mean"] < -0.99
    assert u1["loco_sensitivity"]["loco_r2"] > 0.99
    u2 = evaluate_unseen_generalization(synth, rep_c, uns_c)
    assert u2["oos_rmse_hz"] < 1e-6

    # Fail-closed interlocks
    assert pconf.PRED_CONF_SEEDS_8 == [2035, 2036, 2037, 2038, 2039, 2040, 2041, 2042]
    pconf.validate_seed_disjointness(pconf.PRED_CONF_SEEDS_8)
    for bad in ([2026], [2018], [2027], [2034]):
        with pytest.raises(ValueError, match="Forbidden"):
            pconf.validate_seed_disjointness(bad)
    with pytest.raises(SystemExit):
        pconf.validate_single_shot_interlocks(authorized=False, tier="2", out_path=tmp_path / "new.json")
    existing = tmp_path / "exists.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        pconf.validate_single_shot_interlocks(authorized=True, tier="2", out_path=existing)
    assert pconf.OUT_JSON.exists(), "Single-shot PRED_CONF_SEEDS_8 receipt must exist after owner-authorized run"
    # Permanent retirement interlock: even WITH owner flag, re-execution MUST be refused
    with pytest.raises(SystemExit):
        pconf.validate_single_shot_interlocks(authorized=True, tier="2", out_path=pconf.OUT_JSON)


def test_block10_predictions_confirm_receipt_invariants() -> None:
    """Verify archived single-shot PRED_CONF_SEEDS_8 Tier 2 receipt metadata & retirement."""
    d = json.loads((RESULTS / "fixation_glo_block10_predictions_confirm_v1.json").read_text(encoding="utf-8"))
    assert d["baseline_sha"] == "6079d43eacdf8c1ba2196b0cc743c32d668a4d61"
    assert d["selected_architecture"] == "B8_A_GainMatched_DualSign"
    assert d["tier"] == "2"
    assert d["pred_conf_seeds_8"] == [2035, 2036, 2037, 2038, 2039, 2040, 2041, 2042]
    assert d["pred_conf_seeds_permanently_retired"] is True
    assert d["seed_2026_executed"] is False
    assert d["conf_seeds_executed"] is False
    assert d["zero_omissions_verified"] is True
    assert d["zero_u_ab_oracle_in_pfc"] is True
    assert d["v4_direct_bypass"] == 0.0
    assert d["use_is_stim_flag"] is False
    assert d["k_v_neural_arms"] == 0.0
    assert d["primary_inferential_unit"] == "independent_network_seed_n8"
    assert d["admissibility"]["all_pass"] is True
    assert len(d["replication_conditions"]) == 9
    assert len(d["unseen_generalization_conditions"]) == 3
    grades = d["prediction_grades"]
    for key in ("P_A", "P_B", "P_C", "P_D", "U_1", "U_2"):
        assert grades[key] in {"CONFIRMED", "UNCONFIRMED", "FALSIFIED"}
    assert d["multiplicity"]["n_primary_contrasts"] == 13


def test_block10_seedaware_qual_receipt_invariants() -> None:
    """Verify DEV_SEEDS_8 seed-aware qualification receipt and hard boundaries."""
    d = json.loads((RESULTS / "fixation_glo_block10_seedaware_qual_v1.json").read_text(encoding="utf-8"))
    assert d["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert d["seed_2026_executed"] is False
    assert d["conf_seeds_executed"] is False
    assert d["pred_conf_seeds_executed"] is False
    assert d["unseen_perturbations_executed"] is False
    assert d["zero_omissions_verified"] is True
    assert d["zero_u_ab_oracle_in_pfc"] is True
    assert d["v4_direct_bypass"] == 0.0
    assert d["use_is_stim_flag"] is False
    assert d["k_v_neural_arms"] == 0.0
    assert d["admissibility"]["all_pass"] is True
    assert len(d["conditions"]) == 9
    u1 = d["seed_aware_overlap_law_U1"]
    assert u1["seed_level_pearson_r"]["exact_sign_flip_p_two_sided"] < 0.05
    assert u1["seed_level_spearman_rho"]["exact_sign_flip_p_two_sided"] < 0.05
    assert u1["seed_level_spearman_rho"]["mean"] < -0.60
    assert u1["loco_sensitivity"]["loco_r2"] > 0.50
    for fam, pmap in d["multiplicity"]["within_family_holm_p_sf"].items():
        if fam == "P_A":
            assert pmap["FastSOA_minus_Nom_V1_LO"] < 0.05
            assert pmap["Nom_minus_SlowSOA_PFC_GO"] < 0.05
        else:
            assert all(v < 0.05 for v in pmap.values())


def test_fixation_glo_freeze_provenance_manifest() -> None:
    """Verify SHA-256 checksums, byte sizes, holds, and preserved limits in freeze manifest."""
    import hashlib

    mpath = ROOT / "works" / "fixation-glo" / "paper" / "FREEZE_PROVENANCE_MANIFEST_V1.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    assert m["freeze_baseline_sha"] == "02a5072489ca9be520b20111fa1a6f3951ff8b60"
    assert m["programme_status"] == "SCIENTIFIC_CONTENT_FROZEN_PUBLICATION_PREPARATION"
    assert m["pdf_correspondence_verified"] is True
    assert m["pdf_verification"]["unresolved_refs_or_citations"] == 0
    assert m["pdf_verification"]["blank_author_date"] is True
    assert m["prediction_endpoints_confirmed_vs_unconfirmed"]["P_D"] == "UNCONFIRMED"
    assert m["holds"]["omission_firewall"] == "LOCKED"
    assert m["holds"]["fixation_oglo"] == "LOCKED"
    assert m["holds"]["author_metadata_blank"] is True
    assert m["holds"]["main_promotion_authorized"] is False
    assert m["holds"]["publication_authorized"] is False
    assert m["future_research_opportunities"][0]["id"] == "FUTURE-GLO-NONLINEAR-JOINT-AMP"
    assert m["future_research_opportunities"][0]["blocking_current_manuscript"] is False
    assert len(m["artifacts"]) == 25
    for rel, meta in m["artifacts"].items():
        p = ROOT / rel
        if not p.exists() and rel.startswith("paper/jomission_fixation_glo_v2_wx/"):
            p = ROOT / rel.replace("paper/jomission_fixation_glo_v2_wx/", "works/fixation-glo/paper/", 1)
        assert p.exists(), f"Missing frozen artifact: {rel}"
        raw = p.read_bytes()
        assert len(raw) == meta["bytes"], f"Byte mismatch on {rel}"
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"], f"SHA-256 mismatch on {rel}"
