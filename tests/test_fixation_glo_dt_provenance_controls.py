"""Tests for Fixation-GLO timestep-invariance, learning provenance, and matched-local-history controls."""
from __future__ import annotations

import json
import math
import pathlib

import pytest

from jomission.fixation_boat.glo_dt_invariant_qualification import (
    analytical_baseline_subtraction_check,
    analytical_conductance_integral_check,
    audit_learning_signal_provenance,
    phi_step_avg,
    simulate_3area_invariant,
)
from jomission.fixation_boat.glo_hierarchy_audit import guard_seed

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_dt_provenance_controls_v1.json"


def test_hard_locks_and_analytical_oracles() -> None:
    with pytest.raises(RuntimeError, match="Seed 2026"):
        guard_seed(2026)
    with pytest.raises(RuntimeError, match="OMISSION FIREWALL"):
        simulate_3area_invariant([[("A", "A", "A", "X")]], "westerberg_xiong_500ms", seeds=[2018])

    # 1. Step-averaged conductance integral oracle
    cond = analytical_conductance_integral_check(tau_ms=5.0, w=0.22)
    for dt_k, row in cond["by_dt"].items():
        assert row["repaired_rel_err"] < 1e-5, dt_k
    assert cond["by_dt"]["dt_2.00ms"]["legacy_pre_over_post_distortion"] > 1.45

    # 2. Baseline-subtraction Jensen-bias oracle
    base = analytical_baseline_subtraction_check(rate_hz=5.0, r_base_hz=5.0, r_scale_hz=8.0)
    for dt_k, row in base["by_dt"].items():
        assert row["repaired_post_baseline_at_mean"] == 0.0, dt_k
        assert row["legacy_jensen_biased_mean"] > 0.50, dt_k

    # 3. Learning-signal provenance ledger
    prov = audit_learning_signal_provenance()
    assert prov["privileged_global_deviance_label_used"] is False
    assert prov["privileged_sequence_identity_label_used"] is False
    assert prov["privileged_block_type_label_used"] is False
    assert prov["direct_u_ab_in_pfc_used"] is False

    # 4. phi_step_avg limit -> 1 as dt -> 0
    assert math.isclose(phi_step_avg(1e-4, 5.0), 1.0, rel_tol=1e-4)


def test_fixation_glo_dt_provenance_controls_receipt() -> None:
    assert OUT_JSON.exists(), "fixation_glo_dt_provenance_controls_v1.json missing"
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "fixation_glo_dt_provenance_controls_v1"
    assert d["dev_seeds_used"] == [2018, 2019, 2020, 2021]
    assert 2026 not in d["dev_seeds_used"]
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0
    assert d["zero_u_ab_oracle_in_pfc"] is True
    assert d["zero_per_dt_retuning"] is True

    # Block 2: matched-seed dt = 2.0, 1.0, 0.5 ms
    b2 = d["block2_matched_seed_dt_convergence"]
    for group in ("repaired_spiking_v4m", "repaired_u_ab_direct", "legacy_spiking_v4m_baseline"):
        by_dt = b2[group]["by_dt"]
        for dt_k in ("dt_2.0ms", "dt_1.0ms", "dt_0.5ms"):
            assert dt_k in by_dt
            for r_k, r_v in by_dt[dt_k]["mean_rates_hz"].items():
                assert math.isfinite(r_v) and 0.5 <= r_v <= 80.0, (group, dt_k, r_k, r_v)
            for ar in ("PFC", "V4", "V1"):
                g_val = by_dt[dt_k]["areas"][ar]["E_GO_hz"]
                val = g_val["mean"] if isinstance(g_val, dict) else g_val
                assert math.isfinite(val), (group, dt_k, ar)

    # Repaired spiking_v4m preserves positive hierarchical GO across ALL 3 timesteps
    rep_sum = b2["repaired_spiking_v4m"]["convergence_summary"]
    for dt_k in ("dt_2.0", "dt_1.0", "dt_0.5"):
        assert rep_sum["PFC_E_GO_hz"][dt_k] > 0.0, dt_k
        assert rep_sum["V4_E_GO_hz"][dt_k] > 0.0, dt_k
        assert rep_sum["V1_E_GO_hz"][dt_k] > 0.0, dt_k

    # Block 3: causal ablations & self-gated control at dt=1.0ms
    b3 = d["block3_causal_ablations_and_self_gated_dt1p0ms"]
    for arm_k in (
        "repaired_spiking_v4m_plastic_dt1p0ms",
        "repaired_spiking_v4m_static_dt1p0ms",
        "repaired_spiking_v4m_ablate_pfc_v4_fb_dt1p0ms",
        "repaired_spiking_v4m_ablate_v4_v1_fb_dt1p0ms",
        "repaired_spiking_v4m_self_gated_no_is_stim_dt1p0ms",
    ):
        assert arm_k in b3
        for ar in ("PFC", "V4", "V1"):
            assert math.isfinite(b3[arm_k]["areas"][ar]["E_GO_hz"]["mean"])

    # Block 4: matched-local-history global-regularity control
    b4 = d["block4_matched_local_history_regularity_control"]
    for mode_k in ("plastic_M1_vs_M2", "static_M1_vs_M2"):
        for ar in ("PFC", "V4", "V1"):
            for mk in (
                "AAAA_global_dev_minus_std_hz",
                "AAAA_XG_minus_G_hz",
                "AAAA_preceding_AAAB_matched_hz",
                "AAAB_global_dev_minus_std_hz",
            ):
                assert math.isfinite(b4[mode_k][ar][mk]["mean"]), (mode_k, ar, mk)

    # Block 4b: channel-selectivity & p4_only vs p4_minus_p3 diagnosis
    b4b = d["block4b_channel_selectivity_diagnosis"]
    for mode_k in ("spiking_v4_m_invariant", "u_ab_direct_invariant"):
        assert mode_k in b4b
        for span_k in ("p4_minus_p3", "p4_only"):
            for ar in ("PFC", "V4", "V1"):
                for mk in ("AAAA_global_dev_minus_std_hz", "AAAB_global_dev_minus_std_hz"):
                    assert math.isfinite(b4b[mode_k][span_k][ar][mk]["mean"]), (mode_k, span_k, ar, mk)
        ch = b4b[mode_k]["slot4_channel_diagnostics"]
        assert ch["M1_AAAA_dev"]["feature_selectivity_A_vs_B"] > 0.5
        assert ch["M2_AAAB_dev"]["feature_selectivity_A_vs_B"] < -0.5
