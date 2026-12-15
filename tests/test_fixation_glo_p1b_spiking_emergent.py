"""Unit and contract tests for Fixation GLO P1-B GPU-vectorized spiking LIF emergent context."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P1B_MECHANISTIC_RESOLUTION_2026-12-14.md"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p1b_spiking_emergent_v1.json"
FIG_PATH = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures" / "fig_p1b_glo_spiking_emergent_and_latency_crossover.png"


def test_fixation_glo_p1b_receipt_and_locks() -> None:
    assert SPEC_PATH.exists()
    assert OUT_JSON.exists(), "Fixation GLO P1-B production JSON missing"
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "fixation_glo_p1b_spiking_emergent_v1"
    assert d["pre_sealed_spec_sha256"] == hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()

    # Hard locks
    assert d["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert 2026 not in d["dev_seeds_8"]
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0

    # Dual Westerberg-Xiong protocols
    for pname in ("westerberg_xiong_500ms", "canonical_531ms"):
        assert pname in d["dual_protocol_westerberg_xiong"]
        p = d["dual_protocol_westerberg_xiong"][pname]
        for pop_r in p["mean_rates_hz"].values():
            assert 2.0 <= pop_r <= 80.0
        for key in ("V1_E_LO", "H_E_GO", "V1_E_GO"):
            assert math.isfinite(p[key]["mean"])
            assert len(p[key]["per_seed_deltas"]) == 8

    # De-confounded 8x8 reversal + ablations
    rev = d["deconfounded_8x8_reversal_and_ablations"]
    m2 = rev["M2_spiking_emergent"]
    m3c = rev["M3c_static_control"]
    fb0 = rev["M2_topdown_fb_ablated"]
    assert m2["counterbalanced_go_minus_std_hz"]["mean"] > m3c["counterbalanced_go_minus_std_hz"]["mean"]
    assert m2["cross_epoch_pop_sign_cv"]["mean"] > 0.0
    assert abs(fb0["v1_late_120_500ms_go_hz"]["mean"]) < abs(m2["v1_late_120_500ms_go_hz"]["mean"])

    # ED7 LO deviance probability scaling & T2 compatibility
    ed7 = d["lo_deviance_probability_scaling"]
    for pkey in ("p_lo_1.000", "p_lo_0.800", "p_lo_0.125"):
        assert pkey in ed7
    assert d["active_fixation_t2_compatibility"]["k_v"] == 0.0


def test_fixation_glo_p1b_figure_exists() -> None:
    assert FIG_PATH.exists(), f"Missing Fixation GLO P1-B figure: {FIG_PATH}"
    assert FIG_PATH.stat().st_size > 10_000
