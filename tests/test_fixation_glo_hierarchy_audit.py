"""Tests for Fixation-GLO P2 numerical (dt-refinement) and mechanistic (spiking V4 readout) audit."""
from __future__ import annotations

import json
import math
import pathlib

import pytest

from jomission.fixation_boat.glo_hierarchy_audit import guard_seed, simulate_3area_streams_dt
from jomission.paradigm.glo_protocols import generate_glo_block_sequences

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p2_numerical_and_mechanistic_audit_v1.json"


def test_glo_audit_hard_locks() -> None:
    with pytest.raises(RuntimeError, match="Seed 2026"):
        guard_seed(2026)
    with pytest.raises(RuntimeError, match="OMISSION FIREWALL"):
        simulate_3area_streams_dt([[("A", "A", "A", "X")]], "westerberg_xiong_500ms", seeds=[2018])


def test_glo_audit_receipt_invariants() -> None:
    assert OUT_JSON.exists(), "Fixation-GLO P2 audit JSON missing"
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "fixation_glo_p2_numerical_and_mechanistic_audit_v1"
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0
    assert 2026 not in d["dev_seeds_used"]

    # Audit A: finite rates and GO signals across dt = 2.0, 1.0, 0.5 ms and both integrators
    for integ in ("euler", "exact_exp"):
        a = d["audit_a_timestep_and_integrator"][integ]
        for dt_k in ("dt_2.0ms", "dt_1.0ms", "dt_0.5ms"):
            for k, v in a[dt_k]["mean_rates_hz"].items():
                assert math.isfinite(v) and 1.0 <= v <= 100.0, (integ, dt_k, k, v)
            assert math.isfinite(a[dt_k]["areas"]["V1"]["E_GO_hz"])
        assert math.isfinite(a["v1_e_rate_rel_drift_2p0_to_0p5"])
        assert math.isfinite(a["v1_e_go_rel_drift_2p0_to_0p5"])

    # Audit B: both u_ab_direct and spiking_v4_readout produce finite metrics and preserve ablation
    b = d["audit_b_spiking_v4_readout_vs_u_ab_oracle"]
    for arm_k in (
        "u_ab_direct_baseline",
        "spiking_v4_readout_plastic",
        "spiking_v4_readout_static",
        "spiking_v4_readout_ablate_pfc_v4_fb",
    ):
        for ar in ("V1", "V4", "PFC"):
            for mk in ("E_LO_hz", "E_GO_hz", "XG_minus_G_GO_hz"):
                assert math.isfinite(b[arm_k]["areas"][ar][mk]), (arm_k, ar, mk)
