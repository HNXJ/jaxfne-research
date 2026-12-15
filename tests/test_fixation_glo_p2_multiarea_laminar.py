"""Unit and contract tests for Fixation GLO P2 3-area laminar hierarchy (V1 -> V4 -> PFC)."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P2_HERRERA_AND_MULTIAREA_GLO_2026-12-14.md"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p2_multiarea_laminar_v1.json"
FIG_PATH = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures" / "fig_p2_glo_multiarea_laminar_hierarchy_and_wx_fig4.png"


def test_fixation_glo_p2_receipt_and_locks() -> None:
    assert SPEC_PATH.exists()
    assert OUT_JSON.exists(), "Fixation GLO P2 production JSON missing"
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "fixation_glo_p2_multiarea_laminar_v1"
    assert d["pre_sealed_spec_sha256"] == hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()

    # Hard locks
    assert d["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert 2026 not in d["dev_seeds_8"]
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0

    # Dual protocols across V1, V4, PFC
    for pname in ("westerberg_xiong_500ms", "canonical_531ms"):
        p = d["dual_protocol_3area_hierarchy"][pname]
        for k, v in p["mean_rates_hz"].items():
            assert 2.0 <= v <= 80.0, f"Rate out of bounds for {k}: {v}"
        for ar in ("V1", "V4", "PFC"):
            a = p["areas"][ar]
            for mk in ("E_LO", "E_GO", "PV_LO", "PV_GO", "SST_LO", "SST_GO"):
                assert math.isfinite(a[mk]["mean"])
                assert len(a[mk]["per_seed_deltas"]) == 8
        # Extragranular S/D > granular M for GO in V1 and V4
        assert p["areas"]["V1"]["extragranular_minus_granular_GO"]["mean"] > 0.0
        assert p["areas"]["V4"]["extragranular_minus_granular_GO"]["mean"] > 0.0

    # Step-by-step hierarchical causal ablations
    abl = d["stepwise_hierarchical_ablations"]
    m2 = abl["M2_3area_plastic"]
    m3c = abl["M3c_3area_static"]
    ab_p4 = abl["Ablate_PFC_to_V4_FB"]
    ab_41 = abl["Ablate_V4_to_V1_FB"]
    for ar in ("PFC", "V4", "V1"):
        assert m2[ar]["late_120_500ms_go_hz"]["mean"] > m3c[ar]["late_120_500ms_go_hz"]["mean"]
    assert ab_p4["PFC"]["late_120_500ms_go_hz"]["mean"] > 2.0
    assert abs(ab_p4["V4"]["late_120_500ms_go_hz"]["mean"]) < 1.0
    assert abs(ab_p4["V1"]["late_120_500ms_go_hz"]["mean"]) < 1.0
    assert ab_41["PFC"]["late_120_500ms_go_hz"]["mean"] > 2.0
    assert ab_41["V4"]["late_120_500ms_go_hz"]["mean"] > 2.0
    assert abs(ab_41["V1"]["late_120_500ms_go_hz"]["mean"]) < 1.0

    assert d["active_fixation_t2_compatibility"]["k_v"] == 0.0


def test_fixation_glo_p2_figure_exists() -> None:
    assert FIG_PATH.exists(), f"Missing Fixation GLO P2 figure: {FIG_PATH}"
    assert FIG_PATH.stat().st_size > 10_000
