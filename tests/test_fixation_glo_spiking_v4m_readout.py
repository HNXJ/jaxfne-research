"""Tests for Fixation-GLO P2 purely spiking V4_M readout (zero u_ab oracle in PFC)."""
from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p2_spiking_v4m_readout_v1.json"


def test_fixation_glo_p2_spiking_v4m_readout_receipt() -> None:
    assert OUT_JSON.exists(), "fixation_glo_p2_spiking_v4m_readout_v1.json missing"
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "fixation_glo_p2_spiking_v4m_readout_v1"
    assert d["dev_seeds_used"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert 2026 not in d["dev_seeds_used"]
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0
    assert d["zero_u_ab_oracle_in_pfc"] is True

    arms = d["arms"]
    pl = arms["spiking_v4_m_readout_plastic"]
    st = arms["spiking_v4_m_readout_static"]
    ab_p4 = arms["spiking_v4_m_readout_ablate_pfc_v4_fb"]
    ab_41 = arms["spiking_v4_m_readout_ablate_v4_v1_fb"]

    # Physiological firing rates in plastic V4_M readout arm
    for k, v in pl["mean_rates_hz"].items():
        assert math.isfinite(v) and 2.0 <= v <= 80.0, f"Rate out of bounds for {k}: {v}"

    # Purely spiking V4_M readout produces positive GO & extragranular > granular without u_ab oracle
    for ar in ("PFC", "V4", "V1"):
        assert pl["areas"][ar]["E_GO_hz"] > 0.0
        assert pl["areas"][ar]["E_GO_hz"] > st["areas"][ar]["E_GO_hz"]
    assert pl["areas"]["V1"]["XG_minus_G_GO_hz"] > 0.0
    assert pl["areas"]["V4"]["XG_minus_G_GO_hz"] > 0.0

    # Causal top-down ablation ordering
    assert ab_p4["areas"]["V4"]["E_GO_hz"] < pl["areas"]["V4"]["E_GO_hz"]
    assert ab_41["areas"]["V1"]["E_GO_hz"] < pl["areas"]["V1"]["E_GO_hz"]
