"""Read-only verification test for Phase 8 (P1): 2x2 matched 12/8 ms AMPA factorial."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_MD = ROOT / "docs" / "laminar_motif" / "SPEC_PHASE8_FUNCTIONAL_DISCRIMINATION_2026-12-14.md"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_phase8_p1_ampa_2x2_matched12_8_v1.json"


def test_lansa_phase8_p1_ampa_2x2() -> None:
    assert SPEC_MD.exists()
    assert OUT_JSON.exists()
    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert data["schema_version"] == "lansa_phase8_p1_ampa_2x2_matched12_8_v1"
    assert data["pre_sealed_spec_sha256"] == hashlib.sha256(SPEC_MD.read_bytes()).hexdigest()
    assert data["seeds_8"] == list(range(8))
    assert data["phase7b_parity_max_abs_diff"] < 1e-12

    arms = data["arms"]
    assert set(arms.keys()) == {"A00_Matched12_8", "A01_Matched12_8", "A10_Matched12_8", "A11_Matched12_8"}
    for name, arm in arms.items():
        assert len(arm["per_seed"]) == 8, name
        assert arm["receptor_tau_ms"][1:] == [5.0, 12.0, 8.0, 2.0], name
        assert 1.0 < arm["summary"]["mean_E_rate_hz"]["mean"] < 15.0, name
        for k in ("P0_r_ab", "P2_r_ab", "P2_r_gm40"):
            assert math.isfinite(arm["summary"][k]["mean"]), (name, k)

    for fam_key in ("orthogonal_contrasts_spiking_holm", "orthogonal_contrasts_lfp_holm"):
        fam = data[fam_key]
        assert set(fam.keys()) == {"Conductance_Main", "Kinetics_Main", "Interaction"}
        for cname, metrics in fam.items():
            for mname, row in metrics.items():
                assert 0.0 <= row["holm_p_sf"] <= 1.0, (fam_key, cname, mname)
                assert 0.0 <= row["holm_p_wilcoxon"] <= 1.0, (fam_key, cname, mname)
