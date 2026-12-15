"""Read-only verification test for Phase 8 (P2): spectral -> function bridge."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_MD = ROOT / "docs" / "laminar_motif" / "SPEC_PHASE8_FUNCTIONAL_DISCRIMINATION_2026-12-14.md"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "programme_phase8_p2_spectral_function_bridge_v1.json"


def test_programme_phase8_p2_spectral_function_bridge() -> None:
    assert SPEC_MD.exists()
    assert OUT_JSON.exists()
    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert data["schema_version"] == "programme_phase8_p2_spectral_function_bridge_v1"
    assert data["pre_sealed_spec_sha256"] == hashlib.sha256(SPEC_MD.read_bytes()).hexdigest()
    assert data["seed_2026_locked"] is True
    assert 2026 not in data["dev_seeds_8"]
    assert data["zero_omissions_verified"] is True
    assert data["k_v_neural_arms"] == 0.0

    ea = data["endpoint_a_lansa_sensory_bridge"]
    assert len(ea["arms"]) == 5
    for k, row in ea["spectral_decoding_couplings_holm"].items():
        assert math.isfinite(row["spearman_rho"]), k
        assert 0.0 <= row["holm_p"] <= 1.0, k

    eb = data["endpoint_b_fixation_glo_bridge"]
    assert len(eb["arms"]) == 4
    base_rate = eb["arms"]["V1_Baseline"]["v1_mean_E_rate_hz"]["mean"]
    for aname, a in eb["arms"].items():
        assert abs(a["v1_mean_E_rate_hz"]["mean"] - base_rate) < 1.0, aname
        assert math.isfinite(a["closed_loop_fixation_u2s_kv0"]["mean"]), aname
    for mk, rows in eb["contrasts_vs_baseline_holm"].items():
        for pn, r in rows.items():
            assert 0.0 <= r["holm_p_sf"] <= 1.0, (mk, pn)
