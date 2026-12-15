"""Read-only verification test for Phase 8 (P0 + P3): window causality and ephaptic sweep."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_MD = ROOT / "docs" / "laminar_motif" / "SPEC_PHASE8_FUNCTIONAL_DISCRIMINATION_2026-12-14.md"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_phase8_p0_p3_window_and_ephaptic_v1.json"


def test_lansa_phase8_p0_p3() -> None:
    assert SPEC_MD.exists()
    assert OUT_JSON.exists()
    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert data["schema_version"] == "lansa_phase8_p0_p3_window_and_ephaptic_v1"
    assert data["pre_sealed_spec_sha256"] == hashlib.sha256(SPEC_MD.read_bytes()).hexdigest()

    p0 = data["part_p0_window_causality"]
    assert p0["causal_rule_confirmed"] is True
    prots = p0["protocols"]
    assert prots["W_P7_800ms_phi0"]["dc_untrained"]["d_prime"] < -0.5
    assert prots["W_P7_800ms_phiPi"]["dc_untrained"]["d_prime"] > 0.5
    assert abs(prots["W_Int_700ms_phi0"]["dc_untrained"]["d_prime"]) < 0.5
    assert abs(prots["W_Int_1200ms_phi0"]["dc_untrained"]["d_prime"]) < 0.5
    assert prots["W_Int_1200ms_randPhi"]["f1_quadrature"]["d_prime"] > 0.5

    p3 = data["part_p3_graded_ephaptic_sweep"]
    assert len(p3["decoding"]) == 9  # 7 alphas + 2 surrogates
    for k, dec in p3["decoding"].items():
        assert math.isfinite(dec["dc_untrained"]["d_prime"]), k
        assert math.isfinite(dec["f1_quadrature"]["d_prime"]), k
        assert math.isfinite(dec["ridge_train_fit"]["d_prime"]), k
        assert 1.0 < dec["mean_E_rate_hz"] < 15.0, k

    sc = p3["spectral_contrasts_vs_alpha0_holm"]
    for met, rows in sc.items():
        for ak, row in rows.items():
            assert 0.0 <= row["holm_p_sf"] <= 1.0, (met, ak)
            assert 0.0 <= row["holm_p_wilcoxon"] <= 1.0, (met, ak)
