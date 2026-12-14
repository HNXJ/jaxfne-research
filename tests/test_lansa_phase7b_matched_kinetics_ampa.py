"""Read-only verification test for Block 3 (PREE P2): Phase 7B matched-kinetics (12/8 ms) AMPA control."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_MD = ROOT / "docs" / "laminar_motif" / "SPEC_PHASE7B_MATCHED_KINETICS_AMPA_2026-12-14.md"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_phase7b_matched_kinetics_ampa_v1.json"


def test_lansa_phase7b_matched_kinetics_ampa() -> None:
    assert SPEC_MD.exists(), f"Missing pre-sealed spec {SPEC_MD}"
    assert OUT_JSON.exists(), f"Missing {OUT_JSON}"
    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    assert data["schema_version"] == "lansa_phase7b_matched_kinetics_ampa_v1"
    spec_sha = hashlib.sha256(SPEC_MD.read_bytes()).hexdigest()
    assert data["pre_sealed_spec_sha256"] == spec_sha
    assert data["seeds_8"] == list(range(8))
    assert data["n_surrogates_per_seed"] == 20
    assert data["w_dd_scale"] == 1.8
    assert data["inhibitory_tau_ms_matched"] == {"PV": 5.0, "SST": 12.0, "VIP": 8.0, "ext": 2.0}

    a01 = data["arms"]["A01_Matched12_8"]
    a10 = data["arms"]["A10_Matched12_8"]
    assert a01["receptor_tau_ms"] == [6.0, 5.0, 12.0, 8.0, 2.0]
    assert a10["receptor_tau_ms"] == [2.0, 5.0, 12.0, 8.0, 2.0]

    for arm_name, arm in (("A01_Matched12_8", a01), ("A10_Matched12_8", a10)):
        assert len(arm["per_seed"]) == 8, arm_name
        e_rate = arm["summary"]["mean_E_rate_hz"]["mean"]
        assert 1.0 < e_rate < 15.0, (arm_name, e_rate)
        for k, v in arm["summary"].items():
            assert math.isfinite(v["mean"]) and math.isfinite(v["sem"]), (arm_name, k)

    c = data["contrasts_8seed"]
    for ck, cv in c.items():
        assert math.isfinite(cv["wilcoxon_stat"]) and math.isfinite(cv["wilcoxon_p"]), ck
    assert c["A01_minus_A10_crossover_poisson"]["mean"] < 0.0
    assert c["A01_minus_A10_crossover_poisson"]["exact_sign_flip_p_two_sided"] < 0.05
    assert c["A01_minus_A10_rate_norm_DS_ab"]["mean"] < 0.0
