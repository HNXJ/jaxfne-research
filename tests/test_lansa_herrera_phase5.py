"""Read-only verification suite for G-LANSA Phase 5 (8-seed P5 mechanistic decomposition)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P5_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase5_p5_decomp_v1.json"
V3_TEX = ROOT / "paper" / "_archive" / "jomission_lansa_v3_herrera" / "main.tex"
V3_PDF = ROOT / "paper" / "_archive" / "jomission_lansa_v3_herrera" / "main.pdf"

FORBIDDEN_CODENAMES = (
    re.compile(r"\bNode\s*0[bc]?\b"),
    re.compile(r"\bCL1\b"),
    re.compile(r"\bRoute\s*A\b"),
    re.compile(r"\bH_CL1_T[34]\b"),
    re.compile(r"\bStage\s*2[AB]\b"),
    re.compile(r"\bO38s\b"),
    re.compile(r"\bEPH1\b"),
    re.compile(r"\bT8B\b"),
    re.compile(r"\bPVE-KIN-1b\b"),
    re.compile(r"\bKTM\b"),
)


def _all_finite(obj: object) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, list):
        return all(_all_finite(x) for x in obj)
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    return True


def test_lansa_phase5_json_and_contrasts() -> None:
    data = json.loads(P5_JSON.read_text(encoding="utf-8"))
    assert _all_finite(data)
    assert data["cached_jit_bit_identical"] is True
    assert data["max_kirchhoff_err"] < 1e-12
    assert len(data["seeds"]) == 8

    arms = data["arms"]
    assert len(arms) == 6
    assert arms["F00_H3_baseline"]["metrics"]["P0_V1_r_ab"]["mean"] < 0.0
    assert arms["F11_full_P5_rehomeo"]["metrics"]["D_over_S_ab_herrera"]["mean"] > 1.0
    assert arms["F11_full_P5_rehomeo"]["metrics"]["P0_V1_r_ab"]["mean"] > 0.20
    assert arms["F11_no_rehomeo_fixed_ext"]["metrics"]["D_over_S_ab_herrera"]["mean"] < 1.0
    assert arms["F11_deep_only_tauAMPA_D"]["metrics"]["D_over_S_ab_herrera"]["mean"] > 1.5
    assert arms["F11_deep_only_tauAMPA_D"]["metrics"]["P0_V1_r_ab"]["mean"] > 0.10

    c_ab = data["factorial_contrasts_8seed"]["P0_V1_r_ab"]
    assert c_ab["main_effect_tau_AMPA_colwide"]["exact_sign_flip_p_two_sided"] <= 0.01
    assert c_ab["F11_minus_F00"]["exact_sign_flip_p_two_sided"] <= 0.01
    assert c_ab["F11_deep_only_minus_F00"]["exact_sign_flip_p_two_sided"] <= 0.01


def test_lansa_phase5_figures_and_manuscript() -> None:
    fig_dir = ROOT / "docs" / "laminar_motif" / "figures"
    for fname in (
        "fig_l5_1_p5_factorial_and_homeostasis_8seed.png",
        "fig_l5_2_p5_layer_kinetics_and_external_drive.png",
    ):
        assert (fig_dir / fname).is_file(), f"Missing {fname}"

    assert V3_PDF.is_file() and V3_PDF.stat().st_size > 10000
    tex = V3_TEX.read_text(encoding="utf-8")
    for pat in FORBIDDEN_CODENAMES:
        assert not pat.search(tex), f"Forbidden codename {pat.pattern} found in {V3_TEX}"
