"""Read-only verification suite for G-LANSA Phase 3 (Herrera decomposition & ephaptic sweep)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P3_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase3_v1.json"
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


def test_lansa_phase3_json_and_closure() -> None:
    data = json.loads(P3_JSON.read_text(encoding="utf-8"))
    assert _all_finite(data)
    assert data["cached_jit_bit_identical"] is True

    p1 = data["part1_frozen_decomposition"]
    assert p1["max_closure_rel_err"] < 1e-12
    assert p1["D0_diag_V1_r_gm40"]["mean"] > 0.40
    assert p1["D1_mag0_V1_r_gm40"]["mean"] < 0.05
    assert p1["P_endog_V1_r_ab"]["mean"] < 0.0
    assert p1["counterfactual_kappa_D"]["kappa_2"]["V1_r_ab"]["mean"] > 0.50

    p2 = data["part2_eph1_10pt_sweep"]
    assert len(p2) == 10
    assert p2["alpha_0.0"]["dV_eph_rms_D_mV"]["mean"] == 0.0
    assert p2["alpha_0.1"]["van_rossum_dist"]["mean"] > 1.5
    assert p2["alpha_50.0"]["dV_eph_rms_D_mV"]["mean"] > 0.30
    for row in p2.values():
        assert row["D_over_S_ab_herrera"]["mean"] > 1.0

    chaos = data["part2_chaos_control_1e4pA_kick"]
    assert chaos["n_spike_diffs_vs_alpha0"]["mean"] == 0.0


def test_lansa_phase3_figures_and_manuscript() -> None:
    fig_dir = ROOT / "docs" / "laminar_motif" / "figures"
    for fname in (
        "fig_l3_1_spectral_operator_decomp.png",
        "fig_l3_2_morphology_and_current_components.png",
        "fig_l3_3_ephaptic_divergence_vs_function.png",
    ):
        assert (fig_dir / fname).is_file(), f"Missing {fname}"

    assert V3_PDF.is_file() and V3_PDF.stat().st_size > 10000
    tex = V3_TEX.read_text(encoding="utf-8")
    for pat in FORBIDDEN_CODENAMES:
        assert not pat.search(tex), f"Forbidden codename {pat.pattern} found in {V3_TEX}"
