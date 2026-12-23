"""Read-only verification suite for G-LANSA Phase 4 (ephaptic positive-control audit, quadratic kappa_D, physiological realizations)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P4_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase4_v1.json"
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


def test_lansa_phase4_json_and_invariants() -> None:
    data = json.loads(P4_JSON.read_text(encoding="utf-8"))
    assert _all_finite(data)
    assert data["cached_jit_bit_identical"] is True

    # Part 1: Ephaptic positive-control audit
    p1 = data["part1_ephaptic_positive_control_audit"]
    kl = p1["kick_ladder_alpha0"]
    assert len(kl) == 7
    assert kl["kick_0.0pA"]["n_spike_diffs_eval"]["mean"] == 0.0
    assert kl["kick_0.0001pA"]["n_spike_diffs_eval"]["mean"] == 0.0
    assert kl["kick_100.0pA"]["first_spike_diff_ms"]["n_diverging"] >= 1
    assert kl["kick_100.0pA"]["first_spike_diff_ms"]["mean"] > 500.0
    assert kl["kick_10000.0pA"]["n_spike_diffs_eval"]["mean"] > 10000.0
    assert kl["kick_10000.0pA"]["first_spike_diff_ms"]["mean"] >= 500.0

    el = p1["eph1_ladder_zero_kick"]
    assert len(el) == 6
    for row in el.values():
        assert row["D_over_S_ab_herrera"]["mean"] > 1.0

    # Part 2: Exact quadratic kappa_D closure
    p2 = data["part2_quadratic_kappa_D_derivation"]
    assert p2["max_quad_closure_rel_err"] < 1e-12
    assert len(p2["kappa_curves"]) == 7

    # Part 3: Current-conserving physiological realizations + live P5
    p3 = data["part3_physiological_realizations"]
    froz = p3["frozen_H3_realizations"]
    for key, row in froz.items():
        assert row["max_kirchhoff_err"] < 1e-12, f"Kirchhoff error too high for {key}"
    assert froz["P2_distal_apical_tuft_targeting_D"]["V1_r_gm40"]["mean"] > 0.70
    assert froz["P4_combined_physiological_P1_P2_P3"]["V1_r_ab"]["mean"] < -0.50
    p5 = p3["P5_live_deep_slow_rec"]
    assert p5["D_over_S_ab_herrera"]["mean"] > 1.0
    assert p5["M_over_D_gm50_80_herrera"]["mean"] > 1.0
    assert p5["P0_V1_r_ab"]["mean"] > 0.25


def test_lansa_phase4_figures_and_manuscript() -> None:
    fig_dir = ROOT / "docs" / "laminar_motif" / "figures"
    for fname in (
        "fig_l4_1_ephaptic_positive_control_audit.png",
        "fig_l4_2_quadratic_kappa_and_cancellation.png",
        "fig_l4_3_physiological_deep_realizations.png",
    ):
        assert (fig_dir / fname).is_file(), f"Missing {fname}"

    assert V3_PDF.is_file() and V3_PDF.stat().st_size > 10000
    tex = V3_TEX.read_text(encoding="utf-8")
    for pat in FORBIDDEN_CODENAMES:
        assert not pat.search(tex), f"Forbidden codename {pat.pattern} found in {V3_TEX}"
