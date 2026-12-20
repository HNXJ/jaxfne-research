"""Preflight and V1-V5 falsifier tests for AGSDR-P5e v2 runner (throwaway seed 9999 ONLY)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from scripts import run_agsdr_p5e_beat_all_validation as p5e

optax = pytest.importorskip("optax")


def test_p5e_cli_refuses_unauthorized_full_execution() -> None:
    res = subprocess.run(
        [sys.executable, str(p5e.REPO_ROOT / "scripts" / "run_agsdr_p5e_beat_all_validation.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert "REFUSED" in res.stderr


def test_p5e_paired_logratio_stats_and_noninferiority_gate() -> None:
    # Candidate 2x better than comparator -> positive logratio, passes non-inferiority
    st_good = p5e.paired_logratio_stats([0.5] * 12, [1.0] * 12)
    assert st_good["mean_logratio_fav"] > 0.69
    assert st_good["noninferiority_pass"] is True

    # Planted harm: candidate 1.5x worse than comparator -> negative logratio, fails non-inferiority
    st_harm = p5e.paired_logratio_stats([1.5] * 12, [1.0] * 12)
    assert st_harm["mean_logratio_fav"] < -0.40
    assert st_harm["noninferiority_pass"] is False


def test_p5e_throwaway_seed_9999_v1_v5_falsifiers() -> None:
    pf = p5e.run_preflight_seed_9999()
    assert pf["throwaway_seed"] == 9999
    assert pf["hh_preflight"]["max_abs_monopole"] < 1e-11
    assert pf["hh_preflight"]["simulate_hh_parity_max_abs_diff_mV"] < 1e-3
    assert pf["v1_loop_hash_match"] is True
    # V1 Zero-Info Null: E5 rejects pure noise R_t (alpha > 0.70 even under 1.70 MLP input noise)
    assert pf["v1_zero_info_null_e5_alpha"] > 0.70
    # V2 Wrong-Center Prior: E1/E5 reject biased -0.5 prior on clean B1 (fixing N1's 0.55 collapse)
    assert pf["v2_wrong_prior_e1_alpha"] > 0.95
    assert pf["v2_wrong_prior_e5_alpha"] > 0.95
    # V3 Planted Harm: Static-0.05 degrades B1 error relative to M0a-WallMatched-AdamW-WD
    assert pf["v3_planted_harm_ratio_vs_m0a"] > 1.20
    # Hoisted JIT speed check: projected 12-seed Track 2 < 15 minutes (900 s)
    assert pf["projected_12seed_track2_s"] < 900.0


def test_p5e_executed_receipt_integrity() -> None:
    import json

    assert p5e.OUT_JSON.exists(), f"Missing executed P5e receipt: {p5e.OUT_JSON}"
    rec = json.loads(p5e.OUT_JSON.read_text(encoding="utf-8"))
    assert rec["protocol_id"] == "AGSDR-P5e-v2"
    assert rec["protocol_sha"] == p5e.PROTOCOL_SHA
    assert rec["n_seeds"] == 12
    assert rec["seeds"] == p5e.SEEDS_P5E
    assert rec["title_gating"]["v3_planted_harm_failed_b1_as_required"] is True
    assert rec["title_gating"]["passed"] is False
    # Curvature-safe / whitened controllers fix N1's wrong-prior alpha collapse
    assert rec["v2_wrong_prior_falsifier"]["E5-AGSDR-Envelope"]["alpha_mean"]["mean"] > 0.85
    assert rec["v2_wrong_prior_falsifier"]["N1-Legacy-P5d"]["alpha_mean"]["mean"] < 0.35
