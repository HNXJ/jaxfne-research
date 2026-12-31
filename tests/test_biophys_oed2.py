"""Unit and receipt-integrity tests for SCI-BIOPHYS-IDENT-OED-2 (Blocks 4-8)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from jomission.biophysics_identifiability import (
    SPEC_ASPB_SHA256,
    compute_event_transition_density,
    phase_aligned_voltage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results" / "biophysics"
HELD_SEEDS_9901_9930 = set(range(9901, 9931))


def test_aspb_spec_sha256_preserved() -> None:
    p = REPO_ROOT / "docs" / "programme" / "SPEC_ASPB_SCP_P1_CONFIRMATORY.md"
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest == SPEC_ASPB_SHA256


def test_phase_aligned_voltage_shape_and_fallback() -> None:
    v = np.linspace(-68.0, -50.0, 500)
    spk = np.zeros(500, dtype=np.int32)
    d = np.zeros(500, dtype=np.float64)
    out0 = phase_aligned_voltage(v, spk, d, n_phase_bins=8)
    assert out0.shape == (8,)
    assert np.all(np.isfinite(out0))
    spk[100] = 1
    spk[250] = 1
    spk[400] = 1
    out1 = phase_aligned_voltage(v, spk, d, n_phase_bins=8)
    assert out1.shape == (8,)
    assert np.all(np.isfinite(out1))


def test_event_transition_density_non_vacuous() -> None:
    # Step threshold function triggers jump on perturbations crossing zero
    def _mock_counts(eta_j):
        x = float(eta_j[0])
        return np.array([1 if x > 0.0 else 0], dtype=np.int32)

    res = compute_event_transition_density(
        np.zeros(6, dtype=np.float64), [], sim_count_fn=_mock_counts, rel_step=0.05, n_dirs=6, seed=9700
    )
    assert 0.0 < res["jump_fraction"] <= 1.0
    assert res["mean_abs_count_delta"] > 0.0


@pytest.mark.parametrize(
    "fname",
    [
        "biophys_block4_recovery_dissection_v1.json",
        "biophys_block5_recoverability_oed_v1.json",
        "biophys_block6_stochastic_heterogeneous_v1.json",
        "biophys_block7_circuit_discrimination_v1.json",
    ],
)
def test_oed2_receipts_present_and_no_held_seeds(fname: str) -> None:
    path = RES_DIR / fname
    assert path.exists(), f"Missing receipt: {path}"
    data = json.loads(path.read_text())
    assert data.get("programme") == "SCI-BIOPHYS-IDENT-OED-2"
    # Verify zero newly reserved confirmation seeds (9901..9930) appear anywhere in seed lists
    for key in ("dev_seeds", "train_seeds", "test_seeds", "recovery_seeds"):
        if key in data:
            overlap = set(data[key]) & HELD_SEEDS_9901_9930
            assert not overlap, f"Held confirmation seeds executed in {fname}:{key}: {overlap}"


def test_block6_r_gt_m_covariance_invariant() -> None:
    d = json.loads((RES_DIR / "biophys_block6_stochastic_heterogeneous_v1.json").read_text())
    for k, row in d["part_6a_three_way_stochastic"].items():
        assert row["R_realizations"] > row["m_features"], f"R <= m in {k}"
    # CV=0.0 homogeneous, Taylor, and QMC8 must all agree closely
    c0 = d["part_6b_heterogeneity_identifiability"]["CV_0.00"]
    assert c0["taylor2_mean_rmse"] < 1e-6
    assert c0["qmc8_mean_rmse"] < 1e-6


def test_block8_prospective_spec_unsigned() -> None:
    """Verify the spec's signed 2026-12-28 status matches its immutable receipt and seed locks."""
    p = REPO_ROOT / "docs" / "programme" / "SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md"
    txt = p.read_text()
    assert "SIGNED / AUTHORIZED" in txt
    assert "80b3f417ef0ff64cc49489d5502ea8fb268383ec" in txt
    assert "9901..9930" in txt
    assert "permanently retired" in txt.lower()
    receipt_path = REPO_ROOT / "works" / "biophys-oed" / "data" / "biophys_oed2_prospective_confirm_v1.json"
    receipt = json.loads(receipt_path.read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest() == receipt["spec_sha256"]
    assert receipt["owner_authorized_sha"] == "80b3f417ef0ff64cc49489d5502ea8fb268383ec"
    assert receipt["head_sha"] == "2d38b1e72ed87f61d1ebbfde9881391f379a0f8d"
    seen_seeds = (
        set(receipt["seeds"]["H-C1"])
        | set(receipt["seeds"]["H-C2"])
        | set(receipt["seeds"]["H-C3"])
    )
    assert seen_seeds == HELD_SEEDS_9901_9930


def test_confirm_runner_fail_closed_and_dry_run() -> None:
    import subprocess
    import sys

    runner = REPO_ROOT / "scripts" / "run_biophys_oed2_prospective_confirm_v1.py"
    # Dry-run check must pass with zero seeds executed
    r_dry = subprocess.run([sys.executable, str(runner), "--dry-run-check"], capture_output=True, text=True, check=False)
    assert r_dry.returncode == 0, r_dry.stderr
    rep = json.loads(r_dry.stdout)
    assert rep["spec_signed"] is True
    assert rep["immutable_receipt_exists"] is True
    assert rep["fail_closed_without_owner_sha"] is True
    assert rep["overlap_with_dev_9301_9899"] == []
    # Refuses to run without owner SHA
    r_no = subprocess.run([sys.executable, str(runner)], capture_output=True, text=True, check=False)
    assert r_no.returncode == 3
    # Refuses to re-run retired seeds even with the historical signed SHA
    r_re = subprocess.run(
        [sys.executable, str(runner), "--owner-authorized-sha", "80b3f417ef0ff64cc49489d5502ea8fb268383ec"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_re.returncode == 3


def test_lane_b_symmetry_and_cov_audit_receipt() -> None:
    p = RES_DIR / "biophys_lane_b_symmetry_and_cov_audit_v1.json"
    assert p.exists(), f"Missing receipt: {p}"
    d = json.loads(p.read_text())
    b1 = d["part_b1_ga_ba_symmetry_qualification"]
    assert b1["null_vector_image_norm"] < 1e-12
    for row in b1["lie_scaling_invariance"].values():
        assert row["max_abs_re_diff"] < 1e-13
        assert row["max_abs_ri_diff"] < 1e-13
        assert row["max_abs_scaled_a_diff"] < 1e-13
    for pname, obs_map in b1["reparam_7param_12cells"].items():
        for oname, info in obs_map.items():
            assert info["rank_of_7"] == 7, f"7-param not full rank on {pname}/{oname}"
    for bname, info in b1["symmetry_breakers_p4_o2"].items():
        assert info["rank_of_8"] == 8, f"Symmetry breaker failed: {bname}"
    b2 = d["part_b2_covariance_sensitivity_and_wishart_null"]
    assert b2["m_features"] == 20
    assert "R_64" in b2["sweep_R_and_estimator"]
    assert "wishart_null_control" in b2["sweep_R_and_estimator"]["R_64"]


def test_split_half_unbiased_cov_fisher_oracle() -> None:
    """Synthetic Gaussian oracle: split-half cross-product removes Wishart upward bias."""
    rng = np.random.default_rng(9888)
    m, r_val, n_trials = 6, 40, 200
    eps = 0.05
    # Pure null: identical true covariance at +eps and -eps (true F_cov == 0)
    s0_inv = np.eye(m, dtype=np.float64)
    plug_vals = []
    unb_vals = []
    for _ in range(n_trials):
        x_pa = rng.standard_normal((r_val, m))
        x_ma = rng.standard_normal((r_val, m))
        x_pb = rng.standard_normal((r_val, m))
        x_mb = rng.standard_normal((r_val, m))
        dsa = (np.cov(x_pa, rowvar=False) - np.cov(x_ma, rowvar=False)) / (2.0 * eps)
        dsb = (np.cov(x_pb, rowvar=False) - np.cov(x_mb, rowvar=False)) / (2.0 * eps)
        plug_vals.append(0.5 * float(np.trace(s0_inv @ dsa @ s0_inv @ dsa)))
        unb_vals.append(0.5 * float(np.trace(s0_inv @ dsa @ s0_inv @ dsb)))
    mean_plug = float(np.mean(plug_vals))
    mean_unb = float(np.mean(unb_vals))
    se_unb = float(np.std(unb_vals, ddof=1) / np.sqrt(n_trials))
    assert mean_plug > 10.0 * se_unb, f"Plug-in should show strong positive Wishart bias, got {mean_plug}"
    assert abs(mean_unb) < 3.5 * se_unb, f"Split-half unbiased should center at 0, got {mean_unb} (se={se_unb})"
