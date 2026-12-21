"""Unit and receipt-integrity tests for SCI-BIOPHYS-IDENT-OED-2 (Blocks 4-8)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from jomission.biophysics_identifiability import (
    SPEC_ASPB_SHA256,
    THETA_TRUE,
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
    p = REPO_ROOT / "docs" / "programme" / "SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md"
    txt = p.read_text()
    assert "UNSIGNED / UNEXECUTED" in txt
    assert "9901..9930" in txt
