"""Unit and receipt-integrity tests for SCI-PROPOFOL-MULTISCALE (Stages 0-7)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jomission.propofol_multiscale import (
    make_eisen_infusion_mg_s,
    make_macaque_pk_params_exact,
    simulate_pk_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results" / "propofol"


def test_pk_exact_mass_conservation_and_legacy_bug_detection() -> None:
    dt_s = 1.0
    t_s = np.arange(0.0, 1800.0, dt_s)
    u = make_eisen_infusion_mg_s(t_s, weight_kg=6.6, load_mg_kg_min=0.58, maint_mg_kg_min=0.32)
    pk_ok = make_macaque_pk_params_exact(6.6, legacy_buggy_matrix=False)
    pk_bad = make_macaque_pk_params_exact(6.6, legacy_buggy_matrix=True)

    vols_ok = np.asarray(pk_ok.volumes_L, dtype=np.float64)
    A_ok = np.asarray(pk_ok.rate_matrix_per_s, dtype=np.float64)
    # Columns 1 and 2 of V @ A must be identically zero (mass conservation)
    assert np.linalg.norm((vols_ok @ A_ok)[1:]) < 1e-14

    vols_bad = np.asarray(pk_bad.volumes_L, dtype=np.float64)
    A_bad = np.asarray(pk_bad.rate_matrix_per_s, dtype=np.float64)
    # Legacy prototype bug violates mass conservation strongly
    assert np.linalg.norm((vols_bad @ A_bad)[1:]) > 1e-4

    tr_exp = simulate_pk_trajectory(u, dt_s, pk_ok, integrator="exp")
    tr_rk4 = simulate_pk_trajectory(u, dt_s, pk_ok, integrator="rk4")
    assert np.max(np.abs(tr_exp["c_eff"] - tr_rk4["c_eff"])) < 1e-6


@pytest.mark.parametrize(
    "fname",
    [
        "propofol_stage1_component_qual_v1.json",
        "propofol_stage2_empirical_targets_v1.json",
        "propofol_stage3_multiscale_calibration_v1.json",
        "propofol_stage4_mechanistic_discrimination_v1.json",
        "propofol_stage5_dosing_predictions_v1.json",
    ],
)
def test_propofol_stage_receipts_exist(fname: str) -> None:
    p = RES_DIR / fname
    assert p.exists(), f"Missing receipt: {p}"
    data = json.loads(p.read_text())
    assert data.get("programme") == "SCI-PROPOFOL-MULTISCALE"


def test_stage1_mass_balance_receipt_invariant() -> None:
    d = json.loads((RES_DIR / "propofol_stage1_component_qual_v1.json").read_text())
    assert d["part_1a_pkpd_audit"]["exact_mass_conserving"]["non_conservation_norm_L_per_s"] < 1e-14
    assert d["part_1a_pkpd_audit"]["legacy_prototype_bug"]["non_conservation_norm_L_per_s"] > 1e-4
    assert d["part_1a_pkpd_audit"]["hill_grad_abs_err"] < 1e-12


def test_stage5_disclaimer_and_no_clinical_claims() -> None:
    d = json.loads((RES_DIR / "propofol_stage5_dosing_predictions_v1.json").read_text())
    assert "NOT" in d["disclaimer"].upper() or "NO CLINICAL" in d["disclaimer"].upper()
    assert len(d["protocols"]) == 6


def test_notebook_valid_json() -> None:
    nb_path = REPO_ROOT / "notebooks" / "propofol_multiscale_workflow.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text())
    assert nb.get("nbformat") == 4
    assert len(nb.get("cells", [])) >= 4
