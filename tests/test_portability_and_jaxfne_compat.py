"""Portability and installed-package compatibility tests for Fixation-GLO, LANSA, and E0/E1."""
from __future__ import annotations

import pathlib
import py_compile
import sys

import jaxfne
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

REPAIRED_SCRIPTS = (
    "scripts/run_fixation_glo_benchmark_v1.py",
    "scripts/run_fixation_glo_p1_emergent_context.py",
    "scripts/run_fixation_glo_p1b_spiking_emergent.py",
    "scripts/run_fixation_glo_p2_multiarea_laminar.py",
    "scripts/run_fixation_glo_phase2_controls_and_spiking.py",
    "scripts/run_fixation_glo_phase3_demand_and_hierarchy.py",
    "scripts/run_fixation_glo_phase4_unified.py",
    "scripts/run_fixation_glo_phase5_adapt_and_context.py",
    "scripts/run_fixation_glo_phase6_controls_and_causal_context.py",
    "scripts/run_fixation_glo_phase7_fable_p0_controls.py",
    "scripts/run_lansa_p6_exact_spatial_and_ablation.py",
    "scripts/run_lansa_p7_mechanistic_dissection.py",
    "scripts/run_lansa_p9_campbell_anatomy.py",
    "scripts/run_lansa_endogenous_covariance.py",
    "scripts/analyze_fixation_learning_dynamics.py",
    "scripts/run_fixation_autonomous_damping_study.py",
    "scripts/run_fixation_dev_calibration.py",
    "scripts/run_fixation_learning_stability_study.py",
    "scripts/run_lansa_p9_e0_pre_e1_closure.py",
    "scripts/run_fixation_glo_p2_audit.py",
    "scripts/run_fixation_glo_p2_spiking_readout.py",
    "scripts/run_fixation_glo_dt_and_controls.py",
    "scripts/run_fixation_glo_dt025_and_asymmetry.py",
    "scripts/run_fixation_glo_uncertainty_and_rf_tradeoff.py",
    "scripts/run_fixation_glo_p0_rf_analysis.py",
    "scripts/run_fixation_glo_p1_norm_and_decoding.py",
    "scripts/run_fixation_glo_p1_drive_confound_closure.py",
    "scripts/run_fixation_glo_p2_multiscale_rf.py",
    "scripts/run_fixation_glo_p2_mechanistic_analysis.py",
    "scripts/run_fixation_glo_p3_bottleneck_dissection.py",
    "scripts/run_fixation_acquisition_vs_retention.py",
    "scripts/run_fixation_diagnostic_oracle_and_5factor_audit.py",
    "scripts/run_fixation_dual_consolidation_and_freeze.py",
    "scripts/run_fixation_gain_compensation_and_credit_oracle.py",
    "scripts/run_fixation_oracle_convergence_and_bio_plasticity.py",
    "scripts/run_fixation_spiking_realization_and_t4_forensics.py",
    "scripts/run_fixation_stability_plasticity_and_variance.py",
    "scripts/run_fixation_stage1_dev_qualification.py",
    "scripts/run_fixation_stage1_mechanistic_dissection.py",
    "scripts/run_fixation_temporal_representation_and_objectives.py",
    "scripts/run_fixation_timescale_factorial.py",
)


@pytest.mark.parametrize("rel_path", REPAIRED_SCRIPTS)
def test_repaired_scripts_have_no_hardcoded_jaxfne_paths_and_compile(rel_path: str) -> None:
    path = ROOT / rel_path
    assert path.exists(), f"Missing script: {rel_path}"
    text = path.read_text(encoding="utf-8")
    assert "/mnt/d/repos/jaxfne" not in text, f"Hardcoded /mnt/d/repos/jaxfne in {rel_path}"
    assert "/mnt/e/repos/jaxfne" not in text, f"Hardcoded /mnt/e/repos/jaxfne in {rel_path}"
    py_compile.compile(str(path), doraise=True)


def test_installed_jaxfne_imports_and_core_modules_load() -> None:
    assert hasattr(jaxfne, "__version__")
    if jaxfne.__version__ != "0.5.8":
        assert "site-packages" in (jaxfne.__file__ or "") or "dist-packages" in (jaxfne.__file__ or "")
    from jomission.fixation_boat import glo_hierarchy_audit  # noqa: F401
    from jomission.laminar import eph1, eph1_sheet_e0  # noqa: F401
    from jomission.paradigm import glo_protocols  # noqa: F401
