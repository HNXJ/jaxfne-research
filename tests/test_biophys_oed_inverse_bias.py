"""Unit & receipt verification tests for works/biophys-oed inverse bias diagnosis."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DIAG_RECEIPT = (
    ROOT / "works" / "biophys-oed" / "data" / "biophys_oed_inverse_bias_diagnosis_v1.json"
)
DIAG_SCRIPT = (
    ROOT / "works" / "biophys-oed" / "info" / "diagnose_inverse_bias_and_oed_0519.py"
)


def _load_mod():
    import importlib.util

    spec = importlib.util.spec_from_file_location("biophys_diag", DIAG_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_linear_feature_operator_exact_linearity():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    mod = _load_mod()
    rng = np.random.default_rng(1001)
    n_t = 500
    mx = rng.normal(0.0, 1.0e-12, size=(n_t, 16)).astype(np.float32)
    my = rng.normal(0.0, 1.0e-12, size=(n_t, 16)).astype(np.float32)
    ex = rng.normal(0.0, 1.0e-6, size=(n_t, 16)).astype(np.float32)
    ey = rng.normal(0.0, 1.0e-6, size=(n_t, 16)).astype(np.float32)
    a, b = np.float32(1.73), np.float32(-0.61)

    fx_m, fx_e = mod.extract_unbiased_linear_features(jnp.asarray(mx), jnp.asarray(ex))
    fy_m, fy_e = mod.extract_unbiased_linear_features(jnp.asarray(my), jnp.asarray(ey))
    fxy_m, fxy_e = mod.extract_unbiased_linear_features(
        jnp.asarray(a * mx + b * my), jnp.asarray(a * ex + b * ey)
    )
    assert float(jnp.max(jnp.abs(fxy_m - (a * fx_m + b * fy_m)))) < 1e-5
    assert float(jnp.max(jnp.abs(fxy_e - (a * fx_e + b * fy_e)))) < 1e-5


def test_diagnostic_seed_firewall():
    mod = _load_mod()
    # Allowed disjoint seeds
    mod.validate_diagnostic_seeds(list(range(1001, 1011)))
    # Locked inverse seeds must fail
    with pytest.raises(RuntimeError):
        mod.validate_diagnostic_seeds([1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 8027])
    # C3 forbidden seed must fail
    with pytest.raises(RuntimeError):
        mod.validate_diagnostic_seeds([1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 9101])
    # Reserved subproject seed must fail
    with pytest.raises(RuntimeError):
        mod.validate_diagnostic_seeds([1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 12127])


def test_diagnosis_receipt_schema_and_invariants():
    assert DIAG_RECEIPT.exists(), f"Missing diagnostic receipt: {DIAG_RECEIPT}"
    data = json.loads(DIAG_RECEIPT.read_text(encoding="utf-8"))

    assert data["schema"] == "biophys_oed_inverse_bias_diagnosis_v1"
    assert data["work"] == "biophys-oed"
    assert data["jaxfne_version"] == "0.5.19"
    assert data["platform"] == "cpu"
    assert data["empirical_omission_data_accessed"] is False
    assert data["empirical_human_or_macaque_data_accessed"] is False
    assert data["seeds"] == list(range(1001, 1011))
    assert data["all_finite"] is True
    assert data["passed"] is True
    assert data["linearity_check"]["linear_verified"] is True
    assert data["linearity_check"]["max_abs_err"] < 1e-5
    assert data["repeat_run_check"]["passed"] is True
    assert data["repeat_run_check"]["max_rel_diff"] <= 0.01

    expected_cells = (
        "Passive_Raw",
        "OED_Raw",
        "Passive_LinearUnbiased",
        "OED_LinearUnbiased",
    )
    for dom in ("sensory", "motor", "cognitive"):
        assert dom in data["noiseless_control"]
        assert dom in data["fim_comparison"]
        assert dom in data["feature_bias_10db"]
        assert dom in data["factorial_10db"]
        for cell in expected_cells:
            assert cell in data["noiseless_control"][dom]
            assert cell in data["fim_comparison"][dom]
            s = data["factorial_10db"][dom][cell]["summary"]
            assert s["lm_e_r2"]["n"] == 10
            assert math.isfinite(s["lm_e_r2"]["mean"])
            assert len(data["factorial_10db"][dom][cell]["per_seed"]) == 10
