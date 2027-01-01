"""Verify dendritic_pharmacology_v4, receptors_v2, receptors_v3, and dendritic_laminar_circuit
emit no float64 truncation warnings when x64 is disabled, preserve exact 0.0 bit-identity
with integrated_0519_10seed_reproducibility.json, and keep full float64 precision when
jax_enable_x64 is enabled.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jomission.integrated.dendritic_laminar_circuit import (
    DendriticLaminarConfig,
    _simulate_single_seed_impl,
    simulate_dendritic_laminar_condition,
)
from jomission.integrated.dendritic_pharmacology_v4 import (
    _simulate_single_seed_v4,
    simulate_dendritic_pharm_v4_condition,
)
from jomission.integrated.receptors_v2 import ALL_RECEPTOR_CONSTRUCTORS_V2
from jomission.integrated.receptors_v3 import (
    ALL_RECEPTOR_CONSTRUCTORS_V3,
    ExtendedReceptorModulation,
    propofol_v2,
    serotonin_5ht1a_modulation,
    serotonin_5ht2a_modulation,
    verify_all_14_zero_dose_identity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPRO_JSON = REPO_ROOT / "works" / "integrated" / "data" / "integrated_0519_10seed_reproducibility.json"


def _is_f64_truncation_warning(warning: warnings.WarningMessage) -> bool:
    msg = str(warning.message)
    return "Explicitly requested dtype float64" in msg or "truncated to dtype float32" in msg


def _extract_metrics(result: dict) -> dict[str, float]:
    return {
        "E_hz": float(result["rates_hz"]["E"]),
        "PV_hz": float(result["rates_hz"]["PV"]),
        "mean_v_d_mV": float(result["mean_v_d_mV"]),
        "mean_v_s_mV": float(result["mean_v_s_mV"]),
        "dipole_power_Am2": float(result["dipole_power_Am2"]),
        "kirchhoff_error_max_nA": float(result["kirchhoff_error_max_nA"]),
        "c2s_std_active_contacts_mean": float(
            result["cross_to_self_full_csd_float32"]["std_active_contacts_mean"]
        ),
    }


def test_dendritic_pharm_v4_no_f64_warnings_and_exact_0519_parity() -> None:
    repro = json.loads(REPRO_JSON.read_text(encoding="utf-8"))
    seed = 1001
    prev_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", False)
        results: dict[str, dict] = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            conditions = {
                "Baseline": ExtendedReceptorModulation.identity("Baseline"),
                "5-HT2A": serotonin_5ht2a_modulation(1.0, label="5-HT2A"),
                "5-HT1A": serotonin_5ht1a_modulation(1.0, label="5-HT1A"),
                "Propofol": propofol_v2(5.0, label="Propofol"),
            }
            for cname, mod in conditions.items():
                results[cname] = simulate_dendritic_pharm_v4_condition(mod, [seed])
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    f64_warnings = [w for w in caught if _is_f64_truncation_warning(w)]
    assert f64_warnings == [], (
        f"Unexpected float64 truncation warnings ({len(f64_warnings)}): "
        f"{[str(w.message) for w in f64_warnings[:5]]}"
    )

    for cname in conditions:
        expected_row = next(
            row for row in repro["conditions_per_seed"][cname] if row["seed"] == seed
        )
        got = _extract_metrics(results[cname])
        for field, got_val in got.items():
            exp_val = float(expected_row[field])
            diff = abs(got_val - exp_val)
            assert diff == 0.0, f"{cname}.{field}: got={got_val!r}, exp={exp_val!r}, diff={diff!r}"


def test_dendritic_pharm_v4_preserves_float64_when_x64_enabled() -> None:
    prev_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", True)
        cfg = DendriticLaminarConfig(duration_ms=40.0, warmup_ms=10.0)
        mod = ExtendedReceptorModulation.identity("Baseline")
        out = _simulate_single_seed_v4(jax.random.PRNGKey(1001), cfg, mod)
        for key, arr in out.items():
            assert arr.dtype == jnp.float64, f"{key}: expected float64, got {arr.dtype}"
            assert np.all(np.isfinite(np.asarray(arr))), f"{key}: non-finite values under x64"
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_receptors_and_dendritic_laminar_no_f64_warnings_x64_false() -> None:
    prev_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", False)
        cfg = DendriticLaminarConfig()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            # Zero-dose identity for all 14 v3 constructors (and all 11 v2 constructors)
            zcheck = verify_all_14_zero_dose_identity()
            assert zcheck["count"] == 14
            assert zcheck["all_exact_zero"] is True
            for name, fn in ALL_RECEPTOR_CONSTRUCTORS_V2.items():
                assert fn(0.0).max_abs_delta_from_identity() == 0.0, f"{name}(0.0)"
                mod_pos = fn(0.5)
                assert mod_pos.max_abs_delta_from_identity() > 0.0, f"{name}(0.5)"
            for name, fn in ALL_RECEPTOR_CONSTRUCTORS_V3.items():
                mod_pos = fn(0.5)
                assert mod_pos.max_abs_delta_from_identity() > 0.0, f"{name}(0.5)"
            # Explicitly exercise 5-HT2A and 5-HT1A
            assert serotonin_5ht2a_modulation(1.0).max_abs_delta_from_identity() > 0.0
            assert serotonin_5ht1a_modulation(1.0).max_abs_delta_from_identity() > 0.0
            # Run dendritic_laminar_circuit under x64=False (default 600 ms / 100 ms warmup
            # yields 2 Hz FFT resolution so every band mask in BANDS_HZ is non-empty)
            sim_out = _simulate_single_seed_impl(
                jax.random.PRNGKey(10351),
                DendriticLaminarConfig(duration_ms=40.0, warmup_ms=10.0),
                1.0,
                1.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                0.0,
                1.0,
                1.0,
            )
            cond_out = simulate_dendritic_laminar_condition({}, [10351], cfg=cfg)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    f64_warnings = [w for w in caught if _is_f64_truncation_warning(w)]
    assert f64_warnings == [], (
        f"Unexpected float64 truncation warnings ({len(f64_warnings)}): "
        f"{[str(w.message) for w in f64_warnings[:5]]}"
    )
    for key, arr in sim_out.items():
        assert arr.dtype == jnp.float32, f"{key}: expected float32 under x64=False, got {arr.dtype}"
        assert np.all(np.isfinite(np.asarray(arr))), f"{key}: non-finite values under x64=False"
    assert cond_out["cross_to_self_float32"]["all_finite"] is True


def test_dendritic_laminar_and_receptors_preserve_float64_when_x64_enabled() -> None:
    prev_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", True)
        cfg = DendriticLaminarConfig(duration_ms=40.0, warmup_ms=10.0)
        out = _simulate_single_seed_impl(
            jax.random.PRNGKey(10351),
            cfg,
            1.0,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            0.0,
            1.0,
            1.0,
        )
        for key, arr in out.items():
            assert arr.dtype == jnp.float64, f"{key}: expected float64, got {arr.dtype}"
            assert np.all(np.isfinite(np.asarray(arr))), f"{key}: non-finite values under x64"
        # Confirm receptor constructors compute in float64 (differ from float32 rounding)
        m64 = serotonin_5ht2a_modulation(0.7)
        jax.config.update("jax_enable_x64", False)
        m32 = serotonin_5ht2a_modulation(0.7)
        jax.config.update("jax_enable_x64", True)
        assert abs(m64.g_apical_gain_mult - m32.g_apical_gain_mult) > 0.0
        assert abs(m64.g_apical_gain_mult - m32.g_apical_gain_mult) < 1e-6
        # Confirm exact zero-dose identity holds under x64=True as well
        assert verify_all_14_zero_dose_identity()["all_exact_zero"] is True
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
