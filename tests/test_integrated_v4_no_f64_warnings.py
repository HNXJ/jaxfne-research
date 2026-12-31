"""Verify dendritic_pharmacology_v4 emits no float64 truncation warnings when x64 is disabled,
preserves exact 0.0 bit-identity with integrated_0519_10seed_reproducibility.json, and keeps
full float64 precision when jax_enable_x64 is enabled.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jomission.integrated.dendritic_laminar_circuit import DendriticLaminarConfig
from jomission.integrated.dendritic_pharmacology_v4 import (
    _simulate_single_seed_v4,
    simulate_dendritic_pharm_v4_condition,
)
from jomission.integrated.receptors_v3 import (
    ExtendedReceptorModulation,
    propofol_v2,
    serotonin_5ht1a_modulation,
    serotonin_5ht2a_modulation,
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
        # Construct mods that live in unmigrated receptors_v2 outside warning capture
        conditions = {
            "Baseline": ExtendedReceptorModulation.identity("Baseline"),
            "5-HT2A": serotonin_5ht2a_modulation(1.0, label="5-HT2A"),
            "5-HT1A": serotonin_5ht1a_modulation(1.0, label="5-HT1A"),
            "Propofol": propofol_v2(5.0, label="Propofol"),
        }
        results: dict[str, dict] = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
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
