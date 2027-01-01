"""Verify dendritic_pharmacology_v2, dendritic_pharmacology_v3, and pharmacology_circuit_v2
emit no float64 truncation warnings when x64 is disabled, keep float64 precision when
jax_enable_x64 is enabled, and preserve sealed dendritic_pharmacology_v2/v3 receipts
under jax_enable_x64=True (the mode in which those sealed receipts were generated).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jomission.integrated.dendritic_laminar_circuit import DendriticLaminarConfig
from jomission.integrated.dendritic_pharmacology_v2 import (
    _simulate_single_seed_v2,
    run_dendritic_pharmacology_v2_benchmark,
)
from jomission.integrated.dendritic_pharmacology_v3 import (
    _simulate_single_seed_v3,
    run_dendritic_pharmacology_v3_benchmark,
)
from jomission.integrated.pharmacology import make_closed_pk_mass_balance_check
from jomission.integrated.pharmacology_circuit_v2 import (
    _mean_field_observables,
    compute_pharmacological_fim_rank,
)
from jomission.integrated.receptors_v2 import (
    ExtendedReceptorModulation as ExtendedReceptorModulationV2,
    simulate_pkpd_bolus_infusion_trajectory,
)
from jomission.integrated.receptors_v3 import (
    ExtendedReceptorModulation as ExtendedReceptorModulationV3,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_JSON = REPO_ROOT / "results" / "integrated_city" / "dendritic_pharmacology_v2.json"
V3_JSON = REPO_ROOT / "results" / "integrated_city" / "dendritic_pharmacology_v3.json"


def _is_f64_truncation_warning(warning: warnings.WarningMessage) -> bool:
    msg = str(warning.message)
    return "Explicitly requested dtype float64" in msg or "truncated to dtype float32" in msg


def _assert_receipt_match(
    live: dict,
    sealed: dict,
    label: str,
    *,
    scalar_atol: float = 0.0,
) -> None:
    assert live["all_passed"] == sealed["all_passed"], f"{label}: all_passed mismatch"
    assert live["checks"] == sealed["checks"], f"{label}: checks mismatch"
    assert set(live["conditions"]) == set(sealed["conditions"]), f"{label}: condition keys mismatch"
    assert abs(float(live["max_kirchhoff_error_nA"]) - float(sealed["max_kirchhoff_error_nA"])) == 0.0
    for cname, scond in sealed["conditions"].items():
        lcond = live["conditions"][cname]
        for rk in ("E", "PV", "SOM", "VIP"):
            diff = abs(float(lcond["rates_hz"][rk]) - float(scond["rates_hz"][rk]))
            assert diff == 0.0, f"{label}.{cname}.rates_hz.{rk}: diff={diff!r}"
        for sk in (
            "mean_v_d_mV",
            "mean_v_s_mV",
            "dipole_power_Am2",
            "eeg_rms_V",
            "meg_rms_T",
            "kirchhoff_error_max_nA",
        ):
            diff = abs(float(lcond[sk]) - float(scond[sk]))
            tol = 0.0 if sk == "kirchhoff_error_max_nA" else scalar_atol
            assert diff <= tol, f"{label}.{cname}.{sk}: diff={diff!r} > tol={tol!r}"
        lc2s = lcond["cross_to_self_full_csd_float32"]
        sc2s = scond["cross_to_self_full_csd_float32"]
        for ak in ("M", "P_self", "P_cross"):
            diff = float(
                np.max(np.abs(np.asarray(lc2s[ak], dtype=np.float64) - np.asarray(sc2s[ak], dtype=np.float64)))
            )
            assert diff == 0.0, f"{label}.{cname}.c2s.{ak}: max_abs_diff={diff!r}"


def test_v2_v3_and_pcv2_no_f64_warnings_x64_false() -> None:
    """Under x64=False, no float64 truncation warnings emit and outputs stay finite float32.

    Note: sealed dendritic_pharmacology_v2/v3 receipts were generated under jax_enable_x64=True
    (under x64=False, even pre-migration float64 literals silently truncate and flip
    propofol_suppresses_dipole_power from True to False in v2). Exact sealed parity is
    therefore verified under jax_enable_x64=True below.
    """
    prev_x64 = jax.config.jax_enable_x64
    cfg = DendriticLaminarConfig(duration_ms=200.0, warmup_ms=50.0)
    try:
        jax.config.update("jax_enable_x64", False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            out_v2 = _simulate_single_seed_v2(
                jax.random.PRNGKey(10601), cfg, ExtendedReceptorModulationV2.identity("Baseline")
            )
            out_v3 = _simulate_single_seed_v3(
                jax.random.PRNGKey(10901), cfg, ExtendedReceptorModulationV3.identity("Baseline")
            )
            obs = _mean_field_observables(
                jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float32),
                (1.0, 1.0, 1.0, 1.0),
            )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    f64_warnings = [w for w in caught if _is_f64_truncation_warning(w)]
    assert f64_warnings == [], (
        f"Unexpected float64 truncation warnings ({len(f64_warnings)}): "
        f"{[str(w.message) for w in f64_warnings[:5]]}"
    )
    for label, out in (("v2", out_v2), ("v3", out_v3)):
        for key, arr in out.items():
            assert arr.dtype == jnp.float32, f"{label}.{key}: expected float32, got {arr.dtype}"
            assert np.all(np.isfinite(np.asarray(arr))), f"{label}.{key}: non-finite under x64=False"
    assert obs.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(obs)))


def test_v2_v3_and_pcv2_preserve_float64_and_sealed_parity_x64_true() -> None:
    sealed_v2 = json.loads(V2_JSON.read_text(encoding="utf-8"))
    sealed_v3 = json.loads(V3_JSON.read_text(encoding="utf-8"))
    prev_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", True)
        cfg = DendriticLaminarConfig(duration_ms=40.0, warmup_ms=10.0)
        out_v2 = _simulate_single_seed_v2(
            jax.random.PRNGKey(10601), cfg, ExtendedReceptorModulationV2.identity("Baseline")
        )
        out_v3 = _simulate_single_seed_v3(
            jax.random.PRNGKey(10901), cfg, ExtendedReceptorModulationV3.identity("Baseline")
        )
        obs = _mean_field_observables(
            jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float64),
            (1.0, 1.0, 1.0, 1.0),
        )
        for label, out in (("v2", out_v2), ("v3", out_v3)):
            for key, arr in out.items():
                assert arr.dtype == jnp.float64, f"{label}.{key}: expected float64, got {arr.dtype}"
                assert np.all(np.isfinite(np.asarray(arr))), f"{label}.{key}: non-finite under x64"
        assert obs.dtype == jnp.float64
        assert np.all(np.isfinite(np.asarray(obs)))

        live_v2 = run_dendritic_pharmacology_v2_benchmark(seeds=sealed_v2["seeds"])
        live_v3 = run_dendritic_pharmacology_v3_benchmark(seeds=sealed_v3["seeds"])
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    # v2 reproduces sealed receipt bit-identically (0.0 across all fields).
    _assert_receipt_match(live_v2, sealed_v2, "v2", scalar_atol=0.0)
    # v3 reproduces all checks/rates/c2s bit-identically; baseline beaa20b4 vs sealed v3
    # already differs by 1 ULP (~7.1e-15 mV in mean_v_s_mV) under jax 0.11.2.
    _assert_receipt_match(live_v3, sealed_v3, "v3", scalar_atol=1e-13)


def test_x64_helpers_restore_global_flag_when_called_under_x64_false() -> None:
    prev_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", False)
        assert jax.config.jax_enable_x64 is False

        pk = make_closed_pk_mass_balance_check(n_steps=10)
        assert pk["passed"] is True
        assert jax.config.jax_enable_x64 is False

        fim = compute_pharmacological_fim_rank()
        assert fim["rank_lifted_by_pharmacology"] is True
        assert jax.config.jax_enable_x64 is False

        traj = simulate_pkpd_bolus_infusion_trajectory(n_steps=10, infusion_steps=4)
        assert traj["passed"] is True
        assert jax.config.jax_enable_x64 is False
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_pkpd_bolus_infusion_snapshots_bit_identical_across_x64() -> None:
    prev_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", True)
        traj_64 = simulate_pkpd_bolus_infusion_trajectory(n_steps=120, infusion_steps=30)
        assert jax.config.jax_enable_x64 is True

        jax.config.update("jax_enable_x64", False)
        traj_32 = simulate_pkpd_bolus_infusion_trajectory(n_steps=120, infusion_steps=30)
        assert jax.config.jax_enable_x64 is False
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    assert len(traj_32["snapshots"]) == len(traj_64["snapshots"])
    diffs: list[str] = []
    for s32, s64 in zip(traj_32["snapshots"], traj_64["snapshots"]):
        assert s32["step"] == s64["step"]
        assert s32["time_s"] == s64["time_s"]
        assert s32["c_effect"] == s64["c_effect"]
        for key, v64 in s64["modulation"].items():
            v32 = s32["modulation"][key]
            if isinstance(v64, float) and v32 != v64:
                diffs.append(
                    f"step={s64['step']} key={key} x64_false={v32!r} x64_true={v64!r} delta={abs(v32 - v64):.3e}"
                )
            elif not isinstance(v64, float):
                assert v32 == v64
    assert diffs == [], f"snapshot modulation differs under x64=False vs x64=True: {diffs}"

    # Also verify x64 is restored if drug_fn raises during snapshot construction.
    def _boom(_c: float):
        raise RuntimeError("snapshot boom")

    try:
        jax.config.update("jax_enable_x64", False)
        try:
            simulate_pkpd_bolus_infusion_trajectory(drug_fn=_boom, n_steps=5, infusion_steps=2)
        except RuntimeError as exc:
            assert str(exc) == "snapshot boom"
        else:
            raise AssertionError("expected RuntimeError from _boom")
        assert jax.config.jax_enable_x64 is False
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
