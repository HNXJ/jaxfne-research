"""Regression tests for biophys-oed XLA cache wiring and Stage 1/2 FIM checks (jaxfne>=0.5.20)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "works" / "biophys-oed" / "info" / "reproduce_biophys_oed_10seeds_0519.py"
RECEIPT = ROOT / "works" / "biophys-oed" / "data" / "biophys_oed_0520_xla_cache_and_fim_check_v1.json"


def _load_strict_json(path: Path) -> dict:
    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-strict RFC 8259 JSON constant: {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def test_runner_wires_compile_cache_and_respects_opt_out(monkeypatch, tmp_path: Path) -> None:
    """Runner must expose opt-out flags and honor JOMISSION_ENABLE_XLA_CACHE=0."""
    from jomission.harness import compile_cache

    src = RUNNER.read_text(encoding="utf-8")
    assert "enable_xla_cache" in src
    assert "disable_xla_cache" in src
    assert "--no-xla-cache" in src
    assert "--xla-cache-dir" in src

    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    info = compile_cache.enable_xla_cache(tmp_path / "xla_cache")
    assert info["enabled"] is False
    assert info["runtime_enabled"] is False
    assert info["status"] == "disabled"


def test_receipt_xla_cache_and_bit_identity() -> None:
    assert RECEIPT.exists(), f"Missing receipt: {RECEIPT}"
    data = _load_strict_json(RECEIPT)
    assert data["schema"] == "biophys_oed_0520_xla_cache_and_fim_check_v1"
    assert data["work"] == "biophys-oed"
    assert data["jaxfne_version"] == "0.5.20"
    assert data["platform"] == "cpu"
    assert data["empirical_omission_data_accessed"] is False

    bench = data["xla_cache_benchmark"]
    assert bench["cold"]["xla_cache"]["enabled"] is True
    assert bench["cold"]["xla_cache"]["runtime_enabled"] is True
    assert bench["warm"]["xla_cache"]["enabled"] is True
    assert bench["warm"]["xla_cache"]["runtime_enabled"] is True
    assert bench["opt_out_env"]["xla_cache"]["enabled"] is False
    assert bench["opt_out_env"]["xla_cache"]["runtime_enabled"] is False
    assert bench["cold"]["cache_after"]["mode_octal"] == "0o700"
    assert bench["cold"]["cache_after"]["bytes"] > 0
    assert bench["cold"]["cache_after"]["files"] > 0
    assert bench["bit_identical_cold_warm"] is True
    assert bench["bit_identical_cold_opt_out"] is True
    assert bench["speedup_wall_cold_over_warm"] > 1.0
    assert bench["speedup_batch_cold_over_warm"] > 1.0


def test_receipt_identifiability_stage1_stage2_invariants() -> None:
    data = _load_strict_json(RECEIPT)
    audit = data["identifiability_audit"]
    assert audit["permutation_nullity"]["max_abs_delta_meg_T"] == 0.0
    assert audit["permutation_nullity"]["max_abs_delta_eeg_V"] == 0.0
    assert audit["permutation_nullity"]["permutation_nullity_verified"] is True

    for dom in ("sensory", "motor", "cognitive"):
        np_id = audit["null_perturbation_identity"][dom]
        assert np_id["max_abs_delta_meg_T"] == 0.0
        assert np_id["max_abs_delta_eeg_V"] == 0.0
        assert np_id["max_abs_delta_feat_joint"] == 0.0

        # Stage 1: jacfwd agrees with centered FD within 2e-4 (float32) across both feature modes
        for fmode in ("raw", "linear_unbiased"):
            s1 = audit["stage1_ad_vs_centered_fd"][dom][fmode]
            assert s1["best_rel_frob_err"] < 2.0e-4

        # Stage 2: folded Joint_MEG_EEG is full rank, no silent columns, beats MEG_only & EEG_only
        folded = audit["stage2_fim_full_spectrum"][dom]["folded"]
        joint = folded["Joint_MEG_EEG"]
        assert joint["rank_rel_1e6"] == 4
        assert joint["silent_zero_cols"] == []
        assert joint["log_det_fim"] > folded["MEG_only"]["log_det_fim"]
        assert joint["log_det_fim"] > folded["EEG_only"]["log_det_fim"]
        assert all(math.isfinite(ev) and ev > 0.0 for ev in joint["eigenvalues_asc"])

        # Sarvas radial-only MEG silence must be detected as all 4 silent zero columns and rank 0
        rad_meg = audit["stage2_fim_full_spectrum"][dom]["radial_only"]["MEG_only"]
        assert rad_meg["rank_rel_1e6"] == 0
        assert rad_meg["condition_number"] is None
        assert rad_meg["condition_number_is_infinite"] is True
        assert len(rad_meg["silent_zero_cols"]) == 4
        assert all(ev == 0.0 for ev in rad_meg["eigenvalues_asc"])

        # Pharmacology OED strictly improves log_det_fim and reduces condition number vs Passive (LinearUnbiased)
        pvso = audit["stage2_fim_full_spectrum"][dom]["passive_vs_oed_linear_unbiased"]
        assert pvso["OED_LinearUnbiased"]["log_det_fim"] > pvso["Passive_LinearUnbiased"]["log_det_fim"]
        assert pvso["OED_LinearUnbiased"]["condition_number"] < pvso["Passive_LinearUnbiased"]["condition_number"]


def test_live_null_perturbation_and_radial_meg_silence() -> None:
    """Live jaxfne 0.5.20 check: ReceptorModulation.identity == 0.0 delta and radial MEG is silent."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from jomission.integrated.inverse_meg_eeg_spiking import (
        _build_head_ops,
        build_domain_drive_schedule,
        build_species_biophysics,
        compute_modal_identifiability_fim,
        forward_laminar_observables,
    )
    from jomission.integrated.pharmacology import ReceptorModulation

    bio = build_species_biophysics("human", conductivity_s_per_m=0.33)
    head = _build_head_ops(bio)
    sched = build_domain_drive_schedule("sensory", dt_ms=2.0)
    th = jnp.asarray(sched["theta_true"], dtype=jnp.float32)
    drv = jnp.asarray(sched["drive_t"], dtype=jnp.float32)

    out_none = forward_laminar_observables(th, drv, head, bio, dt_ms=2.0, pharm=None)
    out_id = forward_laminar_observables(
        th, drv, head, bio, dt_ms=2.0, pharm=ReceptorModulation.identity(label="id")
    )
    assert float(jnp.max(jnp.abs(out_none["feat_joint"] - out_id["feat_joint"]))) == 0.0

    rad = compute_modal_identifiability_fim("sensory", dt_ms=2.0, radial_only=True)
    assert rad["MEG_only"]["rank"] == 0
    assert rad["Joint_MEG_EEG"]["rank"] == 4
    assert np.isfinite(rad["Joint_MEG_EEG"]["log_det_fim"])
    for key in ("eigenvalues_asc", "col_l2_norms", "weakest_eigvec"):
        assert key in rad["MEG_only"]
        assert key in rad["Joint_MEG_EEG"]
    joint_v = np.array(list(rad["Joint_MEG_EEG"]["weakest_eigvec"].values()), dtype=np.float64)
    np.testing.assert_allclose(np.linalg.norm(joint_v), 1.0, rtol=1e-12, atol=1e-12)


def test_fim_stats_scale_relative_rank_and_diagnostics() -> None:
    """Scale-relative FIM rank avoids max(1.0, max_eig) floor and exposes spectral diagnostics."""
    from jomission.integrated.inverse_meg_eeg_spiking import (
        PARAM_NAMES,
        _fim_stats_from_jacobian,
    )

    # (a) Scaled-down full-rank Jacobian (J ~ 1e-4 => max_eig ~ 4e-6, min_eig ~ 4e-8 under sigma=0.05)
    # Under the old 1e-6 * max(1.0, max_eig) floor, all eigs < 1e-6 except the largest => wrong rank.
    diag_vals = np.array([1.0e-4, 5.0e-5, 2.0e-5, 1.0e-5], dtype=np.float64)
    j_scaled = np.diag(diag_vals)
    sigma = 0.05
    stats = _fim_stats_from_jacobian(j_scaled, sigma=sigma)
    assert stats["rank"] == 4
    assert len(stats["eigenvalues_asc"]) == 4
    assert stats["eigenvalues_asc"] == sorted(stats["eigenvalues_asc"])
    assert set(stats["col_l2_norms"].keys()) == set(PARAM_NAMES)
    assert set(stats["weakest_eigvec"].keys()) == set(PARAM_NAMES)

    # (c) weakest_eigvec is unit-norm and satisfies F @ v ≈ lambda_min * v
    fim_expected = (j_scaled.T @ j_scaled) / (sigma**2)
    v = np.array([stats["weakest_eigvec"][k] for k in PARAM_NAMES], dtype=np.float64)
    lam_min = float(stats["eigenvalues_asc"][0])
    np.testing.assert_allclose(np.linalg.norm(v), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fim_expected @ v, lam_min * v, rtol=1e-10, atol=1e-12)

    # (b) All-zero Jacobian (radial-only MEG analog) still reports exact rank == 0
    zero_stats = _fim_stats_from_jacobian(np.zeros((8, 4), dtype=np.float64), sigma=sigma)
    assert zero_stats["rank"] == 0
    assert all(ev == 0.0 for ev in zero_stats["eigenvalues_asc"])
    assert all(v == 0.0 for v in zero_stats["col_l2_norms"].values())
