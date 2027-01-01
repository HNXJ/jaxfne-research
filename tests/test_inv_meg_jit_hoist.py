"""Regression tests for bounded LRU-cached JIT helpers in inverse_meg_eeg_spiking."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jomission.integrated import inverse_meg_eeg_spiking as inv
from jomission.integrated.core import _MOD_NUMERIC_FIELDS
from jomission.integrated.pharmacology import ReceptorModulation


def _uncached_single_ref(
    obs_feat_joint: np.ndarray,
    drive_t: np.ndarray,
    head_ops: dict[str, object],
    bio: inv.SpeciesBiophysics,
    *,
    dt_ms: float = 2.0,
    n_iter: int = 5,
    prior_weight: float = 1e-3,
) -> dict[str, object]:
    y_obs = jnp.asarray(obs_feat_joint, dtype=jnp.float32)
    drive_j = jnp.asarray(drive_t, dtype=jnp.float32)

    def _residual(th: jax.Array) -> jax.Array:
        pred = inv.forward_laminar_observables(th, drive_j, head_ops, bio, dt_ms=dt_ms)["feat_joint"]
        data_res = pred - y_obs
        prior_res = jnp.float32(np.sqrt(prior_weight)) * (th - inv._THETA_PRIOR)
        return jnp.concatenate([data_res, prior_res], axis=0)

    res_and_jac = jax.jit(lambda th: (_residual(th), jax.jacfwd(_residual)(th)))
    th = inv._THETA_PRIOR
    lam = 1e-2
    r_vec, j_mat = res_and_jac(th)
    loss = float(jnp.sum(r_vec**2))
    for _ in range(int(n_iter)):
        jtj = j_mat.T @ j_mat
        jtr = j_mat.T @ r_vec
        step = -jnp.linalg.solve(jtj + lam * jnp.eye(4, dtype=jnp.float32), jtr)
        th_cand = jnp.clip(th + step, inv._THETA_MIN, inv._THETA_MAX)
        r_cand, j_cand = res_and_jac(th_cand)
        loss_cand = float(jnp.sum(r_cand**2))
        if loss_cand < loss:
            th, r_vec, j_mat, loss = th_cand, r_cand, j_cand, loss_cand
            lam = max(1e-5, lam * 0.5)
        else:
            lam = min(1e4, lam * 5.0)
    pred_full = inv.forward_laminar_observables(th, drive_j, head_ops, bio, dt_ms=dt_ms)
    return {
        "theta_hat": np.asarray(th, dtype=np.float64),
        "final_loss": float(loss),
        "r_e_hat": np.asarray(pred_full["r_e"], dtype=np.float64),
        "r_pv_hat": np.asarray(pred_full["r_pv"], dtype=np.float64),
        "r_sst_hat": np.asarray(pred_full["r_sst"], dtype=np.float64),
        "i_ax_hat_nA": np.asarray(pred_full["i_ax_nA"], dtype=np.float64),
    }


def _uncached_oed_ref(
    obs_feat_stacked: np.ndarray,
    drive_t: np.ndarray,
    head_ops: dict[str, object],
    bio: inv.SpeciesBiophysics,
    protocol: list[ReceptorModulation],
    *,
    dt_ms: float = 2.0,
    n_iter: int = 5,
    prior_weight: float = 1e-3,
) -> dict[str, object]:
    y_obs = jnp.asarray(obs_feat_stacked, dtype=jnp.float32)
    drive_j = jnp.asarray(drive_t, dtype=jnp.float32)

    def _residual(th: jax.Array) -> jax.Array:
        preds = [
            inv.forward_laminar_observables(th, drive_j, head_ops, bio, dt_ms=dt_ms, pharm=p)["feat_joint"]
            for p in protocol
        ]
        data_res = jnp.concatenate(preds, axis=0) - y_obs
        prior_res = jnp.float32(np.sqrt(prior_weight)) * (th - inv._THETA_PRIOR)
        return jnp.concatenate([data_res, prior_res], axis=0)

    res_and_jac = jax.jit(lambda th: (_residual(th), jax.jacfwd(_residual)(th)))
    th = inv._THETA_PRIOR
    lam = 1e-2
    r_vec, j_mat = res_and_jac(th)
    loss = float(jnp.sum(r_vec**2))
    for _ in range(int(n_iter)):
        jtj = j_mat.T @ j_mat
        jtr = j_mat.T @ r_vec
        step = -jnp.linalg.solve(jtj + lam * jnp.eye(4, dtype=jnp.float32), jtr)
        th_cand = jnp.clip(th + step, inv._THETA_MIN, inv._THETA_MAX)
        r_cand, j_cand = res_and_jac(th_cand)
        loss_cand = float(jnp.sum(r_cand**2))
        if loss_cand < loss:
            th, r_vec, j_mat, loss = th_cand, r_cand, j_cand, loss_cand
            lam = max(1e-5, lam * 0.5)
        else:
            lam = min(1e4, lam * 5.0)
    pred_base = inv.forward_laminar_observables(th, drive_j, head_ops, bio, dt_ms=dt_ms, pharm=None)
    return {
        "theta_hat": np.asarray(th, dtype=np.float64),
        "final_loss": float(loss),
        "r_e_hat": np.asarray(pred_base["r_e"], dtype=np.float64),
        "r_pv_hat": np.asarray(pred_base["r_pv"], dtype=np.float64),
        "r_sst_hat": np.asarray(pred_base["r_sst"], dtype=np.float64),
        "i_ax_hat_nA": np.asarray(pred_base["i_ax_nA"], dtype=np.float64),
    }


def _assert_exact_parity(got: dict[str, object], ref: dict[str, object]) -> None:
    for key in ("theta_hat", "final_loss", "r_e_hat", "r_pv_hat", "r_sst_hat", "i_ax_hat_nA"):
        g = np.asarray(got[key], dtype=np.float64)
        r = np.asarray(ref[key], dtype=np.float64)
        assert np.array_equal(g, r), f"bit-identity mismatch on {key}: max|d|={np.max(np.abs(g - r))}"
        assert float(np.max(np.abs(g - r))) == 0.0, key


def _make_inputs(dt_ms: float = 2.0):
    hum_bio = inv.build_species_biophysics("human", conductivity_s_per_m=0.33)
    hum_head = inv._build_head_ops(hum_bio)
    sched_s = inv.build_domain_drive_schedule("sensory", dt_ms=dt_ms)
    sched_m = inv.build_domain_drive_schedule("motor", dt_ms=dt_ms)
    proto = inv.build_perturbation_oed_protocol()

    th_j = jnp.asarray(sched_s["theta_true"], dtype=jnp.float32)
    drv_s = sched_s["drive_t"]
    drv_m = sched_m["drive_t"]
    drv_sj = jnp.asarray(drv_s, dtype=jnp.float32)

    obs_joint = np.asarray(
        inv.forward_laminar_observables(th_j, drv_sj, hum_head, hum_bio, dt_ms=dt_ms)["feat_joint"],
        dtype=np.float64,
    )
    obs_joint_alt = obs_joint + 0.01 * np.linspace(-1.0, 1.0, obs_joint.size)

    obs_stack = np.concatenate(
        [
            np.asarray(
                inv.forward_laminar_observables(th_j, drv_sj, hum_head, hum_bio, dt_ms=dt_ms, pharm=p)["feat_joint"],
                dtype=np.float64,
            )
            for p in proto
        ],
        axis=0,
    )
    obs_stack_alt = obs_stack + 0.01 * np.linspace(-1.0, 1.0, obs_stack.size)
    return hum_bio, hum_head, drv_s, drv_m, obs_joint, obs_joint_alt, proto, obs_stack, obs_stack_alt


@pytest.mark.parametrize(
    "cache_fn",
    [inv._get_compiled_single_res_and_jac, inv._get_compiled_oed_res_and_jac],
)
def test_inv_meg_caches_are_bounded(cache_fn) -> None:
    info = cache_fn.cache_info()
    assert info.maxsize is not None and 0 < info.maxsize <= 64


def test_single_inv_meg_cache_reuse_partition_and_bit_identity(monkeypatch) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    monkeypatch.setenv("JOMISSION_JAX_CACHE", "0")
    cache = inv._get_compiled_single_res_and_jac
    cache.cache_clear()

    hum_bio, hum_head, drv_s, drv_m, obs_joint, obs_joint_alt, _, _, _ = _make_inputs(dt_ms=2.0)

    r1 = inv.invert_meg_eeg_to_spiking(obs_joint, drv_s, hum_head, hum_bio, dt_ms=2.0, n_iter=5)
    assert cache.cache_info().misses == 1
    assert cache.cache_info().hits == 0

    # Different obs_feat_joint and drive_t reuse the cached compiled callable.
    r2 = inv.invert_meg_eeg_to_spiking(obs_joint_alt, drv_m, hum_head, hum_bio, dt_ms=2.0, n_iter=5)
    assert cache.cache_info().misses == 1
    assert cache.cache_info().hits == 1
    assert not np.array_equal(r1["theta_hat"], r2["theta_hat"])

    # Varying bio, dt_ms, prior_weight partitions the cache.
    bio_cond = inv.build_species_biophysics("human", conductivity_s_per_m=0.66)
    head_cond = inv._build_head_ops(bio_cond)
    inv.invert_meg_eeg_to_spiking(obs_joint, drv_s, head_cond, bio_cond, dt_ms=2.0, n_iter=2)
    assert cache.cache_info().misses == 2

    bio_mac = inv.build_species_biophysics("macaque", conductivity_s_per_m=0.33)
    inv.invert_meg_eeg_to_spiking(obs_joint, drv_s, hum_head, bio_mac, dt_ms=2.0, n_iter=2)
    assert cache.cache_info().misses == 3

    drv_dt4 = inv.build_domain_drive_schedule("sensory", dt_ms=4.0)["drive_t"]
    inv.invert_meg_eeg_to_spiking(obs_joint, drv_dt4, hum_head, hum_bio, dt_ms=4.0, n_iter=2)
    assert cache.cache_info().misses == 4

    inv.invert_meg_eeg_to_spiking(obs_joint, drv_s, hum_head, hum_bio, dt_ms=2.0, n_iter=2, prior_weight=2e-3)
    assert cache.cache_info().misses == 5

    # Varying jax_enable_x64 partitions the cache; restoring hits the original entry.
    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", not prev_x64)
        inv.invert_meg_eeg_to_spiking(obs_joint, drv_s, hum_head, hum_bio, dt_ms=2.0, n_iter=2)
        assert cache.cache_info().misses == 6
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    r_restored = inv.invert_meg_eeg_to_spiking(obs_joint, drv_s, hum_head, hum_bio, dt_ms=2.0, n_iter=5)
    assert cache.cache_info().misses == 6
    assert cache.cache_info().hits == 2
    _assert_exact_parity(r_restored, r1)

    # Exact 0.0 bit-identity against uncached reference on both inputs.
    ref1 = _uncached_single_ref(obs_joint, drv_s, hum_head, hum_bio, dt_ms=2.0, n_iter=5)
    ref2 = _uncached_single_ref(obs_joint_alt, drv_m, hum_head, hum_bio, dt_ms=2.0, n_iter=5)
    _assert_exact_parity(r1, ref1)
    _assert_exact_parity(r2, ref2)

    # Non-SphereForward head_ops falls back cleanly without disturbing cache counts.
    w_meg = jnp.asarray(hum_head["fwd_meg"].W)
    w_eeg = jnp.asarray(hum_head["fwd_eeg"].W)
    custom_head = {
        "fwd_meg": type("_F", (), {"apply": staticmethod(lambda q: q @ w_meg.T)})(),
        "fwd_eeg": type("_F", (), {"apply": staticmethod(lambda q: q @ w_eeg.T)})(),
    }
    misses_before = cache.cache_info().misses
    hits_before = cache.cache_info().hits
    r_custom = inv.invert_meg_eeg_to_spiking(obs_joint, drv_s, custom_head, hum_bio, dt_ms=2.0, n_iter=5)
    assert cache.cache_info().misses == misses_before
    assert cache.cache_info().hits == hits_before
    _assert_exact_parity(r_custom, ref1)


def test_oed_inv_meg_cache_reuse_partition_and_bit_identity(monkeypatch) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    monkeypatch.setenv("JOMISSION_JAX_CACHE", "0")
    cache = inv._get_compiled_oed_res_and_jac
    cache.cache_clear()

    hum_bio, hum_head, drv_s, drv_m, _, _, proto, obs_stack, obs_stack_alt = _make_inputs(dt_ms=2.0)

    r1 = inv.invert_meg_eeg_perturbation_oed(obs_stack, drv_s, hum_head, hum_bio, proto, dt_ms=2.0, n_iter=5)
    assert cache.cache_info().misses == 1
    assert cache.cache_info().hits == 0

    # Different obs_feat_stacked and drive_t hit the cache.
    r2 = inv.invert_meg_eeg_perturbation_oed(obs_stack_alt, drv_m, hum_head, hum_bio, proto, dt_ms=2.0, n_iter=5)
    assert cache.cache_info().misses == 1
    assert cache.cache_info().hits == 1
    assert not np.array_equal(r1["theta_hat"], r2["theta_hat"])

    # Label-only change in protocol hits the cache.
    proto_relabeled = [
        ReceptorModulation(
            **{**{k: getattr(p, k) for k in _MOD_NUMERIC_FIELDS}, "label": f"relabeled_{i}"}
        )
        for i, p in enumerate(proto)
    ]
    r_relabel = inv.invert_meg_eeg_perturbation_oed(
        obs_stack, drv_s, hum_head, hum_bio, proto_relabeled, dt_ms=2.0, n_iter=5
    )
    assert cache.cache_info().misses == 1
    assert cache.cache_info().hits == 2
    _assert_exact_parity(r_relabel, r1)

    # Varying bio, dt_ms, prior_weight, proto numeric field partitions the cache.
    bio_mac = inv.build_species_biophysics("macaque", conductivity_s_per_m=0.33)
    inv.invert_meg_eeg_perturbation_oed(obs_stack, drv_s, hum_head, bio_mac, proto, dt_ms=2.0, n_iter=2)
    assert cache.cache_info().misses == 2

    drv_dt4 = inv.build_domain_drive_schedule("sensory", dt_ms=4.0)["drive_t"]
    inv.invert_meg_eeg_perturbation_oed(obs_stack, drv_dt4, hum_head, hum_bio, proto, dt_ms=4.0, n_iter=2)
    assert cache.cache_info().misses == 3

    inv.invert_meg_eeg_perturbation_oed(
        obs_stack, drv_s, hum_head, hum_bio, proto, dt_ms=2.0, n_iter=2, prior_weight=2e-3
    )
    assert cache.cache_info().misses == 4

    proto_alt = list(proto)
    proto_alt[0] = ReceptorModulation(g_gabaa_mult=1.05, label="baseline")
    inv.invert_meg_eeg_perturbation_oed(obs_stack, drv_s, hum_head, hum_bio, proto_alt, dt_ms=2.0, n_iter=2)
    assert cache.cache_info().misses == 5

    # Signed zero partitions the cache on protocol numeric fields.
    # proto_p0 matches proto (vip_drive_add=+0.0) so it hits; proto_m0 (-0.0) misses.
    proto_p0 = list(proto)
    proto_p0[0] = ReceptorModulation(vip_drive_add=0.0, label="baseline")
    inv.invert_meg_eeg_perturbation_oed(obs_stack, drv_s, hum_head, hum_bio, proto_p0, dt_ms=2.0, n_iter=2)
    m_p0 = cache.cache_info().misses
    assert m_p0 == 5
    assert cache.cache_info().hits == 3
    proto_m0 = list(proto)
    proto_m0[0] = ReceptorModulation(vip_drive_add=-0.0, label="baseline")
    inv.invert_meg_eeg_perturbation_oed(obs_stack, drv_s, hum_head, hum_bio, proto_m0, dt_ms=2.0, n_iter=2)
    assert cache.cache_info().misses == m_p0 + 1

    # Varying jax_enable_x64 partitions the cache; restoring hits the original entry.
    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", not prev_x64)
        inv.invert_meg_eeg_perturbation_oed(obs_stack, drv_s, hum_head, hum_bio, proto, dt_ms=2.0, n_iter=2)
        assert cache.cache_info().misses == m_p0 + 2
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    r_restored = inv.invert_meg_eeg_perturbation_oed(obs_stack, drv_s, hum_head, hum_bio, proto, dt_ms=2.0, n_iter=5)
    assert cache.cache_info().misses == m_p0 + 2
    assert cache.cache_info().hits == 4
    _assert_exact_parity(r_restored, r1)

    # Exact 0.0 bit-identity against uncached reference on both inputs.
    ref1 = _uncached_oed_ref(obs_stack, drv_s, hum_head, hum_bio, proto, dt_ms=2.0, n_iter=5)
    ref2 = _uncached_oed_ref(obs_stack_alt, drv_m, hum_head, hum_bio, proto, dt_ms=2.0, n_iter=5)
    _assert_exact_parity(r1, ref1)
    _assert_exact_parity(r2, ref2)


def test_inv_meg_cold_compiles_positive_control_and_warm_zero(tmp_path: Path) -> None:
    script = tmp_path / "check_inv_meg_compiles.py"
    script.write_text(
        "\n".join(
            [
                "import sys",
                "import jax.numpy as jnp",
                "import numpy as np",
                "from jomission.integrated import inverse_meg_eeg_spiking as inv",
                "bio = inv.build_species_biophysics('human', conductivity_s_per_m=0.33)",
                "head = inv._build_head_ops(bio)",
                "sc_s = inv.build_domain_drive_schedule('sensory', dt_ms=2.0)",
                "sc_m = inv.build_domain_drive_schedule('motor', dt_ms=2.0)",
                "th_j = jnp.asarray(sc_s['theta_true'], dtype=jnp.float32)",
                "drv_s = sc_s['drive_t']",
                "drv_m = sc_m['drive_t']",
                "drv_sj = jnp.asarray(drv_s, dtype=jnp.float32)",
                "obs_joint = np.asarray(inv.forward_laminar_observables(th_j, drv_sj, head, bio, dt_ms=2.0)['feat_joint'], dtype=np.float64)",
                "obs_joint_alt = obs_joint + 0.01",
                "proto = inv.build_perturbation_oed_protocol()",
                "obs_stack = np.concatenate([np.asarray(inv.forward_laminar_observables(th_j, drv_sj, head, bio, dt_ms=2.0, pharm=p)['feat_joint'], dtype=np.float64) for p in proto], axis=0)",
                "obs_stack_alt = obs_stack + 0.01",
                "print('MARKER_SINGLE_COLD_START', file=sys.stderr, flush=True)",
                "inv.invert_meg_eeg_to_spiking(obs_joint, drv_s, head, bio, dt_ms=2.0, n_iter=3)",
                "print('MARKER_SINGLE_COLD_END', file=sys.stderr, flush=True)",
                "print('MARKER_SINGLE_WARM_START', file=sys.stderr, flush=True)",
                "inv.invert_meg_eeg_to_spiking(obs_joint_alt, drv_m, head, bio, dt_ms=2.0, n_iter=3)",
                "print('MARKER_SINGLE_WARM_END', file=sys.stderr, flush=True)",
                "print('MARKER_OED_COLD_START', file=sys.stderr, flush=True)",
                "inv.invert_meg_eeg_perturbation_oed(obs_stack, drv_s, head, bio, proto, dt_ms=2.0, n_iter=3)",
                "print('MARKER_OED_COLD_END', file=sys.stderr, flush=True)",
                "print('MARKER_OED_WARM_START', file=sys.stderr, flush=True)",
                "inv.invert_meg_eeg_perturbation_oed(obs_stack_alt, drv_m, head, bio, proto, dt_ms=2.0, n_iter=3)",
                "print('MARKER_OED_WARM_END', file=sys.stderr, flush=True)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parents[1])
    prev_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{prev_pypath}" if prev_pypath else repo_root
    env["JAX_PLATFORMS"] = "cpu"
    env["JOMISSION_ENABLE_XLA_CACHE"] = "0"
    env["JOMISSION_JAX_CACHE"] = "0"
    env["JAX_LOG_COMPILES"] = "1"
    proc = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    log = proc.stderr
    for tag in ("SINGLE", "OED"):
        cs = log.index(f"MARKER_{tag}_COLD_START")
        ce = log.index(f"MARKER_{tag}_COLD_END")
        ws = log.index(f"MARKER_{tag}_WARM_START")
        we = log.index(f"MARKER_{tag}_WARM_END")
        cold_compiles = [ln for ln in log[cs:ce].splitlines() if "Finished XLA compilation" in ln]
        warm_compiles = [ln for ln in log[ws:we].splitlines() if "Finished XLA compilation" in ln]
        assert len(cold_compiles) >= 1, f"{tag} positive control failed: expected >= 1 cold compile"
        assert warm_compiles == [], f"{tag} warm repeat recompiled: {warm_compiles}"
