"""Regression tests for hoisted/cached JIT compilation in sim_engine."""
from __future__ import annotations

import jax
import numpy as np

from jomission.fixation_hierarchy import sim_engine
from jomission.fixation_hierarchy.hierarchy_7area import Hierarchy7Config
from jomission.integrated.pharmacology import ReceptorModulation


def _make_stream(n_beats: int = 4, soa_s: float = 1.0, *, dt_ms: float = 5.0, n_feat: int = 2) -> np.ndarray:
    n_soa = int(round((soa_s * 1000.0) / dt_ms))
    n_on = n_soa // 2
    arr = np.zeros((1, n_beats * n_soa, n_feat), dtype=np.float32)
    for b in range(n_beats):
        s0 = b * n_soa
        arr[0, s0 : s0 + n_on, 0] = 1.0
    return arr


def test_compiled_run_batch_cache_is_bounded() -> None:
    info = sim_engine._get_compiled_run_batch.cache_info()
    assert info.maxsize is not None and info.maxsize <= 64


def test_repeat_call_reuses_compiled_graph_zero_recompiles(monkeypatch) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    monkeypatch.setenv("JOMISSION_JAX_CACHE", "0")

    sim_engine._get_compiled_run_batch.cache_clear()
    stim = _make_stream(n_beats=3, soa_s=1.0, dt_ms=5.0, n_feat=2)
    cfg = Hierarchy7Config(n_feat=2, dt_ms=5.0, use_transition_predictor=True)

    r1 = sim_engine.simulate_7area_trial_batch(
        [1001], stim, cfg, use_adaptive_ioi=True, enable_omission_gate=True
    )
    info1 = sim_engine._get_compiled_run_batch.cache_info()
    assert info1.misses == 1
    assert info1.hits == 0

    r2 = sim_engine.simulate_7area_trial_batch(
        [1001], stim, cfg, use_adaptive_ioi=True, enable_omission_gate=True
    )
    info2 = sim_engine._get_compiled_run_batch.cache_info()
    assert info2.misses == 1
    assert info2.hits == 1

    # Different seed with identical config/shape must also reuse the compiled graph.
    r3 = sim_engine.simulate_7area_trial_batch(
        [1002], stim, cfg, use_adaptive_ioi=True, enable_omission_gate=True
    )
    info3 = sim_engine._get_compiled_run_batch.cache_info()
    assert info3.misses == 1
    assert info3.hits == 2

    for k in r1:
        assert np.array_equal(r1[k], r2[k]), f"non-identical repeat for {k}"
    assert not np.array_equal(r1["r_e"], r3["r_e"])


def test_config_and_flag_changes_never_hit_stale_graph(monkeypatch) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    monkeypatch.setenv("JOMISSION_JAX_CACHE", "0")

    sim_engine._get_compiled_run_batch.cache_clear()
    stim = _make_stream(n_beats=3, soa_s=1.0, dt_ms=5.0, n_feat=2)
    base_cfg = Hierarchy7Config(n_feat=2, dt_ms=5.0)

    r_base = sim_engine.simulate_7area_trial_batch(
        [1001], stim, base_cfg, use_adaptive_ioi=False, enable_omission_gate=True, fixed_ioi_s=0.8
    )
    assert np.allclose(r_base["t_hat_t"], 0.8)

    # fixed_ioi_s change
    r_ioi = sim_engine.simulate_7area_trial_batch(
        [1001], stim, base_cfg, use_adaptive_ioi=False, enable_omission_gate=True, fixed_ioi_s=1.4
    )
    assert np.allclose(r_ioi["t_hat_t"], 1.4)

    # enable_omission_gate change
    r_nogate = sim_engine.simulate_7area_trial_batch(
        [1001], stim, base_cfg, use_adaptive_ioi=False, enable_omission_gate=False, fixed_ioi_s=0.8
    )
    assert np.all(r_nogate["gate_t"] == 0.0)

    # cfg boolean field change (use_std)
    cfg_nostd = Hierarchy7Config(n_feat=2, dt_ms=5.0, use_std=False)
    r_nostd = sim_engine.simulate_7area_trial_batch(
        [1001], stim, cfg_nostd, use_adaptive_ioi=False, enable_omission_gate=True, fixed_ioi_s=0.8
    )
    assert not np.array_equal(r_base["r_e"], r_nostd["r_e"])

    # ReceptorModulation change
    mod_drug = ReceptorModulation(g_gabaa_mult=1.5)
    r_mod = sim_engine.simulate_7area_trial_batch(
        [1001], stim, base_cfg, mod=mod_drug, use_adaptive_ioi=False, enable_omission_gate=True, fixed_ioi_s=0.8
    )
    assert not np.array_equal(r_base["r_e"], r_mod["r_e"])

    # dt_ms / n_steps change
    stim_dt25 = _make_stream(n_beats=2, soa_s=1.0, dt_ms=2.5, n_feat=2)
    cfg_dt25 = Hierarchy7Config(n_feat=2, dt_ms=2.5)
    r_dt25 = sim_engine.simulate_7area_trial_batch(
        [1001], stim_dt25, cfg_dt25, use_adaptive_ioi=False, enable_omission_gate=True, fixed_ioi_s=0.8
    )
    assert r_dt25["r_e"].shape[1] == stim_dt25.shape[1]

    # n_feat change
    stim_f4 = _make_stream(n_beats=2, soa_s=1.0, dt_ms=5.0, n_feat=4)
    cfg_f4 = Hierarchy7Config(n_feat=4, dt_ms=5.0)
    r_f4 = sim_engine.simulate_7area_trial_batch(
        [1001], stim_f4, cfg_f4, use_adaptive_ioi=False, enable_omission_gate=True, fixed_ioi_s=0.8
    )
    assert r_f4["r_e_feat"].shape[-1] == 4

    # jax_enable_x64 flag must partition the cache key
    info_pre_x64 = sim_engine._get_compiled_run_batch.cache_info()
    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", not prev_x64)
        sim_engine.simulate_7area_trial_batch(
            [1001], stim, base_cfg, use_adaptive_ioi=False, enable_omission_gate=True, fixed_ioi_s=0.8
        )
        info_post_x64 = sim_engine._get_compiled_run_batch.cache_info()
        assert info_post_x64.misses == info_pre_x64.misses + 1
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    info_final = sim_engine._get_compiled_run_batch.cache_info()
    assert info_final.misses == 8
    assert info_final.hits == 0
