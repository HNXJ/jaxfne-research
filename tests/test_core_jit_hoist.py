"""Regression tests for bounded LRU-cached JIT helpers in integrated core modules."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jomission.integrated import (
    core,
    dendritic_laminar_circuit as dlc,
    pharmacology_circuit_v2 as v2,
)
from jomission.integrated.pharmacology import (
    ReceptorModulation,
    ketamine_nmda_modulation,
    propofol_gabaa_modulation,
)
from jomission.integrated.thalamocortical import ThalamocorticalConfig

_CACHES = (
    ("dendritic_laminar_circuit", dlc._get_compiled_sim),
    ("core", core._get_compiled_column_batch_sim),
    ("pharmacology_circuit_v2", v2._get_compiled_city_v2_batch_sim),
)


@pytest.mark.parametrize("name,cache_fn", _CACHES)
def test_compiled_sim_cache_is_bounded(name: str, cache_fn) -> None:
    info = cache_fn.cache_info()
    assert info.maxsize is not None and 0 < info.maxsize <= 64, name


def test_dendritic_laminar_cache_reuse_partition_and_bit_identity(monkeypatch) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    monkeypatch.setenv("JOMISSION_JAX_CACHE", "0")
    dlc._get_compiled_sim.cache_clear()

    cfg_a = dlc.DendriticLaminarConfig()
    cfg_b = dlc.DendriticLaminarConfig(g_ax=0.45)

    r1 = dlc.simulate_dendritic_laminar_condition({}, [10351], cfg=cfg_a)
    assert dlc._get_compiled_sim.cache_info().misses == 1
    assert dlc._get_compiled_sim.cache_info().hits == 0

    r2 = dlc.simulate_dendritic_laminar_condition({}, [10351], cfg=cfg_a)
    assert dlc._get_compiled_sim.cache_info().misses == 1
    assert dlc._get_compiled_sim.cache_info().hits == 1
    for field in (
        "mean_v_d_mV",
        "mean_v_s_mV",
        "dipole_power_Am2",
        "eeg_rms_V",
        "meg_rms_T",
        "kirchhoff_error_max_nA",
    ):
        assert r1[field] == r2[field], field
    assert r1["rates_hz"] == r2["rates_hz"]
    assert np.array_equal(
        np.asarray(r1["cross_to_self_float32"]["M"], dtype=np.float32),
        np.asarray(r2["cross_to_self_float32"]["M"], dtype=np.float32),
    )

    # Different seed and different modulation reuse the compiled graph.
    r3 = dlc.simulate_dendritic_laminar_condition({"ht2a_apical_gain": 1.3}, [10352], cfg=cfg_a)
    assert dlc._get_compiled_sim.cache_info().misses == 1
    assert dlc._get_compiled_sim.cache_info().hits == 2
    assert r3["mean_v_d_mV"] != r1["mean_v_d_mV"]

    # Varying cfg partitions the cache.
    r4 = dlc.simulate_dendritic_laminar_condition({}, [10351], cfg=cfg_b)
    assert dlc._get_compiled_sim.cache_info().misses == 2
    assert dlc._get_compiled_sim.cache_info().hits == 2
    assert r4["mean_v_d_mV"] != r1["mean_v_d_mV"]

    # Varying x64 partitions the cache; restoring x64 hits the original entry.
    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", not prev_x64)
        dlc.simulate_dendritic_laminar_condition({}, [10351], cfg=cfg_a)
        assert dlc._get_compiled_sim.cache_info().misses == 3
        assert dlc._get_compiled_sim.cache_info().hits == 2
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    r_restored = dlc.simulate_dendritic_laminar_condition({}, [10351], cfg=cfg_a)
    assert dlc._get_compiled_sim.cache_info().misses == 3
    assert dlc._get_compiled_sim.cache_info().hits == 3
    assert r_restored["mean_v_d_mV"] == r1["mean_v_d_mV"]

    # Exact 0.0 bit-identity against an uncached jax.jit reference call.
    pm = dlc._parse_modulation({"ht2a_apical_gain": 1.45, "som_apical_mult": 1.5})
    args = (
        pm["g_nmda_mult"],
        pm["ht2a_apical_gain"],
        pm["ht2a_apical_depol_mV"],
        pm["ht1a_girk_mV"],
        pm["g_hcn_mult"],
        pm["som_apical_mult"],
        pm["pv_soma_mult"],
        pm["vip_drive_add"],
        pm["ff_drive_mult"],
        pm["fb_drive_mult"],
    )
    key = jax.random.PRNGKey(10351)
    cached_out = dlc._make_jit_sim(cfg_a)(key, *args)
    ref_out = jax.jit(lambda k, *a: dlc._simulate_single_seed_impl(k, cfg_a, *a))(key, *args)
    assert set(cached_out.keys()) == set(ref_out.keys())
    for k in ref_out:
        a = np.asarray(cached_out[k])
        b = np.asarray(ref_out[k])
        assert np.array_equal(a, b), k
        assert float(np.max(np.abs(a - b))) == 0.0, k


def test_core_column_batch_cache_reuse_partition_and_bit_identity(monkeypatch) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    monkeypatch.setenv("JOMISSION_JAX_CACHE", "0")
    core._get_compiled_column_batch_sim.cache_clear()

    cfg_a = core.IntegratedColumnConfig(duration_ms=80.0, warmup_ms=20.0)
    cfg_b = core.IntegratedColumnConfig(duration_ms=80.0, warmup_ms=20.0, tau_gabaa_ms=12.0)
    mod_a = ReceptorModulation.identity(label="label_a")
    mod_b = ReceptorModulation.identity(label="label_b")
    mod_drug = propofol_gabaa_modulation(2.5, label="prop")

    b1 = core.simulate_integrated_column_batch([7018], cfg_a, mod_a, scale_n=1.0)
    assert core._get_compiled_column_batch_sim.cache_info().misses == 1
    assert core._get_compiled_column_batch_sim.cache_info().hits == 0

    # Exact repeat hits cache.
    b2 = core.simulate_integrated_column_batch([7018], cfg_a, mod_a, scale_n=1.0)
    assert core._get_compiled_column_batch_sim.cache_info().misses == 1
    assert core._get_compiled_column_batch_sim.cache_info().hits == 1
    for k in b1:
        assert np.array_equal(b1[k], b2[k]), k

    # Label-only change hits cache.
    b3 = core.simulate_integrated_column_batch([7018], cfg_a, mod_b, scale_n=1.0)
    assert core._get_compiled_column_batch_sim.cache_info().misses == 1
    assert core._get_compiled_column_batch_sim.cache_info().hits == 2
    for k in b1:
        assert np.array_equal(b1[k], b3[k]), k

    # Seed change and batch-size change reuse cache entry (JAX handles batch shape internally).
    b4 = core.simulate_integrated_column_batch([7019, 7020], cfg_a, mod_a, scale_n=1.0)
    assert core._get_compiled_column_batch_sim.cache_info().misses == 1
    assert core._get_compiled_column_batch_sim.cache_info().hits == 3
    assert b4["sp_e_t"].shape[0] == 2

    # Varying cfg, mod, and scale_n each partition the cache.
    b_cfg = core.simulate_integrated_column_batch([7018], cfg_b, mod_a, scale_n=1.0)
    b_mod = core.simulate_integrated_column_batch([7018], cfg_a, mod_drug, scale_n=1.0)
    b_sc = core.simulate_integrated_column_batch([7018], cfg_a, mod_a, scale_n=2.0)
    assert core._get_compiled_column_batch_sim.cache_info().misses == 4
    assert core._get_compiled_column_batch_sim.cache_info().hits == 3
    assert not np.array_equal(b_cfg["sp_e_t"], b1["sp_e_t"])
    assert not np.array_equal(b_mod["sp_e_t"], b1["sp_e_t"])
    assert not np.array_equal(b_sc["sp_e_t"], b1["sp_e_t"])

    # Varying x64 partitions the cache; restoring x64 hits the original entry.
    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", not prev_x64)
        core.simulate_integrated_column_batch([7018], cfg_a, mod_a, scale_n=1.0)
        assert core._get_compiled_column_batch_sim.cache_info().misses == 5
        assert core._get_compiled_column_batch_sim.cache_info().hits == 3
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    b_restored = core.simulate_integrated_column_batch([7018], cfg_a, mod_a, scale_n=1.0)
    assert core._get_compiled_column_batch_sim.cache_info().misses == 5
    assert core._get_compiled_column_batch_sim.cache_info().hits == 4
    for k in b1:
        assert np.array_equal(b_restored[k], b1[k]), k

    # Exact 0.0 bit-identity against an uncached jax.jit(jax.vmap(...)) reference call.
    keys = jnp.stack([jax.random.PRNGKey(7018), jax.random.PRNGKey(7019)], axis=0)
    ref_raw = jax.jit(jax.vmap(lambda k: core._simulate_single_seed(k, cfg_a, mod_drug, 1.5)))(keys)
    cached_batch = core.simulate_integrated_column_batch([7018, 7019], cfg_a, mod_drug, scale_n=1.5)
    assert set(cached_batch.keys()) == set(ref_raw.keys())
    for k in ref_raw:
        ref_arr = np.asarray(ref_raw[k], dtype=np.float64)
        assert np.array_equal(cached_batch[k], ref_arr), k
        assert float(np.max(np.abs(cached_batch[k] - ref_arr))) == 0.0, k


def test_city_v2_cache_reuse_partition_and_bit_identity(monkeypatch) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    monkeypatch.setenv("JOMISSION_JAX_CACHE", "0")
    v2._get_compiled_city_v2_batch_sim.cache_clear()

    cfg_a = v2.IntegratedCityV2Config(
        col=core.IntegratedColumnConfig(duration_ms=80.0, warmup_ms=20.0),
        tcre=ThalamocorticalConfig(g_tc_ctx=0.45, g_ctx_tc=0.18),
    )
    cfg_tcre = v2.IntegratedCityV2Config(
        col=core.IntegratedColumnConfig(duration_ms=80.0, warmup_ms=20.0),
        tcre=ThalamocorticalConfig(g_tc_ctx=0.75, g_ctx_tc=0.18),
    )
    mod_a = ReceptorModulation.identity(label="base_a")
    mod_b = ReceptorModulation.identity(label="base_b")
    mod_k = ketamine_nmda_modulation(0.25, label="ket_sub")

    keys = jnp.stack([jax.random.PRNGKey(9018), jax.random.PRNGKey(9019)], axis=0)
    use_x64 = bool(jax.config.jax_enable_x64)
    backend = str(jax.default_backend())

    def _call(cfg, mod, scale_n=1.0, ks=keys):
        return v2._get_compiled_city_v2_batch_sim(
            core._freeze_static_value(cfg),
            core._mod_numeric_key(mod),
            core._float_key_bits(scale_n),
            bool(jax.config.jax_enable_x64),
            str(jax.default_backend()),
        )(ks)

    r1 = _call(cfg_a, mod_a)
    r2 = _call(cfg_a, mod_b)  # label-only change hits
    r3 = _call(cfg_a, mod_a, ks=jnp.stack([jax.random.PRNGKey(9020)], axis=0))  # seed/shape change hits
    assert v2._get_compiled_city_v2_batch_sim.cache_info().misses == 1
    assert v2._get_compiled_city_v2_batch_sim.cache_info().hits == 2
    for k in r1:
        assert np.array_equal(np.asarray(r1[k]), np.asarray(r2[k])), k
    assert r3["sp_e_t"].shape[0] == 1

    # Varying nested tcre config, mod, and scale_n partitions the cache.
    _call(cfg_tcre, mod_a)
    _call(cfg_a, mod_k)
    _call(cfg_a, mod_a, scale_n=1.5)
    assert v2._get_compiled_city_v2_batch_sim.cache_info().misses == 4
    assert v2._get_compiled_city_v2_batch_sim.cache_info().hits == 2

    # Varying x64 partitions the cache; restoring x64 hits the original entry.
    try:
        jax.config.update("jax_enable_x64", not use_x64)
        _call(cfg_a, mod_a)
        assert v2._get_compiled_city_v2_batch_sim.cache_info().misses == 5
        assert v2._get_compiled_city_v2_batch_sim.cache_info().hits == 2
    finally:
        jax.config.update("jax_enable_x64", use_x64)

    r_restored = _call(cfg_a, mod_a)
    assert v2._get_compiled_city_v2_batch_sim.cache_info().misses == 5
    assert v2._get_compiled_city_v2_batch_sim.cache_info().hits == 3
    for k in r1:
        assert np.array_equal(np.asarray(r_restored[k]), np.asarray(r1[k])), k

    # Exact 0.0 bit-identity against an uncached jax.jit(jax.vmap(...)) reference call.
    cached_k = _call(cfg_a, mod_k, scale_n=1.0)
    ref_k = jax.jit(jax.vmap(lambda k: v2._simulate_v2_single_seed(k, cfg_a, mod_k, 1.0)))(keys)
    assert set(cached_k.keys()) == set(ref_k.keys())
    for k in ref_k:
        a = np.asarray(cached_k[k])
        b = np.asarray(ref_k[k])
        assert np.array_equal(a, b), k
        assert float(np.max(np.abs(a - b))) == 0.0, k

    # Full benchmark repeat hits all 8 panel entries and preserves labels.
    v2._get_compiled_city_v2_batch_sim.cache_clear()
    res1 = v2.run_integrated_city_v2_benchmark([9018, 9019])
    assert v2._get_compiled_city_v2_batch_sim.cache_info().misses == 8
    assert v2._get_compiled_city_v2_batch_sim.cache_info().hits == 0
    res2 = v2.run_integrated_city_v2_benchmark([9020, 9021])
    assert v2._get_compiled_city_v2_batch_sim.cache_info().misses == 8
    assert v2._get_compiled_city_v2_batch_sim.cache_info().hits == 8
    assert set(res1["conditions"].keys()) == set(res2["conditions"].keys())
    assert "Baseline" in res1["conditions"]
    assert res1["conditions"]["Propofol_High_5p0"]["modulation"]["label"] == "Propofol_High_5p0"
    assert backend == str(jax.default_backend())


def test_float_key_edge_cases_signed_zero_and_nan() -> None:
    assert core._float_key_bits(-0.0) != core._float_key_bits(0.0)
    assert np.copysign(1.0, core._unfloat_key_bits(core._float_key_bits(-0.0))) == -1.0
    assert np.copysign(1.0, core._unfloat_key_bits(core._float_key_bits(0.0))) == 1.0
    assert core._float_key_bits(float("nan")) == core._float_key_bits(float("nan"))

    # Nested dict/list/bool/int round-trip safety (including bool vs int distinction).
    sample = {"b": True, "i": 1, "f": 1.0, "nz": -0.0, "nan": float("nan"), "seq": [1, 2.0]}
    k1 = core._freeze_static_value(sample)
    k2 = core._freeze_static_value(
        {"seq": [1, 2.0], "nan": float("nan"), "nz": -0.0, "f": 1.0, "i": 1, "b": True}
    )
    assert k1 == k2
    assert hash(k1) == hash(k2)
    thawed = core._thaw_static_value(k1)
    assert thawed["b"] is True and isinstance(thawed["i"], int) and not isinstance(thawed["i"], bool)
    assert isinstance(thawed["f"], float)
    assert np.copysign(1.0, thawed["nz"]) == -1.0
    assert np.isnan(thawed["nan"])

    # Partition check on ReceptorModulation(-0.0 vs +0.0) and dedup on NaN.
    mod_p0 = ReceptorModulation(vip_drive_add=0.0)
    mod_n0 = ReceptorModulation(vip_drive_add=-0.0)
    mod_nan1 = ReceptorModulation(vip_drive_add=float("nan"))
    mod_nan2 = ReceptorModulation(vip_drive_add=float("nan"))
    assert core._mod_numeric_key(mod_p0) != core._mod_numeric_key(mod_n0)
    assert core._mod_numeric_key(mod_nan1) == core._mod_numeric_key(mod_nan2)


def test_warm_repeat_triggers_zero_xla_compiles(tmp_path: Path) -> None:
    script = tmp_path / "check_zero_recompiles.py"
    script.write_text(
        "\n".join(
            [
                "import jax",
                "from jomission.integrated import (",
                "    core,",
                "    dendritic_laminar_circuit as dlc,",
                "    pharmacology_circuit_v2 as v2,",
                ")",
                "dcfg = dlc.DendriticLaminarConfig()",
                "dlc.simulate_dendritic_laminar_condition({}, [10351], cfg=dcfg)",
                "print('MARKER_T1_WARM_START', flush=True)",
                "dlc.simulate_dendritic_laminar_condition({}, [10352], cfg=dcfg)",
                "print('MARKER_T1_WARM_END', flush=True)",
                "ccfg = core.IntegratedColumnConfig(duration_ms=60.0, warmup_ms=20.0)",
                "core.simulate_integrated_column_batch([7018], ccfg, scale_n=1.0)",
                "print('MARKER_T2_WARM_START', flush=True)",
                "core.simulate_integrated_column_batch([7019], ccfg, scale_n=1.0)",
                "print('MARKER_T2_WARM_END', flush=True)",
                "v2.run_integrated_city_v2_benchmark([9018])",
                "print('MARKER_T3_WARM_START', flush=True)",
                "v2.run_integrated_city_v2_benchmark([9019])",
                "print('MARKER_T3_WARM_END', flush=True)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["JOMISSION_ENABLE_XLA_CACHE"] = "0"
    env["JOMISSION_JAX_CACHE"] = "0"
    env["JAX_LOG_COMPILES"] = "1"
    proc = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    combined = proc.stdout + "\n" + proc.stderr
    for tag in ("T1", "T2", "T3"):
        s_idx = combined.index(f"MARKER_{tag}_WARM_START")
        e_idx = combined.index(f"MARKER_{tag}_WARM_END")
        section = combined[s_idx:e_idx]
        compiles = [ln for ln in section.splitlines() if "Finished XLA compilation" in ln]
        assert compiles == [], f"{tag} warm repeat recompiled: {compiles}"
