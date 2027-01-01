"""Regression tests for cached JIT compilation in dendritic_pharmacology_{v2,v3,v4}."""
from __future__ import annotations

import jax
import numpy as np
import pytest

from jomission.integrated import (
    dendritic_pharmacology_v2 as v2,
    dendritic_pharmacology_v3 as v3,
    dendritic_pharmacology_v4 as v4,
)
from jomission.integrated.dendritic_laminar_circuit import DendriticLaminarConfig
from jomission.integrated.receptors_v2 import (
    ExtendedReceptorModulation as ModV2,
    serotonin_5ht2a_modulation as ht2a_v2,
)
from jomission.integrated.receptors_v3 import (
    ExtendedReceptorModulation as ModV3,
    serotonin_5ht2a_modulation as ht2a_v3,
)

_CASES = (
    ("v2", v2._get_compiled_sim_v2, v2.simulate_dendritic_pharm_v2_condition, ModV2, ht2a_v2),
    ("v3", v3._get_compiled_sim_v3, v3.simulate_dendritic_pharm_v3_condition, ModV3, ht2a_v3),
    ("v4", v4._get_compiled_sim_v4, v4.simulate_dendritic_pharm_v4_condition, ModV3, ht2a_v3),
)


@pytest.mark.parametrize("name,cache_fn,sim_fn,mod_cls,drug_fn", _CASES)
def test_compiled_sim_cache_is_bounded(name, cache_fn, sim_fn, mod_cls, drug_fn) -> None:
    info = cache_fn.cache_info()
    assert info.maxsize is not None and info.maxsize <= 64, name


@pytest.mark.parametrize("name,cache_fn,sim_fn,mod_cls,drug_fn", _CASES)
def test_repeat_and_label_change_reuse_compiled_graph(
    monkeypatch, name, cache_fn, sim_fn, mod_cls, drug_fn
) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    monkeypatch.setenv("JOMISSION_JAX_CACHE", "0")
    cache_fn.cache_clear()
    cfg = DendriticLaminarConfig()

    r1 = sim_fn(mod_cls.identity("label_a"), [10601], cfg=cfg)
    assert cache_fn.cache_info().misses == 1
    assert cache_fn.cache_info().hits == 0

    # Exact repeat hits cache with bit-identical outputs.
    r2 = sim_fn(mod_cls.identity("label_a"), [10601], cfg=cfg)
    assert cache_fn.cache_info().misses == 1
    assert cache_fn.cache_info().hits == 1
    assert r1["mean_v_d_mV"] == r2["mean_v_d_mV"]
    assert r1["mean_v_s_mV"] == r2["mean_v_s_mV"]
    assert r1["dipole_power_Am2"] == r2["dipole_power_Am2"]
    assert np.array_equal(
        np.asarray(r1["cross_to_self_full_csd_float32"]["M"]),
        np.asarray(r2["cross_to_self_full_csd_float32"]["M"]),
    )

    # Metadata-only label change reuses the compiled graph.
    r3 = sim_fn(mod_cls.identity("label_b"), [10601], cfg=cfg)
    assert cache_fn.cache_info().misses == 1
    assert cache_fn.cache_info().hits == 2
    assert r3["label"] == "label_b"
    assert r1["mean_v_d_mV"] == r3["mean_v_d_mV"]

    # Different seed reuses the compiled graph.
    r4 = sim_fn(mod_cls.identity("label_a"), [10602], cfg=cfg)
    assert cache_fn.cache_info().misses == 1
    assert cache_fn.cache_info().hits == 3
    assert r4["mean_v_d_mV"] != r1["mean_v_d_mV"]


@pytest.mark.parametrize("name,cache_fn,sim_fn,mod_cls,drug_fn", _CASES)
def test_cfg_mod_and_x64_changes_partition_cache(
    monkeypatch, name, cache_fn, sim_fn, mod_cls, drug_fn
) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    monkeypatch.setenv("JOMISSION_JAX_CACHE", "0")
    cache_fn.cache_clear()
    cfg_a = DendriticLaminarConfig()
    cfg_b = DendriticLaminarConfig(g_ax=0.45)

    r_base = sim_fn(mod_cls.identity("base"), [10601], cfg=cfg_a)
    r_drug = sim_fn(drug_fn(1.0, label="5ht2a"), [10601], cfg=cfg_a)
    assert r_drug["mean_v_d_mV"] != r_base["mean_v_d_mV"]

    r_cfg = sim_fn(mod_cls.identity("base"), [10601], cfg=cfg_b)
    assert r_cfg["mean_v_d_mV"] != r_base["mean_v_d_mV"]

    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", not prev_x64)
        sim_fn(mod_cls.identity("base"), [10601], cfg=cfg_a)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    info = cache_fn.cache_info()
    assert info.misses == 4
    assert info.hits == 0
