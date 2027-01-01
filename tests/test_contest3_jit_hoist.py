"""Regression tests for bounded LRU-cached JIT helpers in contest3* modules."""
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
    contest3_pharm_laminar as c3,
    contest3b_pharm_v2 as c3b,
    contest3c_pharm_v3 as c3c,
    contest3d_pharm_v4 as c3d,
    contest3e_pharm_v5 as c3e,
    contest3f_pharm_v6 as c3f,
    core,
)
from jomission.integrated.pharmacology import (
    ReceptorModulation,
    ketamine_nmda_modulation,
)
from jomission.integrated.receptors_v2 import (
    ExtendedReceptorModulation,
    ketamine_v2,
)
from jomission.integrated.receptors_v3 import (
    endocannabinoid_cb1_v3,
    norepinephrine_ne_v3,
)

_ALL_MODULES = (
    ("contest3", c3, c3._get_compiled_pharm_genome_sim),
    ("contest3b", c3b, c3b._get_compiled_pharm_v2_genome_sim),
    ("contest3c", c3c, c3c._get_compiled_pharm_v3_genome_sim),
    ("contest3d", c3d, c3d._get_compiled_pharm_v4_genome_sim),
    ("contest3e", c3e, c3e._get_compiled_pharm_v5_genome_sim),
    ("contest3f", c3f, c3f._get_compiled_jit_kernel),
)

_STATIC_SPECS = (
    (
        "contest3",
        c3._simulate_pharm_genome,
        c3._simulate_pharm_genome_single,
        c3._get_compiled_pharm_genome_sim,
        [9501, 9502],
        [9503, 9504],
        lambda label: ReceptorModulation.identity(label=label),
        lambda: ketamine_nmda_modulation(0.25, label="ket_sub"),
    ),
    (
        "contest3b",
        c3b._simulate_pharm_v2_genome,
        c3b._simulate_pharm_v2_genome_single,
        c3b._get_compiled_pharm_v2_genome_sim,
        [10201, 10202],
        [10203, 10204],
        lambda label: ExtendedReceptorModulation.identity(label=label),
        lambda: ketamine_v2(0.25, label="ket_sub"),
    ),
    (
        "contest3c",
        c3c._simulate_pharm_v3_genome,
        c3c._simulate_pharm_v3_genome_single,
        c3c._get_compiled_pharm_v3_genome_sim,
        [10501, 10502],
        [10503, 10504],
        lambda label: ExtendedReceptorModulation.identity(label=label),
        lambda: ketamine_v2(0.25, label="ket_sub"),
    ),
    (
        "contest3d",
        c3d._simulate_pharm_v4_genome,
        c3d._simulate_pharm_v4_genome_single,
        c3d._get_compiled_pharm_v4_genome_sim,
        [10801, 10802],
        [10803, 10804],
        lambda label: ExtendedReceptorModulation.identity(label=label),
        lambda: endocannabinoid_cb1_v3(1.0, label="cb1_v3"),
    ),
    (
        "contest3e",
        c3e._simulate_pharm_v5_genome,
        c3e._simulate_pharm_v5_genome_single,
        c3e._get_compiled_pharm_v5_genome_sim,
        [11001, 11002],
        [11003, 11004],
        lambda label: ExtendedReceptorModulation.identity(label=label),
        lambda: norepinephrine_ne_v3(0.5, label="ne_opt"),
    ),
)


@pytest.mark.parametrize("name,_mod,cache_fn", _ALL_MODULES)
def test_contest3_cache_is_bounded(name: str, _mod, cache_fn) -> None:
    info = cache_fn.cache_info()
    assert info.maxsize is not None and 0 < info.maxsize <= 64, name


@pytest.mark.parametrize(
    "name,sim_fn,single_fn,cache_fn,seeds1,seeds2,make_base,make_drug",
    _STATIC_SPECS,
)
def test_contest3_static_cache_reuse_partition_and_bit_identity(
    monkeypatch,
    name: str,
    sim_fn,
    single_fn,
    cache_fn,
    seeds1: list[int],
    seeds2: list[int],
    make_base,
    make_drug,
) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    monkeypatch.setenv("JOMISSION_JAX_CACHE", "0")
    cache_fn.cache_clear()

    col_a = core.IntegratedColumnConfig(duration_ms=60.0, warmup_ms=20.0)
    col_b = core.IntegratedColumnConfig(duration_ms=60.0, warmup_ms=20.0, tau_gabaa_ms=11.0)
    mod_a = make_base("label_a")
    mod_b = make_base("label_b")
    mod_drug = make_drug()
    genome_a = {"w_pve": 0.95, "notes": "trial_a"}
    genome_a_meta = {"w_pve": 0.95, "notes": "trial_b"}
    genome_b = {"w_pve": 1.25}

    r1 = sim_fn(seeds1, genome_a, mod_a, col_a)
    assert cache_fn.cache_info().misses == 1, name
    assert cache_fn.cache_info().hits == 0, name

    # Exact repeat hits cache.
    r2 = sim_fn(seeds1, genome_a, mod_a, col_a)
    assert cache_fn.cache_info().misses == 1, name
    assert cache_fn.cache_info().hits == 1, name
    for k in r1:
        assert np.array_equal(r1[k], r2[k]), (name, k)

    # Seed-only change hits cache.
    r_seed = sim_fn(seeds2, genome_a, mod_a, col_a)
    assert cache_fn.cache_info().misses == 1, name
    assert cache_fn.cache_info().hits == 2, name
    assert not np.array_equal(r_seed["sp_e_t"], r1["sp_e_t"]), name

    # Label-only and genome-metadata-only changes hit cache.
    r_lbl = sim_fn(seeds1, genome_a_meta, mod_b, col_a)
    assert cache_fn.cache_info().misses == 1, name
    assert cache_fn.cache_info().hits == 3, name
    for k in r1:
        assert np.array_equal(r1[k], r_lbl[k]), (name, k)

    # Varying col_cfg, mod, and genome numeric fields each partition the cache.
    sim_fn(seeds1, genome_a, mod_a, col_b)
    sim_fn(seeds1, genome_a, mod_drug, col_a)
    sim_fn(seeds1, genome_b, mod_a, col_a)
    assert cache_fn.cache_info().misses == 4, name
    assert cache_fn.cache_info().hits == 3, name

    # Signed zero partitions cache on modulation numeric fields.
    mod_p0 = make_base("p0")
    mod_n0 = type(mod_p0)(**{**mod_p0.__dict__, "vip_drive_add": -0.0, "label": "n0"})
    sim_fn(seeds1, genome_a, mod_n0, col_a)
    assert cache_fn.cache_info().misses == 5, name

    # Varying jax_enable_x64 partitions the cache; restoring hits the original entry.
    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", not prev_x64)
        sim_fn(seeds1, genome_a, mod_a, col_a)
        assert cache_fn.cache_info().misses == 6, name
        assert cache_fn.cache_info().hits == 3, name
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    r_restored = sim_fn(seeds1, genome_a, mod_a, col_a)
    assert cache_fn.cache_info().misses == 6, name
    assert cache_fn.cache_info().hits == 4, name
    for k in r1:
        assert np.array_equal(r_restored[k], r1[k]), (name, k)

    # Exact 0.0 bit-identity against an uncached jax.jit(jax.vmap(...)) reference call.
    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds1], axis=0)
    ref_raw = jax.jit(jax.vmap(lambda k: single_fn(k, genome_b, mod_drug, col_a)))(keys)
    cached_out = sim_fn(seeds1, genome_b, mod_drug, col_a)
    assert set(cached_out.keys()) == set(ref_raw.keys()), name
    for k in ref_raw:
        ref_arr = np.asarray(ref_raw[k], dtype=np.float64)
        assert np.array_equal(cached_out[k], ref_arr), (name, k)
        assert float(np.max(np.abs(cached_out[k] - ref_arr))) == 0.0, (name, k)


def test_contest3f_kernel_cache_reuse_partition_and_bit_identity(monkeypatch) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    monkeypatch.setenv("JOMISSION_JAX_CACHE", "0")
    c3f._get_compiled_jit_kernel.cache_clear()

    col_a = core.IntegratedColumnConfig(duration_ms=60.0, warmup_ms=20.0)
    col_b = core.IntegratedColumnConfig(duration_ms=60.0, warmup_ms=20.0, i_axial_scale_nA=0.25)
    col_n0 = core.IntegratedColumnConfig(duration_ms=60.0, warmup_ms=20.0, dt_ms=1.0, i_axial_scale_nA=-0.0)
    mod_a = ExtendedReceptorModulation.identity(label="base_a")
    mod_b = ExtendedReceptorModulation.identity(label="base_b")
    mod_drug = norepinephrine_ne_v3(0.5, label="ne_opt")
    genome_a = {"w_pve": 1.38}
    genome_b = {"w_pve": 1.65, "pv_sat": 0.4}

    r1 = c3f._simulate_pharm_v6_genome([11401, 11402], genome_a, mod_a, col_a)
    assert c3f._get_compiled_jit_kernel.cache_info().misses == 1
    assert c3f._get_compiled_jit_kernel.cache_info().hits == 0

    # Repeat, seed-only, label-only, genome, and condition changes reuse the traced kernel.
    r2 = c3f._simulate_pharm_v6_genome([11401, 11402], genome_a, mod_a, col_a)
    r_seed = c3f._simulate_pharm_v6_genome([11403, 11404], genome_a, mod_b, col_a)
    c3f._simulate_pharm_v6_genome([11401, 11402], genome_b, mod_drug, col_a)
    assert c3f._get_compiled_jit_kernel.cache_info().misses == 1
    assert c3f._get_compiled_jit_kernel.cache_info().hits == 3
    for k in r1:
        assert np.array_equal(r1[k], r2[k]), k
    assert not np.array_equal(r_seed["sp_e_t"], r1["sp_e_t"])

    # Varying col_cfg static fields (i_axial_scale_nA) and signed zero partition the cache.
    c3f._simulate_pharm_v6_genome([11401, 11402], genome_a, mod_a, col_b)
    c3f._simulate_pharm_v6_genome([11401, 11402], genome_a, mod_a, col_n0)
    assert c3f._get_compiled_jit_kernel.cache_info().misses == 3
    assert c3f._get_compiled_jit_kernel.cache_info().hits == 3

    # Varying jax_enable_x64 partitions the cache; restoring hits the original entry.
    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", not prev_x64)
        c3f._simulate_pharm_v6_genome([11401, 11402], genome_a, mod_a, col_a)
        assert c3f._get_compiled_jit_kernel.cache_info().misses == 4
        assert c3f._get_compiled_jit_kernel.cache_info().hits == 3
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    r_restored = c3f._simulate_pharm_v6_genome([11401, 11402], genome_a, mod_a, col_a)
    assert c3f._get_compiled_jit_kernel.cache_info().misses == 4
    assert c3f._get_compiled_jit_kernel.cache_info().hits == 4
    for k in r1:
        assert np.array_equal(r_restored[k], r1[k]), k

    # Exact 0.0 bit-identity against an uncached jax.jit(jax.vmap(...)) kernel build.
    orig_get_kernel = c3f._get_jit_kernel
    try:
        monkeypatch.setattr(
            c3f,
            "_get_jit_kernel",
            lambda n_e, n_pv, n_sst, n_vip, n_steps, dt_ms, i_ax: c3f._get_compiled_jit_kernel.__wrapped__(
                n_e,
                n_pv,
                n_sst,
                n_vip,
                n_steps,
                core._float_key_bits(dt_ms),
                core._float_key_bits(i_ax),
                bool(jax.config.jax_enable_x64),
                str(jax.default_backend()),
            ),
        )
        ref_out = c3f._simulate_pharm_v6_genome([11401, 11402], genome_b, mod_drug, col_a)
    finally:
        monkeypatch.setattr(c3f, "_get_jit_kernel", orig_get_kernel)

    cached_out = c3f._simulate_pharm_v6_genome([11401, 11402], genome_b, mod_drug, col_a)
    assert set(cached_out.keys()) == set(ref_out.keys())
    for k in ref_out:
        assert np.array_equal(cached_out[k], ref_out[k]), k
        assert float(np.max(np.abs(cached_out[k] - ref_out[k]))) == 0.0, k


def test_contest3_cold_compiles_positive_control_and_warm_zero(tmp_path: Path) -> None:
    script = tmp_path / "check_contest3_compiles.py"
    script.write_text(
        "\n".join(
            [
                "import sys",
                "from jomission.integrated import (",
                "    contest3_pharm_laminar as c3,",
                "    contest3b_pharm_v2 as c3b,",
                "    contest3c_pharm_v3 as c3c,",
                "    contest3d_pharm_v4 as c3d,",
                "    contest3e_pharm_v5 as c3e,",
                "    contest3f_pharm_v6 as c3f,",
                "    core,",
                ")",
                "from jomission.integrated.pharmacology import ReceptorModulation",
                "from jomission.integrated.receptors_v2 import ExtendedReceptorModulation",
                "cfg = core.IntegratedColumnConfig(duration_ms=60.0, warmup_ms=20.0)",
                "cases = [",
                "    ('C3', c3._simulate_pharm_genome, [9501], [9502], ReceptorModulation.identity('a'), ReceptorModulation.identity('b')),",
                "    ('C3B', c3b._simulate_pharm_v2_genome, [10201], [10202], ExtendedReceptorModulation.identity('a'), ExtendedReceptorModulation.identity('b')),",
                "    ('C3C', c3c._simulate_pharm_v3_genome, [10501], [10502], ExtendedReceptorModulation.identity('a'), ExtendedReceptorModulation.identity('b')),",
                "    ('C3D', c3d._simulate_pharm_v4_genome, [10801], [10802], ExtendedReceptorModulation.identity('a'), ExtendedReceptorModulation.identity('b')),",
                "    ('C3E', c3e._simulate_pharm_v5_genome, [11001], [11002], ExtendedReceptorModulation.identity('a'), ExtendedReceptorModulation.identity('b')),",
                "    ('C3F', c3f._simulate_pharm_v6_genome, [11401], [11402], ExtendedReceptorModulation.identity('a'), ExtendedReceptorModulation.identity('b')),",
                "]",
                "for tag, fn, s1, s2, m1, m2 in cases:",
                "    print(f'MARKER_{tag}_COLD_START', file=sys.stderr, flush=True)",
                "    fn(s1, {}, m1, cfg)",
                "    print(f'MARKER_{tag}_COLD_END', file=sys.stderr, flush=True)",
                "    print(f'MARKER_{tag}_WARM_START', file=sys.stderr, flush=True)",
                "    fn(s2, {}, m2, cfg)",
                "    print(f'MARKER_{tag}_WARM_END', file=sys.stderr, flush=True)",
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
    for tag in ("C3", "C3B", "C3C", "C3D", "C3E", "C3F"):
        cs = log.index(f"MARKER_{tag}_COLD_START")
        ce = log.index(f"MARKER_{tag}_COLD_END")
        ws = log.index(f"MARKER_{tag}_WARM_START")
        we = log.index(f"MARKER_{tag}_WARM_END")
        cold_compiles = [ln for ln in log[cs:ce].splitlines() if "Finished XLA compilation" in ln]
        warm_compiles = [ln for ln in log[ws:we].splitlines() if "Finished XLA compilation" in ln]
        assert len(cold_compiles) >= 1, f"{tag} positive control failed: expected >= 1 cold compile"
        assert warm_compiles == [], f"{tag} warm repeat recompiled: {warm_compiles}"
