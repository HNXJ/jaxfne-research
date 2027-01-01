"""Regression tests for bounded LRU-cached JIT helpers in contest_harness."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jomission.integrated import contest_harness as ch
from jomission.paradigm.dms_protocols import encode_dms_stream, generate_dms_block

_SPECS = (
    (
        "v1",
        ch._simulate_dms_wm_batch,
        ch._get_compiled_dms_wm_batch,
        ch._build_dms_wm_batch_fn,
        ch._DMS_V1_FLOAT_DEFAULTS,
        ch._DMS_V1_BOOL_DEFAULTS,
        [9101, 9102],
        [9103, 9104],
        {"g_nmda": 0.95, "lat_inh": 0.25, "da_d1_gate": 0.85, "use_stf": True},
        {"g_nmda": 1.25, "lat_inh": 0.35, "da_d1_gate": 0.50, "use_stf": True, "bistable_attractor": True, "sensory_buffer": True, "wta_self_protect": 0.4, "stf_reinstate_gain": 0.2},
    ),
    (
        "v2",
        ch._simulate_dms_wm_batch_v2,
        ch._get_compiled_dms_wm_batch_v2,
        ch._build_dms_wm_batch_v2_fn,
        ch._DMS_V2_FLOAT_DEFAULTS,
        ch._DMS_V2_BOOL_DEFAULTS,
        [9111, 9112],
        [9113, 9114],
        {"g_nmda": 1.2, "lat_inh": 2.2, "nmda_hill_n": 2.0, "nmda_half": 0.35, "g_adapt": 0.4, "use_stf": True},
        {"g_nmda": 1.4, "lat_inh": 1.8, "nmda_hill_n": 1.0, "nmda_half": 0.50, "g_adapt": 0.0, "use_stf": False},
    ),
    (
        "v3",
        ch._simulate_dms_wm_batch_v3,
        ch._get_compiled_dms_wm_batch_v3,
        ch._build_dms_wm_batch_v3_fn,
        ch._DMS_V3_FLOAT_DEFAULTS,
        ch._DMS_V3_BOOL_DEFAULTS,
        [9121, 9122],
        [9123, 9124],
        {"g_nmda": 1.2, "lat_inh": 2.2, "nmda_hill_n": 2.0, "nmda_half": 0.35, "g_adapt": 0.4, "u_ff_std": 0.003, "tau_ff_rec_ms": 900.0, "use_stf": True},
        {"g_nmda": 1.3, "lat_inh": 1.9, "nmda_hill_n": 2.5, "nmda_half": 0.40, "g_adapt": 0.2, "u_ff_std": 0.0, "tau_ff_rec_ms": 600.0, "use_stf": False},
    ),
)


def _make_stims(n_trials: int = 6, seed: int = 6018, n_batch: int = 2) -> np.ndarray:
    trials = generate_dms_block(n_trials, seed=seed, with_distractor=True)
    stream, _ = encode_dms_stream(trials, dt_ms=5.0)
    return np.stack([stream] * n_batch, axis=0)


@pytest.mark.parametrize("name,_sim_fn,cache_fn,_build_fn,_fdef,_bdef,_s1,_s2,_ga,_gb", _SPECS)
def test_dms_cache_is_bounded(
    name: str, _sim_fn, cache_fn, _build_fn, _fdef, _bdef, _s1, _s2, _ga, _gb
) -> None:
    info = cache_fn.cache_info()
    assert info.maxsize is not None and 0 < info.maxsize <= 64, name


@pytest.mark.parametrize("name,sim_fn,cache_fn,build_fn,float_defaults,bool_defaults,seeds1,seeds2,genome_a,genome_b", _SPECS)
def test_dms_cache_reuse_partition_and_bit_identity(
    monkeypatch,
    name: str,
    sim_fn,
    cache_fn,
    build_fn,
    float_defaults: tuple[tuple[str, float], ...],
    bool_defaults: tuple[tuple[str, bool], ...],
    seeds1: list[int],
    seeds2: list[int],
    genome_a: dict[str, object],
    genome_b: dict[str, object],
) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    monkeypatch.setenv("JOMISSION_JAX_CACHE", "0")
    cache_fn.cache_clear()

    stims = _make_stims(n_trials=4, seed=6018, n_batch=len(seeds1))
    stims_alt = _make_stims(n_trials=4, seed=6019, n_batch=len(seeds1))

    r1 = sim_fn(seeds1, stims, genome_a, scale_n=1.0)
    assert cache_fn.cache_info().misses == 1, name
    assert cache_fn.cache_info().hits == 0, name

    # Exact repeat hits cache.
    r2 = sim_fn(seeds1, stims, genome_a, scale_n=1.0)
    assert cache_fn.cache_info().misses == 1, name
    assert cache_fn.cache_info().hits == 1, name
    assert np.array_equal(r1, r2), name

    # Seed-only change and runtime stim-content change hit cache.
    r_seed = sim_fn(seeds2, stims_alt, genome_a, scale_n=1.0)
    assert cache_fn.cache_info().misses == 1, name
    assert cache_fn.cache_info().hits == 2, name
    assert not np.array_equal(r_seed, r1), name

    # Reversed dict key order and explicit default match hit cache.
    genome_a_reordered = dict(reversed(list(genome_a.items())))
    first_f_name, first_f_default = float_defaults[0]
    genome_a_explicit = {**genome_a_reordered}
    if first_f_name not in genome_a_explicit:
        genome_a_explicit[first_f_name] = first_f_default
    r_eq = sim_fn(seeds1, stims, genome_a_explicit, scale_n=1.0)
    assert cache_fn.cache_info().misses == 1, name
    assert cache_fn.cache_info().hits == 3, name
    assert np.array_equal(r1, r_eq), name

    expected_hits = 3
    if name == "v1":
        # v1 accepts genome metadata keys; changing only metadata hits cache.
        r_meta = sim_fn(seeds1, stims, {**genome_a, "name": "cand_x", "notes": "trial_b"}, scale_n=1.0)
        expected_hits += 1
        assert cache_fn.cache_info().misses == 1, name
        assert cache_fn.cache_info().hits == expected_hits, name
        assert np.array_equal(r1, r_meta), name

    # Alternate full genome and scale_n config arg partition the cache.
    sim_fn(seeds1, stims, genome_b, scale_n=1.0)
    assert cache_fn.cache_info().misses == 2, name
    sim_fn(seeds1, stims, genome_a, scale_n=4.0)
    assert cache_fn.cache_info().misses == 3, name
    assert cache_fn.cache_info().hits == expected_hits, name

    # Signed zero partitions cache on both genome numeric field and scale_n.
    sim_fn(seeds1, stims, {**genome_a, "g_nmda": 0.0}, scale_n=1.0)
    m_p0 = cache_fn.cache_info().misses
    sim_fn(seeds1, stims, {**genome_a, "g_nmda": -0.0}, scale_n=1.0)
    assert cache_fn.cache_info().misses == m_p0 + 1, name

    sim_fn(seeds1, stims, {**genome_a, "balanced_1_over_sqrt_n": False}, scale_n=0.0)
    m_s0 = cache_fn.cache_info().misses
    sim_fn(seeds1, stims, {**genome_a, "balanced_1_over_sqrt_n": False}, scale_n=-0.0)
    assert cache_fn.cache_info().misses == m_s0 + 1, name

    # Every declared numeric and boolean field partitions the cache.
    # Reset cache cleanly so maxsize=64 never evicts mid-assertion.
    cache_fn.cache_clear()
    base_params = ch._extract_genome_params({}, float_defaults, bool_defaults)
    sim_fn(seeds1, stims, base_params, scale_n=1.0)
    assert cache_fn.cache_info().misses == 1, name
    expected_misses = 1
    for f_name, f_default in float_defaults:
        alt_val = f_default + 0.001 if f_name != "u_ff_std" else 0.005
        sim_fn(seeds1, stims, {**base_params, f_name: alt_val}, scale_n=1.0)
        expected_misses += 1
        assert cache_fn.cache_info().misses == expected_misses, (name, f_name)
    for b_name, b_default in bool_defaults:
        sim_fn(seeds1, stims, {**base_params, b_name: not b_default}, scale_n=1.0)
        expected_misses += 1
        assert cache_fn.cache_info().misses == expected_misses, (name, b_name)

    # Varying jax_enable_x64 partitions the cache; restoring hits the original entry.
    cache_fn.cache_clear()
    r_base = sim_fn(seeds1, stims, genome_a, scale_n=1.0)
    assert cache_fn.cache_info().misses == 1, name
    assert cache_fn.cache_info().hits == 0, name

    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", not prev_x64)
        sim_fn(seeds1, stims, genome_a, scale_n=1.0)
        assert cache_fn.cache_info().misses == 2, name
        assert cache_fn.cache_info().hits == 0, name
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    r_restored = sim_fn(seeds1, stims, genome_a, scale_n=1.0)
    assert cache_fn.cache_info().misses == 2, name
    assert cache_fn.cache_info().hits == 1, name
    assert np.array_equal(r_restored, r_base), name

    # Exact 0.0 bit-identity against an uncached jax.jit(jax.vmap(...)) reference call.
    params_b = ch._extract_genome_params(genome_b, float_defaults, bool_defaults)
    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds1], axis=0)
    stims_j = jnp.asarray(stims, dtype=jnp.float32)
    ref_fn = build_fn(params_b, 1.0)
    ref_out = np.asarray(ref_fn(keys, stims_j), dtype=np.float64)
    cached_out = sim_fn(seeds1, stims, genome_b, scale_n=1.0)
    assert np.array_equal(cached_out, ref_out), name
    assert float(np.max(np.abs(cached_out - ref_out))) == 0.0, name


def test_dms_cold_compiles_positive_control_and_warm_zero(tmp_path: Path) -> None:
    script = tmp_path / "check_contest_harness_compiles.py"
    script.write_text(
        "\n".join(
            [
                "import sys",
                "import numpy as np",
                "from jomission.integrated import contest_harness as ch",
                "from jomission.paradigm.dms_protocols import encode_dms_stream, generate_dms_block",
                "trials = generate_dms_block(6, seed=6018, with_distractor=True)",
                "stream, _ = encode_dms_stream(trials, dt_ms=5.0)",
                "stims = np.stack([stream, stream], axis=0)",
                "cases = [",
                "    ('V1', ch._simulate_dms_wm_batch, [9101, 9102], [9103, 9104], {'g_nmda': 0.95, 'lat_inh': 0.25, 'use_stf': True, 'notes': 'a'}, {'g_nmda': 0.95, 'lat_inh': 0.25, 'use_stf': True, 'notes': 'b'}),",
                "    ('V2', ch._simulate_dms_wm_batch_v2, [9111, 9112], [9113, 9114], {'g_nmda': 1.2, 'lat_inh': 2.2, 'nmda_hill_n': 2.0, 'nmda_half': 0.35, 'g_adapt': 0.4, 'use_stf': True}, {'g_nmda': 1.2, 'lat_inh': 2.2, 'nmda_hill_n': 2.0, 'nmda_half': 0.35, 'g_adapt': 0.4, 'use_stf': True}),",
                "    ('V3', ch._simulate_dms_wm_batch_v3, [9121, 9122], [9123, 9124], {'g_nmda': 1.2, 'lat_inh': 2.2, 'nmda_hill_n': 2.0, 'nmda_half': 0.35, 'g_adapt': 0.4, 'u_ff_std': 0.003, 'tau_ff_rec_ms': 900.0, 'use_stf': True}, {'g_nmda': 1.2, 'lat_inh': 2.2, 'nmda_hill_n': 2.0, 'nmda_half': 0.35, 'g_adapt': 0.4, 'u_ff_std': 0.003, 'tau_ff_rec_ms': 900.0, 'use_stf': True}),",
                "]",
                "for tag, fn, s1, s2, g1, g2 in cases:",
                "    print(f'MARKER_{tag}_COLD_START', file=sys.stderr, flush=True)",
                "    fn(s1, stims, g1, scale_n=1.0)",
                "    print(f'MARKER_{tag}_COLD_END', file=sys.stderr, flush=True)",
                "    print(f'MARKER_{tag}_WARM_START', file=sys.stderr, flush=True)",
                "    fn(s2, stims, g2, scale_n=1.0)",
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
    for tag in ("V1", "V2", "V3"):
        cs = log.index(f"MARKER_{tag}_COLD_START")
        ce = log.index(f"MARKER_{tag}_COLD_END")
        ws = log.index(f"MARKER_{tag}_WARM_START")
        we = log.index(f"MARKER_{tag}_WARM_END")
        cold_compiles = [ln for ln in log[cs:ce].splitlines() if "Finished XLA compilation" in ln]
        warm_compiles = [ln for ln in log[ws:we].splitlines() if "Finished XLA compilation" in ln]
        assert len(cold_compiles) >= 1, f"{tag} positive control failed: expected >= 1 cold compile"
        assert warm_compiles == [], f"{tag} warm repeat recompiled: {warm_compiles}"
