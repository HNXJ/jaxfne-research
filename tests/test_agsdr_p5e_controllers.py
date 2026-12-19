"""Falsifier unit tests for AGSDR-P5e Rank 1-5 and Rank 7 controllers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

optax = pytest.importorskip("optax")
from jomission.agsdr_optax import (
    agsdr_optax_transform,
    curvature_safe_agsdr_optax_transform,
    envelope_agsdr_optax_transform,
    orthogonal_agsdr_optax_transform,
    state_dependent_agsdr_optax_transform,
    whitened_agsdr_optax_transform,
)


def test_rank1_curvature_cancelled_variance_on_deterministic_linear_drift() -> None:
    """Rank 1 falsifier: linear deterministic gradient drift must yield V_S_diff2 == 0 and alpha > 0.90."""
    tx_safe = curvature_safe_agsdr_optax_transform(optax.sgd(0.01), delta_max=0.25)
    tx_old = state_dependent_agsdr_optax_transform(optax.sgd(0.01))
    p = jnp.zeros((4,), dtype=jnp.float32)
    st_safe = tx_safe.init(p)
    st_old = tx_old.init(p)
    r_biased = jnp.array([2.0, -2.0, 2.0, -2.0], dtype=jnp.float32)

    for t in range(30):
        # Smooth deterministic linear trajectory: S_t = g0 + t * h
        s_t = jnp.array([1.0 + 0.5 * t, 1.0 + 0.5 * t, 1.0, 1.0], dtype=jnp.float32)
        _, st_safe = tx_safe.update(s_t, st_safe, p, aux_updates=r_biased)
        _, st_old = tx_old.update(s_t, st_old, p, aux_updates=r_biased)

    assert float(st_safe.v_s_slow) < 1e-6
    assert float(st_safe.cached_alpha) > 0.90
    # Split-diff exact zero check
    _, st_split = tx_safe.update(s_t, st_safe, p, aux_updates=r_biased, split_diff_s=jnp.zeros_like(s_t))
    assert float(st_split.v_s_slow) < 1e-6


def test_rank1_cusum_drops_alpha_on_noise_burst() -> None:
    """Rank 1 falsifier: 16x noise burst must drop alpha cleanly."""
    tx = curvature_safe_agsdr_optax_transform(optax.sgd(0.01), delta_max=0.10, cusum_thresh=2.0)
    p = jnp.zeros((6,), dtype=jnp.float32)
    st = tx.init(p)
    rng = np.random.default_rng(9999)
    r = jnp.ones((6,), dtype=jnp.float32) * 1.2
    for _ in range(15):
        s = jnp.asarray(1.0 + rng.normal(0.0, 0.05, size=(6,)), dtype=jnp.float32)
        _, st = tx.update(s, st, p, aux_updates=r)
    a_clean = float(st.cached_alpha)
    for _ in range(25):
        s = jnp.asarray(1.0 + rng.normal(0.0, 4.0, size=(6,)), dtype=jnp.float32)
        _, st = tx.update(s, st, p, aux_updates=r)
    a_burst = float(st.cached_alpha)
    assert a_clean > 0.80
    assert a_burst < a_clean - 0.25


def test_rank2_whitened_exact_t1_identity_and_stiffness_invariance() -> None:
    """Rank 2 falsifier: exact T1 AdamW identity at aux=None + 27.45x coordinate stiffness invariance."""
    p = jnp.array([1.0, -0.5, 0.2, 0.8, -0.3, 0.4], dtype=jnp.float32)
    ref_tx = optax.adamw(learning_rate=0.02, weight_decay=1e-3)
    w_tx = whitened_agsdr_optax_transform(learning_rate=0.02, weight_decay=1e-3)
    st_ref = ref_tx.init(p)
    st_w = w_tx.init(p)
    g = jnp.array([0.3, -0.4, 0.1, 0.2, -0.5, 0.6], dtype=jnp.float32)
    u_ref, _ = ref_tx.update(g, st_ref, p)
    u_w, st_w = w_tx.update(g, st_w, p, aux_updates=None)
    assert float(st_w.cached_alpha) == 1.0
    assert jnp.array_equal(u_ref, u_w)

    # Stiffness invariance: scale coords 0,1 by 27.45x (HH ionic stiffness)
    scale = jnp.array([27.45, 27.45, 1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)
    rng = np.random.default_rng(77)
    st1 = w_tx.init(p)
    st2 = w_tx.init(p)
    for _ in range(25):
        s_base = jnp.asarray(1.0 + rng.normal(0.0, 1.5, size=(6,)), dtype=jnp.float32)
        r_base = jnp.asarray(1.2 + rng.normal(0.0, 0.1, size=(6,)), dtype=jnp.float32)
        _, st1 = w_tx.update(s_base, st1, p, aux_updates=r_base)
        _, st2 = w_tx.update(s_base * scale, st2, p, aux_updates=r_base * scale)
    assert abs(float(st1.cached_alpha) - float(st2.cached_alpha)) < 0.05


def test_rank3_rate_limit_and_smoothstep_bound() -> None:
    """Rank 3 falsifier: |alpha_t - alpha_{t-1}| <= delta_max at every step."""
    d_max = 0.03
    tx = curvature_safe_agsdr_optax_transform(optax.sgd(0.01), delta_max=d_max)
    p = jnp.zeros((4,), dtype=jnp.float32)
    st = tx.init(p)
    rng = np.random.default_rng(42)
    prev_a = float(st.cached_alpha)
    for t in range(40):
        s = jnp.asarray(rng.normal(0.0, 5.0 if t % 2 == 0 else 0.01, size=(4,)), dtype=jnp.float32)
        r = jnp.ones((4,), dtype=jnp.float32) * (1.0 if t < 20 else -1.0)
        _, st = tx.update(s, st, p, aux_updates=r)
        cur_a = float(st.cached_alpha)
        assert abs(cur_a - prev_a) <= d_max + 1e-6
        prev_a = cur_a


def test_rank4_eb_shrinkage_homogeneous_vs_heterogeneous() -> None:
    """Rank 4 falsifier: N3-EB stays pooled under homogeneous SNR and separates under 100x heterogeneous noise."""
    groups = ((0, 1), (2, 3), (4, 5))
    tx = curvature_safe_agsdr_optax_transform(optax.sgd(0.01), delta_max=0.15, group_spec=groups, eb_kappa=4.0)
    p = jnp.zeros((6,), dtype=jnp.float32)
    rng = np.random.default_rng(101)

    # Homogeneous SNR
    st_hom = tx.init(p)
    for _ in range(30):
        s = jnp.asarray(1.0 + rng.normal(0.0, 1.0, size=(6,)), dtype=jnp.float32)
        r = jnp.ones((6,), dtype=jnp.float32) * 1.5
        _, st_hom = tx.update(s, st_hom, p, aux_updates=r)
    a_hom = np.asarray(st_hom.cached_alpha, dtype=np.float64)
    assert float(np.max(a_hom) - np.min(a_hom)) < 0.25

    # Heterogeneous SNR: group 0 has 100x noise std, groups 1-2 clean
    st_het = tx.init(p)
    for _ in range(30):
        s_np = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        s_np[:2] += rng.normal(0.0, 10.0, size=(2,)).astype(np.float32)
        r_np = np.array([1.5, 1.5, 1.5, 1.5, 1.5, 1.5], dtype=np.float32)
        _, st_het = tx.update(jnp.asarray(s_np), st_het, p, aux_updates=jnp.asarray(r_np))
    a_het = np.asarray(st_het.cached_alpha, dtype=np.float64)
    assert a_het[0] < a_het[1] - 0.15


def test_rank5_orthogonal_null_space_preservation() -> None:
    """Rank 5 falsifier: orthogonal R_perp preserves null-space component even when R_par opposes S."""
    tx = orthogonal_agsdr_optax_transform(optax.sgd(1.0), delta_max=0.5, beta_perp=0.25)
    p = jnp.zeros((2,), dtype=jnp.float32)
    st = tx.init(p)
    s = jnp.array([1.0, 0.0], dtype=jnp.float32)
    r = jnp.array([-1.0, 2.0], dtype=jnp.float32)  # opposes along x, pure null-space along y
    for _ in range(8):
        u, st = tx.update(s, st, p, aux_updates=r)
    # optax.sgd(1.0) returns -mixed_grad; x component driven by s (alpha->1), y component == -0.25 * 2.0 = -0.5
    assert float(st.cached_alpha) > 0.95
    assert float(u[1]) == pytest.approx(-0.5, abs=1e-4)


def test_rank7_agsdr_w_cosine_safety_blocks_adversarial_r() -> None:
    """Rank 7 falsifier: apply_cosine_safety=True pulls alpha -> 1.0 even at high w_drift_ratio."""
    tx = agsdr_optax_transform(optax.sgd(0.1), mode="AGSDR-W", apply_cosine_safety=True)
    p = jnp.ones((3,), dtype=jnp.float32)
    st = tx.init(p)
    s = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    r_adv = jnp.array([-1.0, 0.0, 0.0], dtype=jnp.float32)
    for _ in range(5):
        _, st = tx.update(s, st, p, aux_updates=r_adv, w_drift_ratio=10.0)
    assert float(st.cached_alpha) == pytest.approx(1.0, abs=1e-5)


def test_p5e_transforms_jit_and_lax_scan_compatible() -> None:
    """All three new P5e transforms compile cleanly under jax.jit + jax.lax.scan."""
    p0 = jnp.ones((6,), dtype=jnp.float32)
    for tx in (
        curvature_safe_agsdr_optax_transform(optax.adamw(0.02)),
        whitened_agsdr_optax_transform(learning_rate=0.02),
        orthogonal_agsdr_optax_transform(optax.adamw(0.02)),
    ):
        st0 = tx.init(p0)

        @jax.jit
        def _run(p, st):
            def _body(carry, _):
                w, s_c = carry
                u, s_n = tx.update(0.1 * w, s_c, w, aux_updates=0.05 * w)
                return (optax.apply_updates(w, u), s_n), s_n.cached_alpha
            return jax.lax.scan(_body, (p, st), jnp.arange(6))

        (p_f, _), alphas = _run(p0, st0)
        assert jnp.all(jnp.isfinite(p_f))
        assert jnp.all(jnp.isfinite(alphas))


def test_e5_envelope_t1_identity_scale_stiffness_and_drift() -> None:
    """E5-AGSDR-Envelope falsifiers: exact T1 AdamW identity, 10x/0.1x scale invariance, 27.45x stiffness, linear drift."""
    p = jnp.array([1.0, -0.5, 0.2, 0.8, -0.3, 0.4], dtype=jnp.float32)
    ref_tx = optax.adamw(learning_rate=0.02, weight_decay=1e-3)
    env_tx = envelope_agsdr_optax_transform(learning_rate=0.02, weight_decay=1e-3, delta_max=0.10)
    g = jnp.array([0.3, -0.4, 0.1, 0.2, -0.5, 0.6], dtype=jnp.float32)

    # 1. Exact T1 bit-for-bit optax.adamw identity
    u_ref, _ = ref_tx.update(g, ref_tx.init(p), p)
    u_env, st_env = env_tx.update(g, env_tx.init(p), p, aux_updates=None)
    assert float(st_env.cached_alpha) == 1.0
    assert jnp.array_equal(u_ref, u_env)

    # 2. Scale invariance under 10x and 0.1x rescaling of aux_updates (Rank 6)
    rng = np.random.default_rng(321)
    st_1 = env_tx.init(p)
    st_10 = env_tx.init(p)
    st_01 = env_tx.init(p)
    for _ in range(25):
        s_b = jnp.asarray(1.0 + rng.normal(0.0, 1.2, size=(6,)), dtype=jnp.float32)
        r_b = jnp.asarray(1.3 + rng.normal(0.0, 0.1, size=(6,)), dtype=jnp.float32)
        _, st_1 = env_tx.update(s_b, st_1, p, aux_updates=r_b)
        _, st_10 = env_tx.update(s_b, st_10, p, aux_updates=r_b * 10.0)
        _, st_01 = env_tx.update(s_b, st_01, p, aux_updates=r_b * 0.1)
    assert abs(float(st_1.cached_alpha) - float(st_10.cached_alpha)) < 0.02
    assert abs(float(st_1.cached_alpha) - float(st_01.cached_alpha)) < 0.02

    # 3. 27.45x coordinate stiffness invariance (Rank 2)
    scale = jnp.array([27.45, 27.45, 1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)
    st_a = env_tx.init(p)
    st_b = env_tx.init(p)
    for _ in range(25):
        s_b = jnp.asarray(1.0 + rng.normal(0.0, 1.2, size=(6,)), dtype=jnp.float32)
        r_b = jnp.asarray(1.3 + rng.normal(0.0, 0.1, size=(6,)), dtype=jnp.float32)
        _, st_a = env_tx.update(s_b, st_a, p, aux_updates=r_b)
        _, st_b = env_tx.update(s_b * scale, st_b, p, aux_updates=r_b * scale)
    assert abs(float(st_a.cached_alpha) - float(st_b.cached_alpha)) < 0.05

    # 4. Deterministic linear drift cancellation (Rank 1)
    st_d = env_tx.init(p)
    r_fix = jnp.array([2.0, -2.0, 2.0, -2.0, 2.0, -2.0], dtype=jnp.float32)
    for t in range(25):
        s_t = jnp.array([1.0 + 0.4 * t, 1.0 + 0.4 * t, 1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)
        _, st_d = env_tx.update(s_t, st_d, p, aux_updates=r_fix)
    assert float(st_d.v_s_w) < 1e-5
    assert float(st_d.cached_alpha) > 0.90

    # 5. jax.jit + jax.lax.scan compatibility
    @jax.jit
    def _scan_env(w0, st0):
        def _body(carry, _):
            w, st = carry
            u, st_n = env_tx.update(0.1 * w, st, w, aux_updates=0.05 * w)
            return (optax.apply_updates(w, u), st_n), st_n.cached_alpha
        return jax.lax.scan(_body, (w0, st0), jnp.arange(6))

    (pf, _), al = _scan_env(p, env_tx.init(p))
    assert jnp.all(jnp.isfinite(pf)) and jnp.all(jnp.isfinite(al))
