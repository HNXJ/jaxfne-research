"""Unit and receipt qualification tests for AGSDR-P5d v2."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import run_agsdr_p5d_state_dependent_and_biophys as p5d

optax = pytest.importorskip("optax")
from jomission.agsdr_optax import state_dependent_agsdr_optax_transform


def test_state_dependent_optax_identity_when_aux_none() -> None:
    inner = optax.adamw(learning_rate=0.05)
    tx = state_dependent_agsdr_optax_transform(inner)
    params = {"w": jnp.array([1.0, -2.0, 0.5], dtype=jnp.float32)}
    grads = {"w": jnp.array([0.2, -0.4, 0.1], dtype=jnp.float32)}
    st_agsdr = tx.init(params)
    st_inner = inner.init(params)
    u_agsdr, st_agsdr = tx.update(grads, st_agsdr, params, aux_updates=None)
    u_inner, _ = inner.update(grads, st_inner, params)
    assert float(st_agsdr.cached_alpha) == 1.0
    assert np.allclose(np.asarray(u_agsdr["w"]), np.asarray(u_inner["w"]), atol=0.0)


def test_state_dependent_optax_cosine_conflict_pulls_to_one() -> None:
    tx = state_dependent_agsdr_optax_transform(optax.sgd(0.1), ema_slow=0.5, ema_fast=0.5)
    params = jnp.array([1.0, 1.0], dtype=jnp.float32)
    st = tx.init(params)
    s = jnp.array([1.0, 0.0], dtype=jnp.float32)
    r_opp = jnp.array([-1.0, 0.0], dtype=jnp.float32)
    for _ in range(5):
        _, st = tx.update(s, st, params, aux_updates=r_opp)
    assert float(st.cached_alpha) == pytest.approx(1.0, abs=1e-5)


def test_state_dependent_optax_fast_variance_drop_and_group_independence() -> None:
    groups = ((0, 1), (2, 5), (3, 4))
    tx = state_dependent_agsdr_optax_transform(optax.sgd(0.1), ema_slow=0.9, ema_fast=0.5, group_spec=groups)
    params = jnp.zeros((6,), dtype=jnp.float32)
    st = tx.init(params)
    rng = np.random.default_rng(123)
    # Group 0 (0,1) has high variance in S; Group 1 (2,5) has zero variance in S; Group 2 (3,4) has opposing R
    for _ in range(15):
        s_np = np.array([rng.normal(1.0, 5.0), rng.normal(1.0, 5.0), 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        r_np = np.array([1.0, 1.0, 1.5, -1.0, -1.0, 1.5], dtype=np.float32)
        _, st = tx.update(jnp.asarray(s_np), st, params, aux_updates=jnp.asarray(r_np))
    alphas = np.asarray(st.cached_alpha, dtype=np.float64)
    assert alphas.shape == (3,)
    assert alphas[0] < 0.5  # high V_S lowers alpha
    assert alphas[1] > 0.9  # zero V_S, nonzero bias -> alpha near 1
    assert alphas[2] == pytest.approx(1.0, abs=1e-4)  # opposing cosine -> safety gate pulls to 1


def test_hh_4comp_preflight_kirchhoff_parity_and_grads() -> None:
    with jax.enable_x64():
        topo = p5d.build_hh_circuit_topology()
        forward = p5d.build_differentiable_hh_forward(topo)
        pf = p5d.run_throwaway_hh_preflight(topo, forward)
    assert pf["max_abs_monopole"] < 1e-11
    assert pf["simulate_hh_parity_max_abs_diff_mV"] < 1e-3
    assert pf["data_grad_all_finite_nonzero"] is True
    assert pf["aux_grad_all_finite_nonzero"] is True
    assert pf["group_stiffness_ratio"] > 1.0


def test_p5d_receipt_invariants_if_present() -> None:
    if not p5d.OUT_JSON.exists():
        pytest.skip("AGSDR-P5d receipt not yet generated")
    data = json.loads(p5d.OUT_JSON.read_text(encoding="utf-8"))
    assert data["protocol_sha"] == p5d.PROTOCOL_SHA
    assert data["seeds"] == p5d.SEEDS_P5D
    assert set(data["seeds"]).isdisjoint({2026} | set(range(7001, 7009)) | set(range(7101, 7113)))
    assert data["arm_meta"]["N2-StateDependent-MatchedMean"]["causal_class"] == "EX_POST_MECHANISTIC_CONTROL"
    assert data["arm_meta"]["N1-StateDependent-MSE-Safe"]["causal_class"] == "ONLINE_CAUSAL"
    assert data["arm_meta"]["N3-AGSDR-B-Layer"]["causal_class"] == "ONLINE_CAUSAL"
    assert data["preflight_seed_9999"]["max_abs_monopole"] < 1e-11
    assert data["preflight_seed_9999"]["simulate_hh_parity_max_abs_diff_mV"] < 1e-3
    assert isinstance(data["title_gating"]["passed"], bool)
    assert p5d.OUT_FIG.exists()
