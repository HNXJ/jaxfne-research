"""Unit and synthetic qualification tests for ASPB-SCP (distinct successor lineage)."""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

optax = pytest.importorskip("optax")
from jomission.aspb_scp import (
    VALID_ASPB_SCP_MODES,
    ASPBScpState,
    aspb_scp_optax_transform,
    squared_hinge_barrier_potential,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = REPO_ROOT / "results" / "agsdr" / "aspb_scp_synthetic_qualification_v1.json"


def test_exact_interior_zero_bias_and_identity() -> None:
    """Inside feasible interior (h <= 0, mu == 0), ASPB-Only is bit-exact identical to inner AdamW."""
    inner = optax.adamw(learning_rate=1e-2, weight_decay=1e-4)
    opt = aspb_scp_optax_transform(inner, mode="aspb_only", barrier_weight=10.0, scp_strength=0.0, n_constraints=2)
    params = {"w": jnp.array([0.4, -0.3, 0.2], dtype=jnp.float32)}
    grads = {"w": jnp.array([0.1, -0.2, 0.05], dtype=jnp.float32)}
    h_vals = jnp.array([-0.5, -0.1], dtype=jnp.float32)
    # Even if caller passes non-zero dummy barrier_grad, interior mask zeroes it out bit-exactly
    fake_bg = {"w": jnp.array([9.0, 9.0, 9.0], dtype=jnp.float32)}

    st_a = opt.init(params)
    st_b = inner.init(params)
    assert isinstance(st_a, ASPBScpState)

    u_a, st_a = opt.update(grads, st_a, params, h_vals=h_vals, barrier_grad=fake_bg)
    u_b, st_b = inner.update(grads, st_b, params)

    assert float(st_a.last_barrier_norm) == 0.0
    assert float(st_a.last_max_violation) == 0.0
    assert jnp.array_equal(u_a["w"], u_b["w"])


def test_squared_hinge_barrier_zero_grad_in_interior() -> None:
    def h_fn(th):
        return jnp.array([jnp.sum(th * th) - 2.0])

    th_in = jnp.array([0.5, 0.5], dtype=jnp.float32)
    th_out = jnp.array([2.0, 0.0], dtype=jnp.float32)
    g_in = jax.grad(lambda t: squared_hinge_barrier_potential(h_fn(t), barrier_weight=5.0))(th_in)
    g_out = jax.grad(lambda t: squared_hinge_barrier_potential(h_fn(t), barrier_weight=5.0))(th_out)
    assert jnp.all(g_in == 0.0)
    assert float(jnp.linalg.norm(g_out)) > 0.0


def test_scp_preserves_stationary_fixed_point() -> None:
    """Positive-definite SCP preconditioner maps zero gradient to zero gradient identically."""
    inner = optax.sgd(learning_rate=0.1)
    opt = aspb_scp_optax_transform(inner, mode="scp_only", scp_strength=0.9, k_curv=1)
    params = jnp.array([1.0, -2.0, 0.5], dtype=jnp.float32)
    zero_g = jnp.zeros_like(params)
    curv = jnp.array([100.0, 1.0, 0.01], dtype=jnp.float32)

    st = opt.init(params)
    upd, st = opt.update(zero_g, st, params, curv_diag=curv)
    assert bool(st.has_curv)
    assert int(st.curv_updates) == 1
    assert jnp.all(upd == 0.0)


def test_jit_and_lax_scan_compatibility_and_sparse_schedule() -> None:
    inner = optax.adamw(1e-2)
    opt = aspb_scp_optax_transform(inner, mode="aspb_scp", k_curv=5, scp_strength=0.5, n_constraints=1)
    th0 = jnp.array([1.5, -1.0], dtype=jnp.float32)

    @jax.jit
    def _run():
        st0 = opt.init(th0)
        def _step(carry, _):
            th, st = carry
            hv = jnp.array([jnp.sum(th * th) - 1.0], dtype=jnp.float32)
            bg = jax.grad(lambda t: squared_hinge_barrier_potential(jnp.array([jnp.sum(t * t) - 1.0]), barrier_weight=4.0))(th)
            u, st = opt.update(th, st, th, h_vals=hv, barrier_grad=bg, curv_diag=jnp.array([4.0, 1.0], dtype=jnp.float32))
            return (optax.apply_updates(th, u), st), st.curv_updates
        (th_f, st_f), _ = jax.lax.scan(_step, (th0, st0), jnp.arange(20))
        return th_f, st_f

    th_f, st_f = _run()
    assert jnp.all(jnp.isfinite(th_f))
    # Steps 0, 5, 10, 15 -> 4 curvature updates in 20 steps
    assert int(st_f.curv_updates) == 4


def test_invalid_arguments_raise() -> None:
    with pytest.raises(ValueError):
        aspb_scp_optax_transform(mode="invalid_mode")
    with pytest.raises(ValueError):
        aspb_scp_optax_transform(k_curv=0)
    with pytest.raises(ValueError):
        aspb_scp_optax_transform(scp_strength=1.5)
    assert "aspb_scp" in VALID_ASPB_SCP_MODES


def test_synthetic_qualification_receipt_invariants() -> None:
    if not RECEIPT_PATH.exists():
        pytest.skip("Synthetic qualification receipt not yet generated")
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert data["schema_version"] == "aspb_scp_synthetic_qualification_v1"
    assert data["p5e_seeds_untouched"] is True
    assert data["held_biophys_seeds_untouched"] is True
    assert data["synthetic_seeds"] == list(range(9001, 9013))
    s1 = data["controls"]["S1_clean_interior_F1"]
    assert s1["aspb_scp_zero_interior_bias_verified"] is True
    s2 = data["controls"]["S2_out_of_band_nonlinear_F2"]
    assert s2["arms"]["ASPB-SCP"]["feasibility_rate"] == 1.0
    assert s2["arms"]["ASPB-SCP"]["final_theta_err"]["mean"] < s2["arms"]["AdamW-WD"]["final_theta_err"]["mean"]
    assert s2["arms"]["ASPB-SCP"]["final_theta_err"]["mean"] < s2["arms"]["Projected-AdamW"]["final_theta_err"]["mean"]
    s5 = data["controls"]["S5_jit_overhead_bound"]
    assert s5["K_R_10"]["c_cost_theoretical_bound"] <= 1.10 + 1e-9
