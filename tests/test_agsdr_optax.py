from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

optax = pytest.importorskip("optax")
from jomission.agsdr_optax import agsdr_optax_transform

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIF_JSON = REPO_ROOT / "results" / "agsdr" / "agsdr_optax_verification_v1.json"


def test_alpha1_bit_identical_across_optax_optimizers() -> None:
    params = jnp.array([1.0, -0.5, 2.0], dtype=jnp.float32)
    for base_tx in (
        optax.sgd(0.1, momentum=0.9),
        optax.adam(1e-2),
        optax.adamw(1e-2, weight_decay=1e-3),
        optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-2)),
    ):
        ag_tx = agsdr_optax_transform(base_tx, mode="supervised")
        s_ref = base_tx.init(params)
        s_ag = ag_tx.init(params)
        g = jnp.array([0.3, -0.4, 0.2], dtype=jnp.float32)
        r = jnp.array([9.0, -9.0, 9.0], dtype=jnp.float32)
        u_ref, _ = base_tx.update(g, s_ref, params)
        u_ag, _ = ag_tx.update(g, s_ag, params, aux_updates=r)
        assert jnp.array_equal(u_ref, u_ag)


def test_lax_scan_adaptive_kr_saves_aux_evals() -> None:
    tx = agsdr_optax_transform(optax.adamw(0.05), mode="AGSDR-B", adaptive_kr=True, eps_budget=0.5, k_min=1, k_max=6)
    w0 = jnp.ones(4, dtype=jnp.float32)
    st0 = tx.init(w0)

    def _step(carry, _):
        w, st = carry
        u, st_n = tx.update(0.1 * w, st, w, aux_updates=0.1 * w)
        return (optax.apply_updates(w, u), st_n), None

    (_, st_f), _ = jax.lax.scan(_step, (w0, st0), jnp.arange(12))
    assert int(st_f.aux_evals) < 12


def test_agsdr_optax_verification_receipt() -> None:
    assert VERIF_JSON.exists(), f"Missing {VERIF_JSON}"
    d = json.loads(VERIF_JSON.read_text(encoding="utf-8"))
    for k, v in d["alpha1_max_abs_diff"].items():
        assert v == 0.0, f"{k} alpha1 diff={v}"
    for k, v in d["theory_parity_max_alpha_err"].items():
        assert v < 1e-5, f"{k} theory parity err={v}"
    b = d["lax_scan_benchmark"]
    assert b["agsdr_h_biased_mse"] < b["unsupervised_biased_mse"]
