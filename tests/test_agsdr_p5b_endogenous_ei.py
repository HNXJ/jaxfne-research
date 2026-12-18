"""Verification tests for AGSDR-P5b endogenous JaxFNE E-I circuits and T26-T27."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts.run_agsdr_p5b_endogenous_ei import compute_plv_from_phase, extract_causal_ei_phase

REPO_ROOT = Path(__file__).resolve().parents[1]
P5B_JSON = REPO_ROOT / "results" / "agsdr" / "agsdr_p5b_endogenous_ei_v1.json"
P5B_FIG = REPO_ROOT / "results" / "agsdr" / "fig_agsdr_p5b_endogenous_ei.png"


def test_causal_ei_phase_zero_future_leakage() -> None:
    rng = np.random.default_rng(42)
    n = 120
    re = rng.uniform(5.0, 25.0, size=n)
    ri = rng.uniform(10.0, 40.0, size=n)
    out0 = extract_causal_ei_phase(re, ri)

    t0 = 60
    re_pert = re.copy()
    ri_pert = ri.copy()
    re_pert[t0 + 1 :] += 500.0
    ri_pert[t0 + 1 :] -= 500.0
    out1 = extract_causal_ei_phase(re_pert, ri_pert)

    assert np.array_equal(out0["theta"][: t0 + 1], out1["theta"][: t0 + 1])
    assert np.array_equal(out0["x_e"][: t0 + 1], out1["x_e"][: t0 + 1])
    assert np.array_equal(out0["x_i"][: t0 + 1], out1["x_i"][: t0 + 1])
    assert not np.array_equal(out0["theta"][t0 + 1 :], out1["theta"][t0 + 1 :])


def test_t26a_t27a_t27b_numerical_identities() -> None:
    # T26a: r=0 collapses to constant, r in (0,1) interpolates strictly to r=1
    rbar, a0, amp, d0, d1 = 0.2, 0.65, 0.25, 0.4, 0.8
    g0 = rbar + a0 * d0
    g_mid = rbar + a0 * d0 + 0.5 * amp * d1 * 0.5 * math.cos(0.0)
    g_one = rbar + a0 * d0 + 0.5 * amp * d1 * 1.0 * math.cos(0.0)
    assert g0 < g_mid < g_one

    # T27a: cos(rel_phase) < 0 strictly degrades below constant mixing
    g_anti = rbar + a0 * d0 + 0.5 * amp * d1 * 0.5 * math.cos(math.pi)
    assert g_anti < g0

    # T27b: closed-loop phase margin keeps updated phase inside (-pi/2, pi/2)
    phi_cur, psi = 0.3, 0.0
    margin = math.pi / 2.0 - abs(phi_cur - psi)
    step_shift = 0.5 * margin
    phi_next = phi_cur + step_shift
    assert abs(phi_next - psi) < math.pi / 2.0
    assert math.cos(phi_next - psi) > 0.0

    # PLV of clean 20 Hz cosine phase is ~1.0
    t_s = np.arange(400, dtype=np.float64) * 0.005
    th_clean = np.angle(np.exp(1j * (2.0 * np.pi * 20.0 * t_s)))
    plv, f_dom = compute_plv_from_phase(th_clean, dt_bin_s=0.005)
    assert plv > 0.99
    assert abs(f_dom - 20.0) < 0.6


def test_oscillatory_agsdr_optax_transform_jit_and_identity() -> None:
    optax = pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp

    from jomission.agsdr_optax import oscillatory_agsdr_optax_transform

    params = {"w": jnp.array([1.0, -0.5, 0.25], dtype=jnp.float32)}
    base = optax.adamw(1e-2, weight_decay=1e-4)
    # Exact alpha=1 identity when alpha_0=1.0, max_amp=0.0
    tx_id = oscillatory_agsdr_optax_transform(base, alpha_0=1.0, max_amp=0.0)
    s_ref = base.init(params)
    s_id = tx_id.init(params)
    g = {"w": jnp.array([0.2, -0.3, 0.4], dtype=jnp.float32)}
    r = {"w": jnp.array([-5.0, 5.0, -5.0], dtype=jnp.float32)}
    u_ref, _ = base.update(g, s_ref, params)
    u_id, _ = tx_id.update(g, s_id, params, aux_updates=r, osc_phase=0.5)
    assert jnp.array_equal(u_ref["w"], u_id["w"])

    # lax.scan + jit compatibility with bounded alpha in [0, 1]
    tx = oscillatory_agsdr_optax_transform(base, alpha_0=0.65, max_amp=0.25, ema_decay=0.85)
    st0 = tx.init(params)

    @jax.jit
    def _run_scan(p0, s0):
        def _body(carry, k):
            p, st = carry
            th = 0.25 * k
            g_s = {"w": 0.1 * p["w"] * (1.0 + 0.5 * jnp.cos(th))}
            g_r = {"w": 0.05 * p["w"]}
            u, st_n = tx.update(g_s, st, p, aux_updates=g_r, osc_phase=th)
            return (optax.apply_updates(p, u), st_n), st_n.last_alpha

        (_, st_f), alphas = jax.lax.scan(_body, (p0, s0), jnp.arange(20, dtype=jnp.float32))
        return st_f, alphas

    st_f, alphas = _run_scan(params, st0)
    assert int(st_f.step) == 20
    assert bool(jnp.all((alphas >= 0.0) & (alphas <= 1.0)))


def test_p5b_endogenous_ei_receipt_schema_and_invariants() -> None:
    assert P5B_JSON.exists(), f"Missing P5b JSON: {P5B_JSON}"
    assert P5B_FIG.exists(), f"Missing P5b figure: {P5B_FIG}"
    d = json.loads(P5B_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "agsdr.p5b_endogenous_ei.v1"
    assert d["jaxfne_version"] == "0.5.17"
    assert d["seeds"] == [7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008]

    ping = d["regime_summary"]["REGIME_PING"]
    ai = d["regime_summary"]["REGIME_AI"]
    assert ping["plv_r_mean"] > ai["plv_r_mean"]
    assert ping["peak_to_median_psd_mean"] > 5.0

    b1 = d["block1_t26a_coherence_sweep"]
    assert b1["pearson_r_empirical_vs_t26a"] > 0.50
    assert len(b1["sweep"]) == 6

    for block_key in ("block2_optax_mlp", "block2_lif_snn"):
        blk = d[block_key]
        for arm, row in blk.items():
            if arm == "C7-Exogenous-Cosine-Oracle":
                assert row["is_oracle"] is True
            else:
                assert row["is_oracle"] is False
            assert 0.0 <= row["acc_mean"] <= 1.0
            assert "contrast_vs_c1_constant" in row
            assert "contrast_vs_c2_shuffled" in row

    b3 = d["block3_t27b_closed_loop"]
    assert len(b3["sweep"]) == 5
    # High feedback gain (kappa_W=4.0) must induce phase-basin escape vs kappa_W=0.0
    assert b3["sweep"][0]["t27b_margin_ratio_mean"] == 0.0
    assert b3["sweep"][0]["in_basin_frac_mean"] == 1.0
    assert b3["sweep"][-1]["in_basin_frac_mean"] < 0.70
