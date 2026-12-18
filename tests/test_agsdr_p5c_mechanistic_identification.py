"""Verification tests for AGSDR-P5c (v2) mechanistic identification."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jaxfne.emitters_adex import simulate_adex

from scripts.run_agsdr_p5c_mechanistic_identification import (
    PROTOCOL_SHA,
    SEEDS_P5C,
    CausalEIPhaseTracker,
    build_ping_network_spec,
    make_stepped_adex_stepper,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
P5C_JSON = REPO_ROOT / "results" / "agsdr" / "agsdr_p5c_mechanistic_identification_v1.json"
P5C_FIG = REPO_ROOT / "results" / "agsdr" / "fig_agsdr_p5c_mechanistic_identification.png"


def test_causal_tracker_zero_future_leakage() -> None:
    rng = np.random.default_rng(123)
    n = 100
    re = rng.uniform(5.0, 25.0, size=n)
    ri = rng.uniform(10.0, 40.0, size=n)
    t0 = 50
    re_pert = re.copy()
    ri_pert = ri.copy()
    re_pert[t0 + 1 :] += 400.0
    ri_pert[t0 + 1 :] -= 400.0

    tr0 = CausalEIPhaseTracker()
    tr1 = CausalEIPhaseTracker()
    out0 = [tr0.step(re[k], ri[k]) for k in range(n)]
    out1 = [tr1.step(re_pert[k], ri_pert[k]) for k in range(n)]

    for k in range(t0 + 1):
        assert out0[k] == out1[k]
    assert out0[t0 + 1 :] != out1[t0 + 1 :]


def test_stepped_adex_zero_feedback_parity_with_simulate_adex() -> None:
    spec = build_ping_network_spec(9999, t_total_ms=200.0)
    init_adex, adv_adex = make_stepped_adex_stepper(spec)
    st = init_adex()
    zfb = jnp.zeros((spec["n_tot"],), dtype=jnp.float32)
    _, spk_step = adv_adex(st, jnp.asarray(spec["i_ext_pA"]), zfb)
    ref = simulate_adex(
        params=spec["params"],
        I_ext_pA=jnp.asarray(spec["i_ext_pA"]),
        dt_ms=spec["dt_ms"],
        n_steps=spec["n_steps"],
        decay="exp",
        edge_pre=spec["edge_pre"],
        edge_post=spec["edge_post"],
        edge_weight_nS=spec["edge_weight_nS"],
        edge_receptor=spec["edge_receptor"],
        edge_delay_steps=spec["edge_delay_steps"],
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 8.0),
        record_v=False,
    )
    assert np.array_equal(np.asarray(spk_step, dtype=bool), np.asarray(ref["spikes"], dtype=bool))


def test_p5c_receipt_schema_causal_flags_and_multiplicity() -> None:
    assert P5C_JSON.exists(), f"Missing P5c JSON: {P5C_JSON}"
    assert P5C_FIG.exists(), f"Missing P5c figure: {P5C_FIG}"
    d = json.loads(P5C_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "agsdr.p5c_mechanistic_identification.v2"
    assert d["protocol_sha"] == PROTOCOL_SHA
    assert d["jaxfne_version"] == "0.5.17"
    assert d["seeds"] == SEEDS_P5C
    assert d["n_seeds"] == 12
    assert d["df"] == 11

    ex_post_arms = {
        "M2-Constant-RealizedMean",
        "M3-Shuffled-Endog",
        "M4-CircularShift-Endog",
        "M7-ClosedLoop-Replay",
    }
    valid_verdicts = {
        "MECHANISTIC_SUPERIORITY",
        "MECHANISTIC_EQUIVALENCE_OR_FALSIFIED",
        "INCONCLUSIVE",
    }

    for task_key in ("lif_snn", "optax_mlp"):
        t = d["tasks"][task_key]
        assert t["mechanistic_verdict"] in valid_verdicts
        assert len(t["arms"]) == 9
        for arm, row in t["arms"].items():
            assert row["is_oracle"] is False
            if arm in ex_post_arms:
                assert row["causally_deployable"] is False
                assert row["causal_class"] == "EX_POST_MECHANISTIC_CONTROL"
            else:
                assert row["causally_deployable"] is True
                assert row["causal_class"] == "ONLINE_CAUSAL"
            eff = row["efficiency"]
            assert eff["t_total_s"] >= eff["t_opt_s"]
            assert 0.0 <= eff["adex_overhead_fraction"] <= 1.0
        assert t["arms"]["M5-Endog-OpenLoop"]["efficiency"]["t_adex_s"] > 0.0
        assert t["arms"]["M6-Endog-ClosedLoop"]["efficiency"]["t_adex_s"] > 0.0

        fam_a = t["family_a_mechanistic_iut"]
        assert set(fam_a.keys()) == {"M5_minus_M2_DC", "M5_minus_M4_Align"}
        for c in fam_a.values():
            for field in (
                "statistical_superiority",
                "estimated_meaningful_improvement",
                "confidence_bounded_meaningful_superiority",
                "tost_equivalent",
                "p_holm",
            ):
                assert field in c

        fam_b = t["family_b_reciprocal_and_utility_holm"]
        assert len(fam_b) == 5
        for c in fam_b.values():
            assert "p_holm" in c and "holm_significant_05" in c
