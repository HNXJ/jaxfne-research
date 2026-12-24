"""Tests for jaxfne 0.5.19 migration, City v2 (TC-RE/NMDA/FIM), and Contest 2 DMS."""
from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import pytest

from jomission.integrated.contest_harness import (
    derive_hidden_seeds,
    score_genome_bytes,
)
from jomission.integrated.pharmacology import ReceptorModulation, propofol_gabaa_modulation
from jomission.integrated.pharmacology_circuit_v2 import (
    INTEGRATED_CITY_V2_DEV_8,
    validate_city_v2_seeds,
)
from jomission.integrated.thalamocortical import (
    ThalamocorticalConfig,
    init_tcre_state,
    step_tcre_oscillator,
)

ROOT = Path(__file__).resolve().parents[1]


def test_city_v2_seed_guard_forbids_all_prior_banks() -> None:
    validate_city_v2_seeds(INTEGRATED_CITY_V2_DEV_8)
    for bad in (1377, 2026, 2050, 2060, 3027, 4027, 5018, 6018, 7018, 8018, 9027, 9034):
        with pytest.raises(RuntimeError, match="forbidden"):
            validate_city_v2_seeds([bad])


def test_tcre_zero_coupling_identity_and_propofol_prolongation() -> None:
    st0 = init_tcre_state()
    cfg0 = ThalamocorticalConfig(g_tc_ctx=0.0)
    _, out0 = step_tcre_oscillator(st0, jnp.float32(0.5), 1.0, cfg0, ReceptorModulation.identity())
    assert float(out0["i_tc_to_ctx"]) == 0.0

    # Propofol prolongs RE->TC GABA_A decay so an elevated s_gabaa_re decays slower than baseline
    cfg = ThalamocorticalConfig(g_tc_ctx=0.45)
    st_elev = st0._replace(v_re=jnp.float32(-85.0), s_gabaa_re=jnp.float32(1.0))
    st_b, st_p = st_elev, st_elev
    mod_b = ReceptorModulation.identity()
    mod_p = propofol_gabaa_modulation(5.0)
    for _ in range(30):
        st_b, out_b = step_tcre_oscillator(st_b, jnp.float32(0.0), 1.0, cfg, mod_b)
        st_p, out_p = step_tcre_oscillator(st_p, jnp.float32(0.0), 1.0, cfg, mod_p)
    assert float(out_p["s_gabaa_re"]) > float(out_b["s_gabaa_re"])


def test_contest_byte_scoring_and_deterministic_hidden_seeds() -> None:
    b1, n1 = score_genome_bytes({"name": "a", "notes": "long note", "g_nmda": 0.9, "use_stf": True})
    b2, n2 = score_genome_bytes({"name": "much_longer_name", "g_nmda": 0.9, "use_stf": True})
    assert b1 == b2
    assert n1 == n2 == 1

    ledger = [{"name": "c1", "bytes": b1}]
    s1 = derive_hidden_seeds(ledger, n_hidden=7)
    s2 = derive_hidden_seeds(ledger, n_hidden=7)
    assert s1 == s2
    assert len(set(s1)) == 7
    assert all(9200 <= s <= 9999 for s in s1)


def test_0519_city_v2_and_contest2_receipts_if_present() -> None:
    p_mig = ROOT / "results" / "jaxfne_0519_migration.json"
    if p_mig.exists():
        m = json.loads(p_mig.read_text(encoding="utf-8"))
        assert m["verdict"] == "PASS"
        assert m["parity_vs_0518"]["config_hash_exact_match"] is True
        assert m["physics_invariants"]["all_pass"] is True

    p_c2 = ROOT / "results" / "integrated_city" / "jaxfne_integrated_city_v2_pharm_tcre_fim.json"
    if p_c2.exists():
        r = json.loads(p_c2.read_text(encoding="utf-8"))
        assert r["invariants"]["all_physics_pass"] is True
        assert r["empirical_omission_data_accessed"] is False

    p_con = ROOT / "results" / "integrated_city" / "jdna_contest2_dms_v1.json"
    if p_con.exists():
        c = json.loads(p_con.read_text(encoding="utf-8"))
        assert c["empirical_omission_data_accessed"] is False
        c0 = next(x for x in c["public_results"] if x["name"] == "C0_NoWM_Control")
        assert c0["passed"] is False
