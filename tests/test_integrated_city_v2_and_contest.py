"""Tests for jaxfne 0.5.19 migration, City v2 (TC-RE/NMDA/FIM), and Contest 2 DMS."""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jomission.integrated.contest_harness import (
    derive_hidden_seeds,
    score_genome_bytes,
)
from jomission.integrated.core import (
    AugmentationConfig,
    IntegratedColumnConfig,
    compute_four_modality_observables,
    simulate_integrated_column_batch,
    verify_radial_meg_nullity_and_eeg_sensitivity,
)
from jomission.integrated.pharmacology import (
    ReceptorModulation,
    ach_modulation,
    da_modulation,
    ketamine_nmda_modulation,
    propofol_gabaa_modulation,
    verify_pk_mass_conservation,
)
from jomission.integrated.pharmacology_circuit_v2 import (
    INTEGRATED_CITY_V2_DEV_8,
    IntegratedCityV2Config,
    _tc_rate_hz_mean,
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


def test_pharmacology_and_core_zero_x64_truncation_warnings() -> None:
    prev_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            mods = [
                propofol_gabaa_modulation(2.5),
                ketamine_nmda_modulation(0.3),
                ach_modulation(0.5),
                da_modulation(0.5),
            ]
            pk = verify_pk_mass_conservation(n_steps=10, infusion_steps=4)
            nullity = verify_radial_meg_nullity_and_eeg_sensitivity()
            cfg = IntegratedColumnConfig(duration_ms=80.0, warmup_ms=20.0)
            aug = AugmentationConfig(n_columns=2, n_sensors=4)
            batch = simulate_integrated_column_batch([7018], cfg, scale_n=1.0)
            obs = compute_four_modality_observables(batch, cfg, aug, scale_n=1.0)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    trunc = [w for w in caught if "truncated to dtype float32" in str(w.message)]
    assert trunc == [], f"Unexpected float64 truncation warnings: {[str(w.message) for w in trunc]}"
    for m in mods:
        assert math.isfinite(m.max_abs_delta_from_identity())
    assert math.isfinite(pk["relative_mass_balance_error"])
    assert math.isfinite(nullity["max_abs_meg_radial_T_per_Am"])
    assert math.isfinite(nullity["max_abs_eeg_radial_V_per_Am"])
    assert math.isfinite(obs["lfp"]["rms_V"])
    assert math.isfinite(obs["eeg"]["rms_V"])
    assert math.isfinite(obs["meg"]["rms_T"])


def test_tc_rate_hz_mean_uses_config_warmup_slice() -> None:
    arr = np.arange(2 * 300, dtype=np.float64).reshape(2, 300)
    default_col = IntegratedCityV2Config().col
    assert int(round(default_col.warmup_ms / default_col.dt_ms)) == 200
    assert _tc_rate_hz_mean(arr, default_col) == float(np.mean(arr[:, 200:]))

    col_50_2 = IntegratedColumnConfig(warmup_ms=50.0, dt_ms=2.0)
    assert _tc_rate_hz_mean(arr, col_50_2) == float(np.mean(arr[:, 25:]))
    assert _tc_rate_hz_mean(arr, col_50_2) != float(np.mean(arr[:, 200:]))

    col_30_05 = IntegratedColumnConfig(warmup_ms=30.0, dt_ms=0.5)
    assert _tc_rate_hz_mean(arr, col_30_05) == float(np.mean(arr[:, 60:]))
