"""Red-first tests for laminar-longterm-habituation (SPEC_v0.1.md)."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.fixation_oglo.longterm_habituation import (
    LT_HAB_CONF_SEEDS_8_LOCKED,
    LT_HAB_DEV_SEEDS_3,
    LongTermHabConfig,
    compute_t8b_gain_decomposition,
    generate_multiblock_stream,
    run_continuous_lthab_stream,
    run_lthab_arm_metrics,
    validate_lthab_conf_seeds,
    validate_lthab_dev_seeds,
)


def test_seed_firewall_allows_dev_and_blocks_retired_and_locked() -> None:
    validate_lthab_dev_seeds(LT_HAB_DEV_SEEDS_3)
    for bad in [1377, 2018, 2042, 2050, 3027, 4020, 5027, 6027, 7027, 8027]:
        with pytest.raises(RuntimeError, match="forbidden"):
            validate_lthab_dev_seeds([bad])
    for locked in LT_HAB_CONF_SEEDS_8_LOCKED:
        with pytest.raises(RuntimeError, match="forbidden"):
            validate_lthab_dev_seeds([locked])


def test_t8b_constant_gain_decomposition_identities() -> None:
    base = np.array([4.0, 6.0, 5.0, 8.0, 7.0, 3.0, 5.0], dtype=np.float64)
    # Pure scalar gain scaling -> gain_share == 1.0
    pure_gain = 1.25 * base
    out_gain = compute_t8b_gain_decomposition(base, pure_gain)
    assert out_gain["gain_share"] == pytest.approx(1.0, abs=1e-9)
    assert out_gain["amplitude_modulation_flag"] is True

    # Pure orthogonal redistribution (dot(delta, base) == 0) -> gain_share == 0.0
    delta_orth = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 5.0, -3.0], dtype=np.float64)
    assert float(np.dot(delta_orth, base)) == pytest.approx(0.0, abs=1e-12)
    out_orth = compute_t8b_gain_decomposition(base, base + delta_orth)
    assert out_orth["gain_share"] == pytest.approx(0.0, abs=1e-9)
    assert out_orth["amplitude_modulation_flag"] is False

    # Mixed vector -> bounded in [0, 1]
    out_mix = compute_t8b_gain_decomposition(base, pure_gain + delta_orth)
    assert 0.0 < out_mix["gain_share"] < 1.0


def test_zero_reset_stream_continuity_exact_carry() -> None:
    cfg = LongTermHabConfig(dt_ms=5.0, tau_hab_s=25.0, tau_plast_s=60.0)
    stream, meta = generate_multiblock_stream(
        seed=12301,
        n_trials=4,
        block_mode="alternating",
        trials_per_block=2,
        dt_ms=5.0,
    )
    full = run_continuous_lthab_stream(12301, stream, cfg, arm="Full", return_state=True)
    mid = stream.shape[0] // 2
    part1 = run_continuous_lthab_stream(12301, stream[:mid], cfg, arm="Full", return_state=True)
    part2 = run_continuous_lthab_stream(
        12301, stream[mid:], cfg, arm="Full", init_state=part1["final_state"], return_state=True
    )
    assert full["empirical_omission_data_accessed"] is False
    assert full["use_is_stim_flag"] is False
    np.testing.assert_allclose(part2["r_e"], full["r_e"][mid:], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(part2["h_hab"], full["h_hab"][mid:], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(part2["w_slow"], full["w_slow"][mid:], atol=1e-6, rtol=1e-6)
    assert meta["n_trials"] == 4


def test_negative_control_stationarity_and_determinism_smoke() -> None:
    cfg = LongTermHabConfig(dt_ms=5.0, tau_hab_s=25.0, tau_plast_s=60.0)
    stream, meta = generate_multiblock_stream(
        seed=12301,
        n_trials=20,
        block_mode="alternating",
        trials_per_block=10,
        dt_ms=5.0,
    )
    res_full_a = run_continuous_lthab_stream(12301, stream, cfg, arm="Full")
    res_full_b = run_continuous_lthab_stream(12301, stream, cfg, arm="Full")
    res_c0 = run_continuous_lthab_stream(12301, stream, cfg, arm="C0_FastOnly")

    # Bit-exact CPU determinism
    np.testing.assert_array_equal(res_full_a["r_e"], res_full_b["r_e"])
    np.testing.assert_array_equal(res_full_a["h_hab"], res_full_b["h_hab"])

    m_full = run_lthab_arm_metrics(res_full_a, meta, cfg)
    m_c0 = run_lthab_arm_metrics(res_c0, meta, cfg)

    # Stationarity & bounds
    assert m_full["stationarity"]["all_finite"] is True
    assert m_full["stationarity"]["w_in_bounds"] is True
    assert 0.2 <= m_full["stationarity"]["rate_ratio_late_over_early"] <= 2.0

    # C0_FastOnly must have zero slow habituation state & zero slow plasticity delta
    assert float(np.max(np.abs(res_c0["h_hab"]))) == 0.0
    assert float(np.max(np.abs(res_c0["w_slow"] - res_c0["w_slow"][0]))) == 0.0
    assert float(np.max(np.abs(res_full_a["h_hab"]))) > 0.0
    assert m_c0["empirical_omission_data_accessed"] is False
    assert m_c0["use_is_stim_flag"] is False


def test_conf_seed_validator_and_decoupled_surprise_baseline() -> None:
    validate_lthab_conf_seeds(LT_HAB_CONF_SEEDS_8_LOCKED)
    for bad in [12301, 12326, 12335, 1377, 3027]:
        with pytest.raises(RuntimeError, match="outside authorized confirmatory set"):
            validate_lthab_conf_seeds([bad])

    cfg_dec = LongTermHabConfig(
        dt_ms=5.0,
        tau_hab_s=25.0,
        tau_plast_s=60.0,
        decouple_surprise_baseline=True,
        tau_surp_base_s=20.0,
    )
    stream, meta = generate_multiblock_stream(
        seed=12301, n_trials=20, block_mode="alternating", trials_per_block=10, dt_ms=5.0
    )
    full = run_continuous_lthab_stream(12301, stream, cfg_dec, arm="Full", return_state=True)
    mid = stream.shape[0] // 2
    p1 = run_continuous_lthab_stream(12301, stream[:mid], cfg_dec, arm="Full", return_state=True)
    p2 = run_continuous_lthab_stream(
        12301, stream[mid:], cfg_dec, arm="Full", init_state=p1["final_state"], return_state=True
    )
    np.testing.assert_allclose(p2["r_e"], full["r_e"][mid:], atol=1e-5, rtol=1e-5)

    m_dec = run_lthab_arm_metrics(full, meta, cfg_dec)
    assert m_dec["stationarity"]["stationarity_pass"] is True
    assert m_dec["perturbation"]["pfc_s_omit_minus_intact_hz"] > 0.10
