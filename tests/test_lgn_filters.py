"""Strictly read-only tests for the biophysical LGN moving-grating front-end."""
from __future__ import annotations

import numpy as np

from jomission.visual import (
    build_lgn_filter_bank,
    generate_grating_frames,
    generate_lgn_rates,
    generate_lgn_spikes,
    lgn_population_spectrum,
)


def test_lgn_gray_vs_grating_and_orientation_separation() -> None:
    bank = build_lgn_filter_bank(n_grid=5, dt_ms=1.0)
    rng = np.random.default_rng(123)

    # 1. Gray screen: flat stationary rate = r_base_hz, no 50-80 Hz peak
    gray = generate_grating_frames(bank, duration_ms=2000.0, contrast=0.0)
    r_gray = generate_lgn_rates(bank, gray)
    assert np.allclose(r_gray, bank.r_base_hz)
    sp_gray = generate_lgn_spikes(r_gray, bank.dt_ms, rng)
    fw_g, psd_g = lgn_population_spectrum(sp_gray)
    gm_g = (fw_g >= 50.0) & (fw_g <= 80.0)
    base_g = (fw_g >= 5.0) & (fw_g <= 30.0)
    assert float(np.max(psd_g[gm_g]) / max(float(np.mean(psd_g[base_g])), 1e-12)) < 2.5

    # 2. Drifting grating (C=0.8, 2 Hz): strong 2 Hz modulation, no 50-80 Hz peak
    gr_a = generate_grating_frames(bank, duration_ms=2000.0, theta_deg=45.0, contrast=0.8, sf_cpd=0.04, tf_hz=2.0)
    r_a = generate_lgn_rates(bank, gr_a)
    assert float(np.std(r_a)) > 1.0
    sp_a = generate_lgn_spikes(r_a, bank.dt_ms, rng)
    fw_a, psd_a = lgn_population_spectrum(sp_a)
    gm_a = (fw_a >= 50.0) & (fw_a <= 80.0)
    low_a = (fw_a >= 10.0) & (fw_a <= 30.0)
    assert float(np.max(psd_a[gm_a]) / max(float(np.mean(psd_a[low_a])), 1e-12)) < 2.5

    # 3. Orientation separation: A=45 deg vs B=135 deg produce distinct LGN population patterns
    gr_b = generate_grating_frames(bank, duration_ms=2000.0, theta_deg=135.0, contrast=0.8, sf_cpd=0.04, tf_hz=2.0)
    r_b = generate_lgn_rates(bank, gr_b)
    v_a = r_a[200:].ravel() - np.mean(r_a[200:])
    v_b = r_b[200:].ravel() - np.mean(r_b[200:])
    cos_sim = float(np.dot(v_a, v_b) / (np.linalg.norm(v_a) * np.linalg.norm(v_b) + 1e-12))
    assert abs(cos_sim) < 0.5
