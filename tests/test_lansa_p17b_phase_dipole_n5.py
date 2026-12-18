"""Unit tests for LANSA-P17b: n=5 Phase-Dipole Replication & SST/VIP Dissection."""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_lansa_p17b_phase_dipole_n5 as p17b


def test_mean_ci_exact() -> None:
    st = p17b._mean_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert st["n"] == 5
    assert st["mean"] == pytest.approx(3.0)
    assert st["ci95_lo"] < 3.0 < st["ci95_hi"]


def test_sst_vip_budget_synthetic_antiphase() -> None:
    """Verify SST vs VIP separation and anti-phase PV-SST spiking/current detection."""
    T_ms = 2000
    dt_ms = 0.1
    n_steps = int(T_ms / dt_ms)
    N = 40
    sp_eval = np.zeros((n_steps, N), dtype=np.bool_)
    t_ms = np.arange(T_ms)
    # 6 Hz anti-phase firing in S_PV (10..20) vs S_SST (20..30)
    pv_on = np.sin(2.0 * np.pi * 6.0 * t_ms * 1e-3) > 0.0
    sst_on = ~pv_on
    for ms_i in range(T_ms):
        if pv_on[ms_i]:
            sp_eval[ms_i * 10, 10:20] = True
        if sst_on[ms_i]:
            sp_eval[ms_i * 10, 20:30] = True

    sp_arm = {
        "pop_slices": {
            "S_E": slice(0, 10),
            "S_PV": slice(10, 20),
            "S_SST": slice(20, 30),
            "S_VIP": slice(30, 40),
        },
        "edge_pre": np.array([10, 20, 30], dtype=np.int32),
        "edge_post": np.array([0, 0, 0], dtype=np.int32),
        "edge_weight_nS": np.array([10.0, 5.0, 0.5], dtype=np.float32),
        "edge_receptor": np.array([1, 2, 3], dtype=np.int32),
    }
    freqs = np.array([4.0, 6.0, 8.0, 15.0, 25.0, 40.0])
    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in freqs], dtype=np.int64)
    out = p17b.compute_sst_vip_and_spike_phase_budget(sp_eval, sp_arm, idx_f, freqs, dt_ms=dt_ms)
    assert out["theta"]["spk_cos_PV_SST"] < -0.9
    assert out["theta"]["rec_sst_power_share"] > 0.99
