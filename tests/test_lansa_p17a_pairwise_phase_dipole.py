"""Unit tests for LANSA-P17a: Exact 6-Pair Channel Cross-Spectrum & Spatial-Dipole Diagnostic."""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_lansa_p17a_pairwise_phase_dipole as p17a


def test_6pair_closure_and_opposite_dipole_sign_law() -> None:
    """Synthetic test verifying exact 6-pair closure and T9/T10 sign law."""
    rng = np.random.default_rng(42)
    T, N_E, C, F = 2000, 10, 5, 4
    freqs = np.array([5.0, 6.0, 15.0, 20.0])
    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in freqs], dtype=np.int64)
    channels = np.array([-0.5, -0.3, 0.0, 0.3, 0.5])

    # Build synthetic currents: PV (idx 3) and SST (idx 4) anti-phase at 5 Hz, in-phase at 20 Hz
    t = np.arange(T) * 1e-3
    i5 = np.zeros((T, N_E, 5), dtype=np.float64)
    s_th = np.sin(2.0 * np.pi * 5.0 * t)[:, None]
    s_ab = np.sin(2.0 * np.pi * 20.0 * t)[:, None]
    i5[:, :, 3] = s_th + s_ab + 0.05 * rng.standard_normal((T, N_E))  # PV
    i5[:, :, 4] = -s_th + s_ab + 0.05 * rng.standard_normal((T, N_E))  # SST

    # Opposite spatial dipole between PV (comp 2) and SST (comp 3): K_PV = +1, K_SST = -1
    K = np.zeros((N_E, C, F, 4), dtype=np.complex128)
    K[:, :, :, 2] = 1.0
    K[:, :, :, 3] = -1.0

    out = p17a.decompose_6pair_phase_dipole(i5, K, idx_f, freqs, channels)
    assert out["max_closure_rel_err"] < 1e-12
    assert out["bands"]["theta"]["dipole_cos_K"]["PV__SST_VIP"] == pytest.approx(-1.0, abs=1e-6)
    # T9: opposite dipole + anti-phase in theta -> strictly constructive (> 0)
    assert out["bands"]["theta"]["current_phase_cos"]["PV__SST_VIP"] < -0.8
    assert out["bands"]["theta"]["pair_frac"]["PV__SST_VIP"] > 0.3
    # T10: opposite dipole + in-phase in alpha/beta -> strictly destructive (< 0)
    assert out["bands"]["ab"]["current_phase_cos"]["PV__SST_VIP"] > 0.8
    assert out["bands"]["ab"]["pair_frac"]["PV__SST_VIP"] < -0.3
