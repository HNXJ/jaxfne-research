"""Unit tests for Lite R8 GDMS (EGM-GWM) — graded similarity, invariance, and firewalls.

Author: HN
"""
from __future__ import annotations

import numpy as np
import pytest

from jomission.omission_techtree.lite_r8_gdms import (
    GDMS_QUAL_COND_NAMES,
    GDMS_QUAL_CONDITIONS,
    GDMS_QUAL_DT005_COND_NAMES,
    GDMSParams,
    GDMSState,
    build_gdms_schedule,
    cosine_retention,
    gdms_step,
    mix_to_vec,
    run_lite_r8_qualification,
    validate_r8_dev_seeds,
)


def _mix_trace(
    events: list[tuple[int, dict[str, float]]],
    total_len: int,
    base_hz: float = 4.0,
    amp_hz: float = 26.0,
    dur: int = 5,
) -> np.ndarray:
    tr = np.full((total_len, 4), base_hz, dtype=np.float64)
    for t0, mix in events:
        vec = mix_to_vec(mix)
        for k in range(dur):
            if t0 + k < total_len:
                tr[t0 + k] = base_hz + amp_hz * vec
    return tr


def _run_trace(tr: np.ndarray, *, wm_enabled: bool = True, comp_enabled: bool = True) -> dict[str, np.ndarray]:
    params = GDMSParams()
    st = GDMSState.zeros(params)
    T = tr.shape[0]
    m_hist = np.zeros((T, 4))
    dm_hist = np.zeros(T)
    dn_hist = np.zeros(T)
    for t in range(T):
        m, dm, dn, _ = gdms_step(st, tr[t], params=params, wm_enabled=wm_enabled, comp_enabled=comp_enabled)
        m_hist[t] = m
        dm_hist[t] = dm
        dn_hist[t] = dn
    return {"m_wm": m_hist, "dm": dm_hist, "dn": dn_hist}


def test_nostim_zero_fixed_point() -> None:
    out = _run_trace(np.full((150, 4), 4.0, dtype=np.float64))
    assert np.all(out["m_wm"] == 0.0)
    assert np.all(out["dm"] == 0.0)
    assert np.all(out["dn"] == 0.0)


def test_channel_permutation_equivariance() -> None:
    perm = [2, 0, 3, 1]
    tr = _mix_trace([(20, {"A": 0.5, "C": 0.5}), (75, {"B": 0.7, "D": 0.3})], 120)
    out_a = _run_trace(tr)
    out_p = _run_trace(tr[:, perm])
    np.testing.assert_allclose(out_p["m_wm"], out_a["m_wm"][:, perm], atol=1e-12)
    np.testing.assert_allclose(out_p["dm"], out_a["dm"], atol=1e-12)
    np.testing.assert_allclose(out_p["dn"], out_a["dn"], atol=1e-12)


def test_graded_psychometric_monotonic_and_antisymmetric_at_half() -> None:
    diffs = []
    for lam in (0.00, 0.25, 0.50, 0.75, 1.00):
        t_mix = {}
        if 1.0 - lam > 0.0:
            t_mix["C"] = 1.0 - lam
        if lam > 0.0:
            t_mix["D"] = lam
        out = _run_trace(_mix_trace([(20, {"C": 1.0}), (75, t_mix)], 105))
        assert np.max(out["dm"][20:28]) == 0.0 and np.max(out["dn"][20:28]) == 0.0
        dm = float(np.max(out["dm"][75:83]))
        dn = float(np.max(out["dn"][75:83]))
        diffs.append(dn - dm)
        if lam == 0.50:
            assert abs(dm - dn) < 0.05
    assert all(diffs[i] < diffs[i + 1] for i in range(4)), f"Non-monotonic: {diffs}"


def test_diagonal_blends_and_distractor_immunity() -> None:
    out_ac_ac = _run_trace(_mix_trace([(20, {"A": 0.5, "C": 0.5}), (75, {"A": 0.5, "C": 0.5})], 105))
    out_ac_bd = _run_trace(_mix_trace([(20, {"A": 0.5, "C": 0.5}), (75, {"B": 0.5, "D": 0.5})], 105))
    assert cosine_retention(out_ac_ac["m_wm"][74], {"A": 0.5, "C": 0.5}) >= 0.99
    assert np.max(out_ac_ac["dm"][75:83]) > np.max(out_ac_ac["dn"][75:83])
    assert np.max(out_ac_bd["dn"][75:83]) > np.max(out_ac_bd["dm"][75:83])

    # Mid-delay distractor A inside D=70
    out_dist = _run_trace(_mix_trace([(20, {"C": 1.0}), (55, {"A": 1.0}), (95, {"D": 1.0})], 120))
    assert cosine_retention(out_dist["m_wm"][94], {"C": 1.0}) >= 0.99
    assert np.linalg.norm(out_dist["m_wm"][94]) >= 0.70
    assert out_dist["m_wm"][94, 0] == 0.0


def test_ablations_reject_1step_spike_and_guards() -> None:
    # 1-step transient spike rejected by dwell_steps=2
    spk = np.full((60, 4), 4.0, dtype=np.float64)
    spk[10, 2] = 28.0
    out_spk = _run_trace(spk)
    assert np.all(out_spk["m_wm"] == 0.0)

    tr = _mix_trace([(20, {"C": 1.0}), (75, {"D": 1.0})], 105)
    out_nowm = _run_trace(tr, wm_enabled=False, comp_enabled=True)
    assert np.all(out_nowm["m_wm"] == 0.0) and np.all(out_nowm["dm"] == 0.0) and np.all(out_nowm["dn"] == 0.0)
    out_nocomp = _run_trace(tr, wm_enabled=True, comp_enabled=False)
    assert np.linalg.norm(out_nocomp["m_wm"][74]) >= 0.70
    assert np.all(out_nocomp["dm"] == 0.0) and np.all(out_nocomp["dn"] == 0.0)

    with pytest.raises(RuntimeError, match="Omission/invalid token"):
        build_gdms_schedule({"C": 0.5, "X": 0.5}, {"D": 1.0})
    with pytest.raises(RuntimeError, match="Omission/invalid token"):
        build_gdms_schedule({"C": 1.0}, {"_": 1.0})
    with pytest.raises(RuntimeError, match="reserved R8 qualification"):
        validate_r8_dev_seeds([14521])
    assert validate_r8_dev_seeds([14501, 14508]) == [14501, 14508]
    assert set(GDMS_QUAL_DT005_COND_NAMES).issubset(set(GDMS_QUAL_COND_NAMES))
    for name, s_m, t_m, *_ in GDMS_QUAL_CONDITIONS:
        if name.startswith(("NoWM_", "NoComp_", "Alpha0_")):
            assert set(s_m).issubset({"C", "D"}) and set(t_m).issubset({"C", "D"})


def test_qualification_runner_fail_closed_guards() -> None:
    with pytest.raises(RuntimeError, match="owner_authorized_r8"):
        run_lite_r8_qualification(owner_authorized_r8=False)
    with pytest.raises(RuntimeError, match="omission current"):
        run_lite_r8_qualification(gdms_params=GDMSParams(g_om_pA=1.0), owner_authorized_r8=True)
