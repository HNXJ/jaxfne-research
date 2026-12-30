"""Unit tests for Lite R7 DMS (EGM-WM) — zero oracle, invariance, and ablations.

Author: HN
"""
from __future__ import annotations

import numpy as np
import pytest

from jomission.omission_techtree.lite_r7_dms import (
    DMS_QUAL_COND_NAMES,
    DMS_QUAL_CONDITIONS,
    DMS_QUAL_DT005_COND_NAMES,
    DMS_V2_PARAMS,
    DMS_V3_PARAMS,
    DMSParams,
    DMSState,
    build_dms_schedule,
    dms_step,
    run_lite_r7_qualification,
    run_lite_r7_v2_qualification,
    run_lite_r7_v3_qualification,
    validate_r7_dev_seeds,
)


def _burst_trace(events: list[tuple[int, int]], total_len: int, base_hz: float = 4.0, amp_hz: float = 30.0, dur: int = 5) -> np.ndarray:
    tr = np.full((total_len, 4), base_hz, dtype=np.float64)
    for t0, ch in events:
        tr[t0 : t0 + dur, ch] = amp_hz
    return tr


def _run_trace(tr: np.ndarray, *, wm_enabled: bool = True, comp_enabled: bool = True) -> dict[str, np.ndarray]:
    params = DMSParams()
    st = DMSState.zeros(params)
    T = tr.shape[0]
    m_hist = np.zeros((T, 4))
    dm_hist = np.zeros(T)
    dn_hist = np.zeros(T)
    for t in range(T):
        m, dm, dn, _ = dms_step(st, tr[t], params=params, wm_enabled=wm_enabled, comp_enabled=comp_enabled)
        m_hist[t] = m
        dm_hist[t] = dm
        dn_hist[t] = dn
    return {"m_wm": m_hist, "dm": dm_hist, "dn": dn_hist}


def test_nostim_zero_fixed_point() -> None:
    tr = np.full((250, 4), 4.0, dtype=np.float64)
    out = _run_trace(tr)
    assert np.all(out["m_wm"] == 0.0)
    assert np.all(out["dm"] == 0.0)
    assert np.all(out["dn"] == 0.0)


def test_channel_permutation_equivariance() -> None:
    perm = [2, 0, 3, 1]
    tr_a = _burst_trace([(20, 0), (75, 1)], 120)
    tr_p = tr_a[:, perm]
    out_a = _run_trace(tr_a)
    out_p = _run_trace(tr_p)
    np.testing.assert_allclose(out_p["m_wm"], out_a["m_wm"][:, perm], atol=1e-12)
    np.testing.assert_allclose(out_p["dm"], out_a["dm"], atol=1e-12)
    np.testing.assert_allclose(out_p["dn"], out_a["dn"], atol=1e-12)


def test_variable_delay_and_distractor_immunity() -> None:
    for delay_steps in (30, 50, 90):
        t_test = 20 + 5 + delay_steps
        out_m = _run_trace(_burst_trace([(20, 0), (t_test, 0)], t_test + 20))
        out_n = _run_trace(_burst_trace([(20, 0), (t_test, 1)], t_test + 20))
        assert out_m["m_wm"][t_test - 1, 0] >= 0.70
        assert np.max(out_m["m_wm"][t_test - 1, 1:]) == 0.0
        assert np.max(out_m["dm"][20:28]) == 0.0
        assert np.max(out_m["dn"][20:28]) == 0.0
        assert np.max(out_m["dm"][t_test : t_test + 8]) >= 0.40
        assert np.max(out_m["dn"][t_test : t_test + 8]) <= 0.05
        assert np.max(out_n["dn"][t_test : t_test + 8]) >= 0.40
        assert np.max(out_n["dm"][t_test : t_test + 8]) <= 0.05

    # Mid-delay distractor K=2 at +30 steps inside D=70
    t_dist = 20 + 5 + 30
    t_test = 20 + 5 + 70
    out_dm = _run_trace(_burst_trace([(20, 0), (t_dist, 2), (t_test, 0)], t_test + 20))
    out_dn = _run_trace(_burst_trace([(20, 0), (t_dist, 2), (t_test, 1)], t_test + 20))
    assert out_dm["m_wm"][t_test - 1, 0] >= 0.70
    assert np.max(out_dm["m_wm"][t_test - 1, 1:]) == 0.0
    assert np.max(out_dm["dm"][t_test : t_test + 8]) >= 0.40
    assert np.max(out_dn["dn"][t_test : t_test + 8]) >= 0.40


def test_ablations_nowm_and_nocomp() -> None:
    tr = _burst_trace([(20, 0), (75, 1)], 100)
    out_nowm = _run_trace(tr, wm_enabled=False, comp_enabled=True)
    assert np.all(out_nowm["m_wm"] == 0.0)
    assert np.all(out_nowm["dm"] == 0.0)
    assert np.all(out_nowm["dn"] == 0.0)

    out_nocomp = _run_trace(tr, wm_enabled=True, comp_enabled=False)
    assert out_nocomp["m_wm"][74, 0] >= 0.70
    assert np.all(out_nocomp["dm"] == 0.0)
    assert np.all(out_nocomp["dn"] == 0.0)


def test_forbids_omissions_and_protects_reserved_seeds() -> None:
    with pytest.raises(RuntimeError, match="Omission/invalid token"):
        build_dms_schedule("X", "A")
    with pytest.raises(RuntimeError, match="Omission/invalid token"):
        build_dms_schedule("A", "_")
    with pytest.raises(RuntimeError, match="distractor"):
        build_dms_schedule("A", "B", distractor_tok="X")
    with pytest.raises(RuntimeError, match="reserved R7 qualification"):
        validate_r7_dev_seeds([14441])
    with pytest.raises(RuntimeError, match="reserved R7 qualification"):
        validate_r7_dev_seeds([14460])
    assert validate_r7_dev_seeds([14421, 14428]) == [14421, 14428]


def test_qual_conditions_use_orthogonal_y_ablations_and_dt005_subset() -> None:
    ablation_prefixes = ("NoWM_", "NoComp_", "Alpha0_")
    ablation_rows = [row for row in DMS_QUAL_CONDITIONS if row[0].startswith(ablation_prefixes)]
    assert len(ablation_rows) == 12
    for name, s_tok, t_tok, *_ in ablation_rows:
        assert s_tok in {"C", "D"}, f"{name} sample {s_tok} not orthogonal y-axis"
        assert t_tok in {"C", "D"}, f"{name} test {t_tok} not orthogonal y-axis"
    assert set(DMS_QUAL_DT005_COND_NAMES).issubset(set(DMS_QUAL_COND_NAMES))
    assert DMS_QUAL_DT005_COND_NAMES == ("NoStim", "CC_D100", "CD_D100", "CAC_dist", "CAD_dist")


def test_qualification_runner_fail_closed_guards() -> None:
    with pytest.raises(RuntimeError, match="owner_authorized_r7"):
        run_lite_r7_qualification(owner_authorized_r7=False)
    with pytest.raises(RuntimeError, match="omission current"):
        run_lite_r7_qualification(dms_params=DMSParams(g_om_pA=1.0), owner_authorized_r7=True)
    with pytest.raises(RuntimeError, match="owner_authorized_r7_v2"):
        run_lite_r7_v2_qualification(owner_authorized_r7_v2=False)
    with pytest.raises(RuntimeError, match="owner_authorized_r7_v3"):
        run_lite_r7_v3_qualification(owner_authorized_r7_v3=False)
    with pytest.raises(RuntimeError, match="reserved R7 qualification"):
        validate_r7_dev_seeds([14481])


def test_schmitt_catches_smooth_ramp_and_preserves_nostim_and_equivariance() -> None:
    # Smooth ramp that rises past 0.40 with per-step dy < 0.32 (missed by diff, caught by schmitt)
    tr = np.full((60, 4), 4.0, dtype=np.float64)
    tr[10, 0] = 16.0
    tr[11, 0] = 16.0
    tr[12, 0] = 16.0
    tr[13, 0] = 18.0
    tr[14, 0] = 18.0
    st_diff = DMSState.zeros(DMSParams(onset_mode="diff"))
    st_sch = DMSState.zeros(DMS_V2_PARAMS)
    u_diff = []
    u_sch = []
    for t in range(60):
        _, _, _, ud = dms_step(st_diff, tr[t], params=DMSParams(onset_mode="diff"))
        _, _, _, us = dms_step(st_sch, tr[t], params=DMS_V2_PARAMS)
        u_diff.append(float(np.sum(ud)))
        u_sch.append(float(np.sum(us)))
    assert sum(u_diff) == 0.0
    assert sum(u_sch) == 1.0
    assert st_sch.m_wm[0] > 0.70

    # NoStim exact zero fixed point under schmitt
    ns = np.full((120, 4), 4.0, dtype=np.float64)
    st_ns = DMSState.zeros(DMS_V2_PARAMS)
    for t in range(120):
        m, dm, dn, u = dms_step(st_ns, ns[t], params=DMS_V2_PARAMS)
        assert np.all(m == 0.0) and dm == 0.0 and dn == 0.0 and np.all(u == 0.0)

    # Channel permutation equivariance under schmitt
    perm = [2, 0, 3, 1]
    tr_p = tr[:, perm]
    st_a = DMSState.zeros(DMS_V2_PARAMS)
    st_b = DMSState.zeros(DMS_V2_PARAMS)
    for t in range(60):
        ma, dma, dna, _ = dms_step(st_a, tr[t], params=DMS_V2_PARAMS)
        mb, dmb, dnb, _ = dms_step(st_b, tr_p[t], params=DMS_V2_PARAMS)
        np.testing.assert_allclose(mb, ma[perm], atol=1e-12)
        np.testing.assert_allclose(dmb, dma, atol=1e-12)
        np.testing.assert_allclose(dnb, dna, atol=1e-12)


def test_dwell_schmitt_rejects_1step_spike_and_catches_sustained_ramp() -> None:
    # 1-step transient spike crossing y_hi must be rejected by dwell_steps=2
    spk = np.full((50, 4), 4.0, dtype=np.float64)
    spk[10, 1] = 28.0
    st_spk = DMSState.zeros(DMS_V3_PARAMS)
    u_spk = 0.0
    for t in range(50):
        _, _, _, u = dms_step(st_spk, spk[t], params=DMS_V3_PARAMS)
        u_spk += float(np.sum(u))
    assert u_spk == 0.0
    assert np.all(st_spk.m_wm == 0.0)

    # Sustained smooth ramp matching real V1(M) evoked amplitude latches exactly once
    tr = np.full((60, 4), 4.0, dtype=np.float64)
    tr[10:15, 0] = [20.0, 22.0, 24.0, 26.0, 26.0]
    st_v3 = DMSState.zeros(DMS_V3_PARAMS)
    u_v3 = 0.0
    for t in range(60):
        _, _, _, u = dms_step(st_v3, tr[t], params=DMS_V3_PARAMS)
        u_v3 += float(np.sum(u))
    assert u_v3 == 1.0
    assert st_v3.m_wm[0] > 0.70

    # NoStim exact zero fixed point & channel permutation equivariance under V3
    ns = np.full((100, 4), 4.0, dtype=np.float64)
    st_ns = DMSState.zeros(DMS_V3_PARAMS)
    for t in range(100):
        m, dm, dn, u = dms_step(st_ns, ns[t], params=DMS_V3_PARAMS)
        assert np.all(m == 0.0) and dm == 0.0 and dn == 0.0 and np.all(u == 0.0)

    perm = [3, 1, 0, 2]
    tr_p = tr[:, perm]
    sa = DMSState.zeros(DMS_V3_PARAMS)
    sb = DMSState.zeros(DMS_V3_PARAMS)
    for t in range(60):
        ma, dma, dna, _ = dms_step(sa, tr[t], params=DMS_V3_PARAMS)
        mb, dmb, dnb, _ = dms_step(sb, tr_p[t], params=DMS_V3_PARAMS)
        np.testing.assert_allclose(mb, ma[perm], atol=1e-12)
        np.testing.assert_allclose(dmb, dma, atol=1e-12)
        np.testing.assert_allclose(dnb, dna, atol=1e-12)
