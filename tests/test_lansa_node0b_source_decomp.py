#!/usr/bin/env python3
"""Synthetic & control tests (C1-C4) for Node 0b Source-Resolved Spectral Decomposition."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import lansa_node0b_source_decomp as n0b  # noqa: E402
import lansa_node0_replay as n0r  # noqa: E402


def test_c2_c3_kernels_syn_ret_and_common_mode_null():
    kernels, meta = n0b.build_node0b_kernels()
    assert meta["max_kirchhoff_err"] < 1e-12
    assert meta["max_syn_ret_split_rel_err"] < 1e-12
    assert meta["pia0_contact0_max_abs"] < 1e-15
    cm_errs = n0b.verify_common_mode_nulls(kernels)
    assert all(v < 1e-12 for v in cm_errs.values())


def test_c1_6block_and_within_module_partition_exact():
    kernels, _ = n0b.build_node0b_kernels()
    rng = np.random.default_rng(31)
    A = rng.standard_normal((6, 150, 9, 9)) + 1j * rng.standard_normal((6, 150, 9, 9))
    S = np.einsum("wfui,wfvi->wfuv", A, A.conj())
    S_mean = S.mean(axis=0)
    blocks, within, err_6 = n0b.partition_6block_and_within(S_mean, kernels["primary"])
    assert err_6 < 1e-12
    assert set(blocks.keys()) == set(n0b.BLOCK_NAMES_6)
    assert len(within) == 18


def test_c4_synthetic_factor_isolation_positive_controls():
    rng = np.random.default_rng(99)
    A = rng.standard_normal((6, 150, 9, 9)) + 1j * rng.standard_normal((6, 150, 9, 9))
    S = np.einsum("wfui,wfvi->wfuv", A, A.conj())
    # Give module S 10x larger amplitude than D
    S[:, :, 0:3, :] *= 10.0
    S[:, :, :, 0:3] *= 10.0

    S_eq = n0b.transform_S_counterfactual(S, "F1_equal_broadband_amp")
    Sm = S_eq.mean(axis=0)
    tr_s = float(np.sum(np.trace(Sm[:, 0:3, 0:3], axis1=1, axis2=2).real))
    tr_m = float(np.sum(np.trace(Sm[:, 3:6, 3:6], axis1=1, axis2=2).real))
    tr_d = float(np.sum(np.trace(Sm[:, 6:9, 6:9], axis1=1, axis2=2).real))
    assert np.isclose(tr_s, tr_m, rtol=1e-12) and np.isclose(tr_s, tr_d, rtol=1e-12)

    S_flat = n0b.transform_S_counterfactual(S, "F2_flat_spectral_shape")
    Sm_f = S_flat.mean(axis=0)
    # Diagonal entries should now be constant across frequency
    assert np.allclose(Sm_f[:, 0, 0].real, Sm_f[0, 0, 0].real, rtol=1e-12)

    S_ni = n0b.transform_S_counterfactual(S, "F5_no_inter")
    assert np.max(np.abs(S_ni[:, :, 0:3, 3:9])) == 0.0


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
def test_proc_vmhwm_reader():
    vmhwm_mb = n0b.read_proc_vmhwm_mb()
    assert 0.0 < vmhwm_mb < 1000.0


def test_node0b_summary_receipts():
    import json

    summary_path = ROOT / "results" / "lansa_nulls" / "node0b_source_decomp" / "summary.json"
    assert summary_path.is_file()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["all_ok"] is True
    ctrl = data["controls_and_provenance"]
    assert ctrl["n_primary_archives"] == 68
    assert ctrl["n_primary_distinct_sha256"] == 65
    assert ctrl["n_o38s_distinct_archives"] == 45
    assert ctrl["c1_max_6block_err"] < 1e-12
    assert ctrl["c2_max_kirchhoff_err"] < 1e-12
    assert ctrl["c2_max_syn_ret_split_rel_err"] < 1e-12
    assert ctrl["c3_pia0_contact0_max_abs"] < 1e-15
    assert all(v < 1e-12 for v in ctrl["c3_common_mode_errs"].values())
    assert ctrl["c5_max_node0_parity_err"] < 1e-12
    assert 0.0 < ctrl["peak_rss_vmhwm_mb"] < 1000.0

    fig_dir = ROOT / "results" / "lansa_nulls" / "node0b_source_decomp" / "figures"
    for fname in (
        "fig1_node0b_source_power_budget.png",
        "fig2_node0b_five_factor_isolation.png",
        "fig3_node0b_empirical_reference_verification.png",
    ):
        assert (fig_dir / fname).is_file()
