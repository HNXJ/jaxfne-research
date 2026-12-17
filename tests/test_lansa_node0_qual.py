"""Unit tests for Node 0 pre-execution qualification (Q1-Q5) and jaxfne.fields reuse."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import jaxfne.fields.hagen2016_cells as hc  # noqa: E402
import lansa_node0_qual as n0q  # noqa: E402


def test_q1_rall_continuous_cable_convergence() -> None:
    res = n0q.q1_rall_convergence_oracle()
    assert res["ok"] is True
    assert res["monotone_convergence"] is True
    assert res["max_kirchhoff_err"] < 1e-12
    assert res["relative_lfp_errors_by_n_comp"]["31"] < 2e-3


def test_q2_jaxfne_expm_equivalence() -> None:
    res = n0q.q2_jaxfne_expm_equivalence()
    assert res["ok"] is True
    assert res["rel_frobenius_err_1_to_150hz"] < 1e-4
    assert res["max_kirchhoff_err"] < 1e-12


def test_q3_hagen_discretization_and_conservation() -> None:
    res = n0q.q3_hagen_discretization_convergence()
    assert res["ok"] is True
    assert res["merge2_below_merge4_and_8"] is True
    assert res["max_kirchhoff_err"] < 1e-12
    assert res["max_merge2_rel_err_vs_merge1"] < 0.08


def test_q4_reference_operators_and_burst_parseval() -> None:
    res = n0q.q4_reference_cross_and_burst_checks()
    assert res["ok"] is True
    assert res["ocma_burst_parseval_rel_err"] < 1e-12
    assert res["reference_operators"]["unipolar"]["n_channels"] == 21
    assert res["reference_operators"]["bipolar"]["n_channels"] == 20
    assert res["reference_operators"]["csd_1d"]["n_channels"] == 21


def test_sigma_z_with_pia_csf_wm_images_matches_explicitly_shifted_cell() -> None:
    cell = hc.hagen2016_cell("L5E", n0q.TARGET_BOUNDS_HAGEN_1750, merge=4)
    w = n0q._hagen_synapse_weights(cell, "L5E", "GABA_PV")
    freqs = np.array([20.0, 80.0], dtype=np.float64)
    K_gauss, kerr = n0q.build_hagen_transfer_kernel(
        cell,
        w,
        n0q.Z_CONTACTS_BELOW_PIA_UM,
        freqs,
        radius_um=133.5,
        sigma_z_um=75.0,
        boundary_mode="pia_csf_wm_images",
        **n0q.PASSIVE_CANON,
    )
    assert kerr < 1e-12
    x_gh, w_gh = np.polynomial.hermite.hermgauss(11)
    dz_nodes = np.sqrt(2.0) * 75.0 * x_gh
    soma_z = float(cell.mid[0])
    keep = (soma_z + dz_nodes >= 0.0) & (soma_z + dz_nodes <= n0q.T_UM)
    dz_nodes = dz_nodes[keep]
    weights = w_gh[keep] / np.sum(w_gh[keep])
    K_ref = np.zeros_like(K_gauss)
    for dz, wt in zip(dz_nodes, weights):
        shifted = n0q.klfp.CableCell(cell.z0 + dz, cell.z1 + dz, cell.diam, cell.parent, cell.area_factor)
        K_s, _ = n0q.build_hagen_transfer_kernel(
            shifted,
            w,
            n0q.Z_CONTACTS_BELOW_PIA_UM,
            freqs,
            radius_um=133.5,
            sigma_z_um=0.0,
            boundary_mode="pia_csf_wm_images",
            **n0q.PASSIVE_CANON,
        )
        K_ref += wt * K_s
    assert np.max(np.abs(K_gauss - K_ref)) < 1e-12


def test_q5_and_qual_summary_receipt_exists_and_all_ok() -> None:
    res = n0q.q5_provenance_and_cost_benchmark()
    assert res["ok"] is True
    assert res["n_self_contained_archives_verified"] == 68
    assert n0q.OUT_JSON.is_file(), f"Missing {n0q.OUT_JSON}"
    data = json.loads(n0q.OUT_JSON.read_text(encoding="utf-8"))
    assert data["all_ok"] is True
    assert data["q5_provenance_and_cost"]["n_self_contained_archives_verified"] == 68
