#!/usr/bin/env python3
"""Regression & planted-defect tests for passive Rall cable plausibility, FIR dissection, and 21 frozen PDFs."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.laminar import apical_cable_plausibility as acp  # noqa: E402
from scripts import verify_lansa_v2_9 as v29  # noqa: E402

FROZEN_21_PDFS = {
    **v29.FROZEN_SHA256,
    "paper/_archive/jomission_lansa_v2_9/main.pdf": "01df46f0cf1cd897031c0ce80ee71a66caf81460e9ceebf91afef0fe17a73a9a",
    "paper/_archive/jomission_lansa_v2_9/supplement.pdf": "3ca0919efccae144dacd4a544a12fd0499e86016524c268f164d73d7cc23e9e3",
}


def test_rall_cable_matches_analytical_greens_function() -> None:
    freqs = np.array([1.0, 20.0, 70.0, 150.0], dtype=np.float64)
    sol = acp.solve_finite_rall_cable_return(
        length_mm=0.80,
        diam_um=3.5,
        rm_kohm_cm2=20.0,
        ra_ohm_cm=150.0,
        cm_uf_cm2=1.0,
        freqs_hz=freqs,
        x_syn_frac=0.25,
        soma_diam_um=0.0,
        n_seg=80,
    )
    V_ana = acp.rall_analytical_voltage_profile(
        x_mm=sol["x_mm"],
        length_mm=0.80,
        x_syn_mm=sol["x_syn_mm"],
        diam_um=3.5,
        rm_kohm_cm2=20.0,
        ra_ohm_cm=150.0,
        cm_uf_cm2=1.0,
        freqs_hz=freqs,
    )
    rel_err = float(np.max(np.abs(sol["V_xf"] - V_ana)) / np.max(np.abs(V_ana)))
    assert rel_err < 1e-3, f"Discrete vs analytical Rall cable rel_err={rel_err:.3e}"
    assert sol["kirchhoff_err"] < 1e-13


def test_kirchhoff_conservation_and_planted_defect() -> None:
    freqs = np.array([1.0, 20.0, 70.0, 150.0], dtype=np.float64)
    for x_frac in (0.0, 0.15, 0.85):
        for soma_d in (0.0, 22.0):
            sol = acp.solve_finite_rall_cable_return(
                length_mm=0.80,
                diam_um=3.5,
                rm_kohm_cm2=20.0,
                ra_ohm_cm=150.0,
                cm_uf_cm2=1.0,
                freqs_hz=freqs,
                x_syn_frac=x_frac,
                soma_diam_um=soma_d,
                n_seg=40,
            )
            assert sol["kirchhoff_err"] < 1e-13

    # Planted defect: perturb one non-synaptic segment return current by 1%
    im_defective = sol["im_xf"].copy()
    im_defective[-1, :] *= 1.01
    defect_err = float(np.max(np.abs(im_defective.sum(axis=0))))
    assert defect_err > 1e-5, f"Planted Kirchhoff defect was not detected: {defect_err}"


def test_fir_synthetic_planted_identity_control() -> None:
    ctrl = acp.run_synthetic_identity_control()
    k0 = ctrl["k0_instantaneous_constituent"]
    k1 = ctrl["k1_strictly_causal"]
    assert k0["r2_test"] > 0.95
    assert k0["lag0_energy_share"] > 0.95
    assert k1["r2_test"] < 0.60
    assert k1["lag0_energy_share"] == 0.0


def test_audit_receipt_and_21_frozen_pdfs() -> None:
    receipt_path = ROOT / "results" / "lansa_divergence" / "apical_cable_plausibility_and_fir_audit.json"
    fig_path = ROOT / "results" / "lansa_divergence" / "apical_cable_plausibility_and_fir_audit.png"
    assert receipt_path.is_file(), f"Missing {receipt_path}"
    assert fig_path.is_file(), f"Missing {fig_path}"

    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert data["parity_rung0_err"] < 1e-12
    assert data["max_cable_kirchhoff_err"] < 1e-13

    fir = data["part4_fir_predictor_dissection"]["fir_24_cell_dissection"]
    assert fir["n_cells_total"] == 24
    by_tp = {(c["target"], c["predictor"]): c for c in fir["cells"]}
    assert by_tp[("base_syn_lfp_k0", "rates_plus_syn")]["regime"] == "INSTANTANEOUS_FORWARD_RECONSTRUCTION"
    assert by_tp[("elev_syn_lfp_k0", "rates_plus_syn")]["regime"] == "INSTANTANEOUS_FORWARD_RECONSTRUCTION"
    assert by_tp[("base_rws_k0", "rates_only")]["regime"] == "SPIKE_ONLY_PREDICTION"
    assert by_tp[("base_syn_lfp_k1", "rates_only")]["regime"] == "SPIKE_ONLY_PREDICTION"

    assert len(FROZEN_21_PDFS) == 21
    for rel, expected in FROZEN_21_PDFS.items():
        p = ROOT / rel
        if not p.is_file() and rel.startswith("paper/"):
            p = ROOT / rel.replace("paper/", "paper/_archive/", 1)
        assert p.is_file(), f"Missing frozen PDF: {rel}"
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        assert got == expected, f"Hash mismatch for {rel}: expected {expected}, got {got}"
