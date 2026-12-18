"""Unit tests for SCZ-M3b 2x2 PV Density x Synaptic Efficacy factorial."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_scz_m3b_density_factorial as mod  # noqa: E402


def _dummy_spec() -> dict:
    pops = ["S_E", "S_PV", "S_SST", "S_VIP", "M_E", "M_PV", "M_SST", "M_VIP", "D_E", "D_PV", "D_SST", "D_VIP"]
    slices = {p: slice(i * 4, (i + 1) * 4) for i, p in enumerate(pops)}
    pre = np.array([4, 5, 6, 7, 0], dtype=np.int32)
    post = np.array([0, 4, 0, 5, 6], dtype=np.int32)
    w = np.ones(pre.size, dtype=np.float64) * 2.0
    return {"pop_slices": slices, "edge_pre": pre, "edge_post": post, "edge_weight_nS": w}


def test_build_m3b_arm_specs() -> None:
    base = _dummy_spec()
    sp0, _ = mod.build_m3b_arm_spec(base, "D1_G1_Healthy")
    assert np.allclose(sp0["edge_weight_nS"], 2.0)

    sp1, _ = mod.build_m3b_arm_spec(base, "D1_G05_EfficacyLoss")
    assert np.allclose(sp1["edge_weight_nS"][:4], 1.0)
    assert sp1["edge_weight_nS"][4] == 2.0

    # Uncomp loss: dead (6,7) zeroed, alive (4,5) unchanged (2.0), slice shrunk
    spu, mu = mod.build_m3b_arm_spec(base, "D05_G1_UncompLoss")
    assert mu["n_alive_s_pv"] == 2 and spu["pop_slices"]["S_PV"] == slice(4, 6)
    assert np.allclose(spu["edge_weight_nS"][:2], 2.0)
    assert np.allclose(spu["edge_weight_nS"][2:], 0.0)

    # Comp loss: dead (6,7) zeroed, alive (4,5) doubled (4.0), slice shrunk
    spc, mc = mod.build_m3b_arm_spec(base, "D05_G2_CompLoss")
    assert mc["n_alive_s_pv"] == 2 and spc["pop_slices"]["S_PV"] == slice(4, 6)
    assert np.allclose(spc["edge_weight_nS"][:2], 4.0)
    assert np.allclose(spc["edge_weight_nS"][2:], 0.0)


def test_scz_m3b_receipt_if_present() -> None:
    p = ROOT / "results" / "lansa_scz" / "scz_m3b_density_factorial_v1.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    assert data["schema_version"] == "scz_m3b_density_factorial_v1"
    assert data["m1_m4_parity_max_abs_err"] < 1e-4
    assert data["frozen_decision_verdict"] in {
        "MEAN_CONDUCTANCE_DOMINANT_WITH_DENSITY_SIGNATURE",
        "MEAN_CONDUCTANCE_ONLY",
        "DENSITY_LOSS_IRREVERSIBLE",
        "NULL_OR_INCONCLUSIVE",
    }
