"""Unit tests for SCZ-M1..M4 mechanistic discrimination script and receipt."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_scz_m1_m4_discrimination as mod  # noqa: E402


def _dummy_spec() -> dict:
    # 12 tiny populations, 4 neurons each (48 total)
    pops = ["S_E", "S_PV", "S_SST", "S_VIP", "M_E", "M_PV", "M_SST", "M_VIP", "D_E", "D_PV", "D_SST", "D_VIP"]
    slices = {p: slice(i * 4, (i + 1) * 4) for i, p in enumerate(pops)}
    pre = np.array([0, 4, 5, 6, 7, 8, 16, 32], dtype=np.int32)
    post = np.array([4, 0, 4, 0, 5, 0, 5, 6], dtype=np.int32)
    w = np.ones(pre.size, dtype=np.float64) * 2.0
    return {"pop_slices": slices, "edge_pre": pre, "edge_post": post, "edge_weight_nS": w}


def test_build_scz_arm_specs_exact_perturbations() -> None:
    base = _dummy_spec()
    sp0, _ = mod.build_scz_arm_spec(base, "M0_Healthy")
    assert np.allclose(sp0["edge_weight_nS"], 2.0)

    # M1: S_PV (4..8) -> S_E (0..4) or S_PV (4..8) halved
    sp1, m1 = mod.build_scz_arm_spec(base, "M1_PV_Output_Loss")
    assert m1["n_edges_modified"] == 4
    assert np.allclose(sp1["edge_weight_nS"][1:5], 1.0)
    assert sp1["edge_weight_nS"][0] == 2.0

    # M2: {S_E, M_E, D_E} -> S_PV halved
    sp2, m2 = mod.build_scz_arm_spec(base, "M2_NMDAR_on_PV")
    assert m2["n_edges_modified"] == 3
    assert np.allclose(sp2["edge_weight_nS"][[0, 6, 7]], 1.0)

    # M3: dead half (6, 7) zeroed, alive half (4, 5) doubled, S_PV slice shrunk to alive
    sp3, m3 = mod.build_scz_arm_spec(base, "M3_PV_Density_Loss")
    assert m3["n_alive_s_pv"] == 2 and m3["n_silenced_s_pv"] == 2
    assert sp3["pop_slices"]["S_PV"] == slice(4, 6)
    assert np.allclose(sp3["edge_weight_nS"][[1, 2]], 4.0)
    assert np.allclose(sp3["edge_weight_nS"][[3, 4, 7]], 0.0)

    # M4: S_SST (8..12) -> S_E (0..4) halved
    sp4, m4 = mod.build_scz_arm_spec(base, "M4_SST_Disinhibition")
    assert m4["n_edges_modified"] == 1
    assert sp4["edge_weight_nS"][5] == 1.0


def test_scz_m1_m4_receipt_if_present() -> None:
    p = ROOT / "results" / "lansa_scz" / "scz_m1_m4_discrimination_v1.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    assert data["schema_version"] == "scz_m1_m4_discrimination_v1"
    assert set(data["summary"].keys()) == set(mod.ARMS)
    assert data["verdict"] in {"DISCRIMINATED_4WAY", "PARTIAL_DISCRIMINATION", "NULL_OR_INCONCLUSIVE"}
