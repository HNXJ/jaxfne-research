"""Unit tests for LANSA-P17c: Discriminating Causal Ablation of PV-SST Phase Crossover."""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_lansa_p17c_causal_ablation as p17c


def _dummy_spec() -> dict:
    return {
        "pop_slices": {
            "S_E": slice(0, 10),
            "S_PV": slice(10, 20),
            "S_SST": slice(20, 30),
            "S_VIP": slice(30, 40),
        },
        "edge_pre": np.array([10, 20, 30, 30, 10, 20], dtype=np.int32),
        "edge_post": np.array([20, 10, 20, 10, 0, 0], dtype=np.int32),
        "edge_weight_nS": np.array([10.0, 2.6667, 5.0, 5.0, 10.0, 2.6667], dtype=np.float32),
        "edge_receptor": np.array([1, 2, 3, 3, 1, 2], dtype=np.int32),
        "receptor_tau_ms": (2.0, 4.0, 15.0, 8.0, 2.0, 2.0, 8.0, 2.0),
    }


def test_p17c_arm_builders_charge_and_ablation() -> None:
    sp0 = _dummy_spec()
    sp1, _ = p17c.build_p17c_arm_spec(sp0, "I1_Uniform_PV_SST_Kinetics")
    assert sp1["receptor_tau_ms"][1] == 8.0
    assert sp1["receptor_tau_ms"][2] == 8.0
    # Exact charge conservation Q = w * tau on rec 1 and rec 2
    assert float(sp1["edge_weight_nS"][0]) * 8.0 == pytest.approx(10.0 * 4.0, rel=1e-5)
    assert float(sp1["edge_weight_nS"][1]) * 8.0 == pytest.approx(2.6667 * 15.0, rel=1e-5)

    sp2, m2 = p17c.build_p17c_arm_spec(sp0, "I2_No_SST_PV_Mutual")
    assert m2["n_edges_zeroed"] == 2
    assert sp2["edge_weight_nS"][0] == 0.0 and sp2["edge_weight_nS"][1] == 0.0
    assert sp2["edge_weight_nS"][4] == 10.0  # PV->E intact

    sp3, m3 = p17c.build_p17c_arm_spec(sp0, "I3_No_VIP_Disinhib")
    assert m3["n_edges_zeroed"] == 2
    assert sp3["edge_weight_nS"][2] == 0.0 and sp3["edge_weight_nS"][3] == 0.0
    assert sp3["edge_weight_nS"][0] == 10.0  # PV->SST intact


def test_p17c_verdict_classifier() -> None:
    def _mk(c1_hi, c2_hi, c3_hi, c2_spk_lo, c1_m=0.0, c2_m=-0.2, c3_m=0.0):
        return {
            "C1_Kin_vs_Base": {"pv_sst_pair_frac_theta": {"mean": c1_m, "ci95_hi": c1_hi}},
            "C2_NoMutInh_vs_Base": {
                "pv_sst_pair_frac_theta": {"mean": c2_m, "ci95_hi": c2_hi},
                "spk_cos_PV_SST_theta": {"ci95_lo": c2_spk_lo},
            },
            "C3_NoVIP_vs_Base": {"pv_sst_pair_frac_theta": {"mean": c3_m, "ci95_hi": c3_hi}},
        }

    assert p17c.classify_p17c_verdict(_mk(0.02, -0.05, 0.03, 0.10)) == "MUTUAL_INHIBITION_CONFIRMED"
    assert p17c.classify_p17c_verdict(_mk(-0.05, 0.02, 0.03, -0.10, c1_m=-0.3, c2_m=0.0)) == "KINETICS_DOMINANT"
    assert p17c.classify_p17c_verdict(_mk(0.02, 0.02, -0.05, -0.10, c3_m=-0.3)) == "VIP_DISINHIBITION_DOMINANT"
    assert p17c.classify_p17c_verdict(_mk(-0.05, -0.05, 0.02, 0.10)) == "MULTI_MECHANISM_OR_MIXED"
    assert p17c.classify_p17c_verdict(_mk(0.02, 0.02, 0.02, -0.10)) == "NULL_OR_INCONCLUSIVE"
