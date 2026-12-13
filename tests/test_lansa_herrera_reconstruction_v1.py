"""Strictly read-only tests for G-LANSA Phase 1 Herrera-aligned reconstruction."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results/lansa_divergence/lansa_herrera_reconstruction_v1.json"


def _load() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_lansa_herrera_coverage_and_ephaptic() -> None:
    d = _load()
    assert d["schema_version"] == "lansa_herrera_reconstruction_v1"
    assert d["n_total_canonical"] == 1350

    m1 = d["module1_spont_vs_gratings_and_lgn"]
    assert m1["spontaneous"]["all_finite"] is True
    assert m1["spontaneous"]["C_eph_max_abs"] > 0.0
    for dk, dv in m1["drifting_gratings"].items():
        assert dv["all_finite"] is True, dk
        assert dv["C_eph_max_abs"] > 0.0, dk
        assert dv["lgn_gamma_peak_ratio"] < 3.0, dk

    m2 = d["module2_contrast_and_tf_sweeps"]
    assert set(m2["contrast_sweep"].keys()) == {"c_0.05", "c_0.2", "c_0.8"}
    assert set(m2["tf_sweep"].keys()) == {"tf_2", "tf_8", "tf_15"}

    m3 = d["module3_inhibitory_silencing"]
    assert set(m3.keys()) == {"silence_PV", "silence_SST", "silence_VIP"}
    for k, v in m3.items():
        assert v["all_finite"] is True, k

    m4 = d["module4_l4_isolation_and_silencing"]
    assert m4["l4_isolated_M"]["all_finite"] is True
    assert m4["l4_silenced_M"]["all_finite"] is True

    m5 = d["module5_kinetic_swap_and_ephaptic_sweep"]
    assert m5["l4_pv_sst_tau_swap"]["all_finite"] is True
    assert m5["ephaptic_sweep"]["alpha_0"]["C_eph_max_abs"] == 0.0
    assert m5["ephaptic_sweep"]["alpha_1"]["C_eph_max_abs"] > 0.0
    assert m5["ephaptic_sweep"]["alpha_20"]["C_eph_max_abs"] > 0.0

    m6 = d["module6_finite_size_scaling"]
    assert m6["N2700_deg0"]["all_finite"] is True
    assert math.isfinite(float(m6["N2700_deg0"]["mean_e_pairwise_sync_10ms"]))
