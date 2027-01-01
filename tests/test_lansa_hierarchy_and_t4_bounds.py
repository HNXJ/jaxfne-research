"""Unit tests for LANSA multi-area hierarchy KKT audit and 3-comp H_CL1_T4 bounds."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.anatomy.lansa_hierarchy_and_t4_bounds import (  # noqa: E402
    audit_hierarchy_cone_bounds,
    derive_t4_three_comp_design_bounds,
)


def test_hierarchy_cone_audit_and_t4_design_bounds() -> None:
    hier = audit_hierarchy_cone_bounds()
    assert hier["n_targets"] == 12
    assert abs(hier["per_area"]["PROTO"]["global_max_r_ab_kkt"] - 0.22825357) < 1e-6
    for area_rec in hier["per_area"].values():
        assert -1.0 <= area_rec["global_max_r_ab_kkt"] <= 1.0
        assert -1.0 <= area_rec["global_max_r_ab_signed"] <= 1.0

    t4 = derive_t4_three_comp_design_bounds()
    assert t4["max_kirchhoff_residual_pA"] < 1e-12
    assert math.isclose(t4["omega_C_d_20Hz_nS"], 2.0 * math.pi * 20.0 * 0.1, rel_tol=1e-12)
    assert math.isclose(t4["omega_C_d_80Hz_nS"], 2.0 * math.pi * 80.0 * 0.1, rel_tol=1e-12)
    assert t4["min_dipole_length_mm_for_r060_and_zpk025"] > 0.0

    res_path = ROOT / "results/anatomy/lansa_hierarchy_and_t4_bounds.json"
    assert res_path.is_file()
    saved = json.loads(res_path.read_text(encoding="utf-8"))
    assert saved["zero_spiking_simulations"] is True
