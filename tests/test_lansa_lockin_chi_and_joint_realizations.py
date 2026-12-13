"""Strictly read-only tests for LANSA lock-in shunting audit & chi-guided joint realizations."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results/lansa_divergence/lockin_chi_shunting_and_joint_realizations_v1.json"


def _load() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_lansa_lockin_shunting_audit() -> None:
    d = _load()
    assert d["schema_version"] == "lansa_lockin_chi_shunting_and_joint_realizations_v1"
    p1 = d["part1_lockin_shunting_audit"]
    assert set(p1.keys()) == {"MS0_baseline", "MS4_combined_mode_selective"}
    for cname, row in p1.items():
        assert row["lockin_snr_20Hz"] > 3.0, f"{cname} low 20Hz SNR"
        assert row["lockin_snr_60Hz"] > 3.0, f"{cname} low 60Hz SNR"
        for k in ("pred_dc_20Hz", "pred_shunt_20Hz", "pred_dc_60Hz", "pred_shunt_60Hz"):
            assert math.isfinite(float(row[k]["full_rel_frob"]))
            assert math.isfinite(float(row[k]["diag_rel_frob"]))


def test_lansa_joint_realizations_j0_to_j3() -> None:
    d = _load()
    p2 = d["part2_chi_guided_joint_realizations"]
    expected = (
        "J0_MS4_baseline",
        "J1_chi_balanced_op",
        "J2_laminar_EI_decoupled_rec",
        "J3_chi_guided_sparse_pathway",
    )
    assert tuple(p2.keys()) == expected
    for jname in expected:
        row = p2[jname]
        assert len(row["seed_rows"]) == 3
        for sr in row["seed_rows"]:
            assert sr["all_finite"] is True
            assert math.isfinite(float(sr["V1_r_ab"]))
            assert math.isfinite(float(sr["V1_r_gm40"]))
            assert math.isfinite(float(sr["rate_r_ab"]))
            assert math.isfinite(float(sr["rate_r_gm40"]))
