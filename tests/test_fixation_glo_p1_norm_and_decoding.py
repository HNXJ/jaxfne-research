"""Tests for Fixation-GLO P1: RF normalization (raw/global/local) x held-out trial decoding."""
from __future__ import annotations

import json
import math
import pathlib

import pytest

from jomission.fixation_boat.glo_hierarchy_audit import guard_seed

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p1_norm_and_decoding_v1.json"


def test_p1_seed_2026_locked() -> None:
    with pytest.raises(RuntimeError, match="Seed 2026"):
        guard_seed(2026)


def test_p1_norm_and_decoding_receipt() -> None:
    assert OUT_JSON.exists(), "fixation_glo_p1_norm_and_decoding_v1.json missing"
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "fixation_glo_p1_norm_and_decoding_v1"
    assert d["seeds"] == [2018, 2019, 2020, 2021]
    assert 2026 not in d["seeds"]
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0
    assert d["zero_u_ab_oracle_in_pfc"] is True
    assert d["zero_per_dt_retuning"] is True
    assert d["p2_multiscale_executed"] is False

    # Exact preservation of raw(sigma=0.040) == global(sigma=0.040) baseline
    r040 = d["grid"]["raw"]["sigma_0.040"]["jitter_0ms"]
    g040 = d["grid"]["global"]["sigma_0.040"]["jitter_0ms"]
    assert math.isclose(r040["p3_PFC_E_AAAA_M1_minus_M2_hz"]["mean"], 2.89, abs_tol=0.1)
    assert r040["PFC"]["AAAA_p4_minus_p3_GO_hz"]["mean"] < 0.0
    assert r040["PFC"]["AAAB_p4_minus_p3_GO_hz"]["mean"] > 3.5
    assert math.isclose(
        r040["PFC"]["AAAA_p4_minus_p3_GO_hz"]["mean"],
        g040["PFC"]["AAAA_p4_minus_p3_GO_hz"]["mean"],
        abs_tol=1e-4,
    )

    # All 24 cells have finite drive audit, rates, and held-out trial decoding in [0, 1]
    for nm in ("raw", "global", "local"):
        for sk in ("sigma_0.015", "sigma_0.025", "sigma_0.040", "sigma_0.080"):
            for jk in ("jitter_0ms", "jitter_80ms"):
                cell = d["grid"][nm][sk][jk]
                da = cell["drive_audit_p4"]
                for k in ("sum_h_pre", "l2_h_pre", "pred_raw_chA", "pred_raw_chB", "pred_clipped_chA", "pred_clipped_chB", "W_p_mean_abs"):
                    assert math.isfinite(da[k]), (nm, sk, jk, k)
                for pop in ("h_pre_24", "PFC_E_72"):
                    for mk in ("pos4_acc_2fold", "p3_p4_confusion_2fold", "aaaa_p3_vs_p4_acc_2fold"):
                        v = cell["heldout_trial_decoding"][pop][mk]["mean"]
                        assert 0.0 <= v <= 1.0, (nm, sk, jk, pop, mk, v)

    # Local normalization stabilizes W_p_mean_abs and yields positive AAAA & AAAB GO at 0ms across all widths
    for sk in ("sigma_0.015", "sigma_0.025", "sigma_0.040", "sigma_0.080"):
        loc0 = d["grid"]["local"][sk]["jitter_0ms"]
        assert loc0["PFC"]["AAAA_p4_minus_p3_GO_hz"]["mean"] > 0.0
        assert loc0["PFC"]["AAAB_p4_minus_p3_GO_hz"]["mean"] > 4.0
