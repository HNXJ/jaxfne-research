"""Invariant and receipt verification tests for Fixation-OGLO Stage 5 & GLO WX-Corresp v1."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.fixation_boat.glo_wx_corresp_v1 import (
    WX_EXT_DEV_8,
    validate_wx_ext_dev_seeds,
)
from jomission.fixation_oglo.oglo_5area import OGLO5_CONF_SEEDS_8, OGLO5_DEV_SEEDS_8
from jomission.fixation_oglo.oglo_5area_stage5 import (
    STAGE5_FF_FEF_PFC,
    STAGE5_ON_TH,
    STAGE5_REFR_FRAC,
)

ROOT = Path(__file__).resolve().parents[1]
DIAG_JSON = ROOT / "results" / "fixation_oglo" / "fixation_oglo_5area_stage4_ioi_diag_v1.json"
S5_JSON = ROOT / "results" / "fixation_oglo" / "fixation_oglo_5area_stage5_v1.json"


def test_wx_ext_seed_guard_enforces_disjointness() -> None:
    validate_wx_ext_dev_seeds(WX_EXT_DEV_8)
    assert len(WX_EXT_DEV_8) == 8
    assert min(WX_EXT_DEV_8) == 2050 and max(WX_EXT_DEV_8) == 2057
    for bad in (2018, 2026, 2027, 2034, 2035, 2042, 3018, 3027, 3034, 4018, 4027, 4034):
        with pytest.raises(RuntimeError, match="forbidden"):
            validate_wx_ext_dev_seeds([bad])


def test_stage5_constants_and_diag_receipt() -> None:
    assert STAGE5_ON_TH == 0.80
    assert STAGE5_REFR_FRAC == 0.55
    assert STAGE5_FF_FEF_PFC == 2.35

    diag = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    assert diag["empirical_omission_data_accessed"] is False
    assert diag["seed_2026_executed"] is False
    assert diag["oglo5_dev_seeds_8"] == OGLO5_DEV_SEEDS_8
    assert diag["oglo5_conf_seeds_8_locked"] == OGLO5_CONF_SEEDS_8
    for arm_name, d in diag["arms"].items():
        assert d["accepted_ioi_summary"]["frac_short_lt_85pct_soa"] > 0.20, arm_name
        assert d["t_hat_rel_bias"] < -0.09, arm_name
    a2_drv = diag["arms"]["A5_S3_A2_SchmittIOI_Sin_SOA1000"]["p4_pfc_excitatory_drive_mean_per_neuron"]
    total_drv = sum(a2_drv.values())
    assert a2_drv["ff_pfc_mean"] / total_drv > 0.85


def test_stage5_receipt_invariants_and_targets() -> None:
    r = json.loads(S5_JSON.read_text(encoding="utf-8"))
    assert r["empirical_omission_data_accessed"] is False
    assert r["seed_2026_executed"] is False
    assert r["use_is_stim_flag"] is False
    assert r["v4_direct_bypass"] == 0.0
    assert r["zero_u_ab_oracle_in_pfc"] is True
    assert r["k_v"] == 0.0
    assert r["oglo5_dev_seeds_8"] == OGLO5_DEV_SEEDS_8
    assert r["oglo5_conf_seeds_8_locked"] == OGLO5_CONF_SEEDS_8
    assert r["primary_family_size_m"] == 4

    t = r["stage5_repair_targets"]
    assert t["all_arms_admissible"] is True
    assert t["all_adaptive_abs_rel_bias_lt_0p03"] is True
    assert t["all_adaptive_short_ioi_lt_0p05"] is True
    # Preserved verbatim: A2 hit 19.12 Hz vs < 19.0 Hz target
    assert t["a2_p4_pfc_e_lt_19_0_hz"] is False

    for k in ("A5_S5_A2_CalSchmitt_SOA1000", "A5_S5_A3_CalSchmitt_SOA1200", "A5_S5_A4_CalSchmitt_SOA1500"):
        arm = r["spiking_arms"][k]
        assert abs(arm["t_hat_rel_bias"]) < 0.005, k
        assert arm["short_ioi_frac_lt_85pct_soa"] < 0.005, k
        assert arm["admissibility"]["all_pass"] is True, k

    for k, p_holm in r["primary_holm_p_sf"].items():
        assert p_holm < 0.05, (k, p_holm)


def test_wx_corresp_v1_receipt_invariants() -> None:
    wx_path = ROOT / "results" / "fixation_boat" / "fixation_glo_wx_corresp_v1.json"
    r = json.loads(wx_path.read_text(encoding="utf-8"))
    assert r["schema"] == "fixation_glo_wx_corresp_v1"
    assert r["frozen_reference_sha"] == "2f8b1ac9"
    assert r["wx_ext_dev_seeds_8"] == WX_EXT_DEV_8
    assert r["zero_omissions_verified"] is True
    assert r["empirical_omission_data_accessed"] is False

    # Preserved verbatim: C0 passes, C1 fails PFC_tgt_dP4 < 30 Hz, C2 passes all guardrails
    assert r["arms"]["WX_C0_Frozen_B8A_Ref"]["guardrails"]["all_pass"] is True
    assert r["arms"]["WX_C1_V1_MS_Gain_Matched"]["guardrails"]["PFC_tgt_dP4_lt_30_hz"] is False
    assert r["arms"]["WX_C1_V1_MS_Gain_Matched"]["guardrails"]["all_pass"] is False
    assert r["arms"]["WX_C2_V1_SS_Recurrent"]["guardrails"]["all_pass"] is True

    # Both paired m=2 contrasts clear exact Holm floor 2/128 = 0.015625
    assert r["primary_holm_p_sf"]["c1_minus_c0_V1_S_minus_M"] == pytest.approx(0.015625)
    assert r["primary_holm_p_sf"]["c2_minus_c0_V1_S_minus_M"] == pytest.approx(0.015625)
    assert r["primary_contrasts_m2"]["c1_minus_c0_V1_S_minus_M"]["n_seeds_above_null"] == 8
    assert r["primary_contrasts_m2"]["c2_minus_c0_V1_S_minus_M"]["n_seeds_above_null"] == 8


def test_fixation_oglo_blind_manuscript_integrity() -> None:
    import re

    ms_dir = ROOT / "paper" / "jomission_fixation_oglo"
    pdf_path = ms_dir / "main.pdf"
    assert pdf_path.exists() and pdf_path.stat().st_size > 100_000

    tex = (ms_dir / "main.tex").read_text(encoding="utf-8")
    assert r"\author{}" in tex
    assert r"\date{}" in tex
    for token in ("0.05469", "-0.547", "19.119", "0.05001", "empirical\\_omission\\_data\\_accessed", "phenomenological"):
        assert token in tex, f"Missing disclosure token: {token}"

    for fig_name in (
        "fig_oglo_1_paradox_and_mechanisms.png",
        "fig_oglo_2_3area_blind_confirm.png",
        "fig_oglo_3_5area_ioi_bias_and_repair.png",
        "fig_oglo_4_5area_stage5_contrasts_and_limits.png",
    ):
        fp = ms_dir / "figures" / fig_name
        assert fp.exists() and fp.stat().st_size > 50_000, fig_name
        assert fig_name in tex

    bib_text = (ms_dir / "refs.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
    cited_groups = re.findall(r"\\cite\w*\{([^}]+)\}", tex)
    cited_keys = {k.strip() for grp in cited_groups for k in grp.split(",")}
    assert cited_keys == bib_keys, f"uncited={bib_keys - cited_keys}, undefined={cited_keys - bib_keys}"
