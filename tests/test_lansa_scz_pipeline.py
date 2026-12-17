"""Unit tests for prospective LANSA-SCZ pipeline using synthetic fixtures (zero Mulvey data)."""
from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from jomission.lansa_scz import (
    POP_NAMES_12,
    StudyRecord,
    evaluate_pfc_scz_arms,
    fit_hierarchical_lrr,
    load_mulvey_spreadsheet,
    load_pfc_healthy_reference,
)


def test_anti_fabrication_guard_missing_mulvey_xlsx(tmp_path: pathlib.Path) -> None:
    missing = tmp_path / "media-2.xlsx"
    with pytest.raises(FileNotFoundError, match="reCAPTCHA"):
        load_mulvey_spreadsheet(missing)


def test_hierarchical_lrr_recovery_and_cohort_clustering() -> None:
    # Synthetic fixture: two records from cohort C1 (mean ratio 0.80) + one from C2 (mean ratio 0.80)
    records = [
        StudyRecord("C1", "PV", "S", hc_mean=10.0, hc_sd=1.5, hc_n=20, scz_mean=8.0, scz_sd=1.4, scz_n=20),
        StudyRecord("C1", "PV", "S", hc_mean=12.0, hc_sd=1.8, hc_n=20, scz_mean=9.6, scz_sd=1.6, scz_n=20),
        StudyRecord("C2", "PV", "S", hc_mean=15.0, hc_sd=2.0, hc_n=25, scz_mean=12.0, scz_sd=1.8, scz_n=25),
    ]
    res = fit_hierarchical_lrr(records)
    assert res["n_records"] == 3
    assert res["n_clusters"] == 2
    assert math.isclose(res["ratio"], 0.80, rel_tol=1e-6)
    assert math.isclose(res["pooled_lrr"], math.log(0.80), rel_tol=1e-6)
    assert res["se"] > 0.0
    assert res["ci95_low"] < res["pooled_lrr"] < res["ci95_high"]


def test_pfc_seven_arm_identities_and_spatial_control_conservation() -> None:
    ref = load_pfc_healthy_reference()
    d_syn = {p: 1.0 for p in POP_NAMES_12}
    d_syn["S_PV"] = 0.70  # synthetic superficial PV density reduction
    s_syn = {p: 1.0 for p in POP_NAMES_12}
    s_syn["S_PV"] = 0.65  # synthetic functional impairment
    s_syn["S_SST"] = 0.75

    res_prop = evaluate_pfc_scz_arms(d_syn, s_syn, degree_mode="proportional", ref_bundle=ref)
    res_comp = evaluate_pfc_scz_arms(d_syn, s_syn, degree_mode="compensated", ref_bundle=ref)

    arms = res_prop["arms"]
    assert set(arms.keys()) == {
        "Healthy",
        "SCZ-D",
        "SCZ-F",
        "SCZ-DF",
        "Spatial-Control",
        "Rescue-D",
        "Rescue-F",
    }

    # Spatial-Control must conserve exact total inhibitory cell count vs SCZ-D
    assert arms["Spatial-Control"]["total_inhibitory"] == arms["SCZ-D"]["total_inhibitory"]
    assert arms["Spatial-Control"]["counts"]["S_PV"] != arms["SCZ-D"]["counts"]["S_PV"]

    # Rescue identities: Rescue-D == SCZ-F, Rescue-F == SCZ-D
    assert np.allclose(arms["Rescue-D"]["P_abs"], arms["SCZ-F"]["P_abs"], rtol=1e-12, atol=1e-12)
    assert np.allclose(arms["Rescue-F"]["P_abs"], arms["SCZ-D"]["P_abs"], rtol=1e-12, atol=1e-12)

    # Healthy delta_P_vs_Healthy is identically zero
    assert np.allclose(arms["Healthy"]["delta_P_vs_Healthy"], 0.0, atol=1e-12)

    # Proportional vs compensated degree_mode must differ when S_PV density is reduced
    assert not np.allclose(
        arms["SCZ-D"]["P_abs"],
        res_comp["arms"]["SCZ-D"]["P_abs"],
        rtol=1e-6,
    )
    assert not math.isclose(
        arms["SCZ-D"]["scores"]["ds_ab"],
        res_comp["arms"]["SCZ-D"]["scores"]["ds_ab"],
        rel_tol=1e-6,
    )


def test_healthy_arm_invariant_across_degree_modes() -> None:
    """Healthy PFC baseline must be identical between proportional and compensated modes."""
    ref = load_pfc_healthy_reference()
    ones = {p: 1.0 for p in POP_NAMES_12}
    res_prop = evaluate_pfc_scz_arms(ones, ones, degree_mode="proportional", ref_bundle=ref)
    res_comp = evaluate_pfc_scz_arms(ones, ones, degree_mode="compensated", ref_bundle=ref)
    assert np.allclose(
        res_prop["arms"]["Healthy"]["P_abs"],
        res_comp["arms"]["Healthy"]["P_abs"],
        rtol=1e-12,
        atol=1e-12,
    )


def test_spatial_control_conserves_exact_counts_for_small_and_extreme_deficits() -> None:
    """Spatial-Control must conserve total inhibitory cell count exactly even for small counts."""
    from jomission.lansa_scz import _build_spatial_control_counts

    cases = [
        (
            {"S_PV": 2, "M_PV": 2, "D_PV": 2, "S_SST": 4, "M_SST": 4, "D_SST": 4, "S_VIP": 3, "M_VIP": 3, "D_VIP": 3},
            {"S_PV": 1, "M_PV": 1, "D_PV": 1, "S_SST": 2, "M_SST": 3, "D_SST": 4, "S_VIP": 1, "M_VIP": 1, "D_VIP": 2},
        ),
        (
            {"S_PV": 10, "M_PV": 3, "D_PV": 3, "S_SST": 5, "M_SST": 5, "D_SST": 5, "S_VIP": 6, "M_VIP": 2, "D_VIP": 2},
            {"S_PV": 1, "M_PV": 1, "D_PV": 1, "S_SST": 2, "M_SST": 2, "D_SST": 1, "S_VIP": 1, "M_VIP": 1, "D_VIP": 1},
        ),
    ]
    for hc, scz_d in cases:
        ctrl = _build_spatial_control_counts(hc, scz_d)
        for ct in ("PV", "SST", "VIP"):
            scz_tot = sum(scz_d[f"{lay}_{ct}"] for lay in ("S", "M", "D"))
            ctrl_tot = sum(ctrl[f"{lay}_{ct}"] for lay in ("S", "M", "D"))
            assert ctrl_tot == scz_tot
            assert all(ctrl[f"{lay}_{ct}"] >= 1 for lay in ("S", "M", "D"))


def test_hierarchical_lrr_validation_and_hksj_diagnostics() -> None:
    """Negative SDs must raise ValueError and small-k meta-analysis must report truncated HKSJ CIs."""
    bad = [StudyRecord("C1", "PV", "S", hc_mean=10.0, hc_sd=-1.0, hc_n=10, scz_mean=8.0, scz_sd=1.0, scz_n=10)]
    with pytest.raises(ValueError, match="non-negative"):
        fit_hierarchical_lrr(bad)

    # Heterogeneous k=3 fixture where HKSJ t_{2} widens interval relative to normal DL.
    records = [
        StudyRecord("C1", "PV", "S", hc_mean=10.0, hc_sd=0.8, hc_n=30, scz_mean=6.0, scz_sd=0.7, scz_n=30),
        StudyRecord("C2", "PV", "S", hc_mean=10.0, hc_sd=0.8, hc_n=30, scz_mean=8.0, scz_sd=0.8, scz_n=30),
        StudyRecord("C3", "PV", "S", hc_mean=10.0, hc_sd=0.8, hc_n=30, scz_mean=9.5, scz_sd=0.9, scz_n=30),
    ]
    res = fit_hierarchical_lrr(records)
    assert res["tau2"] > 0.0
    assert res["i2"] > 0.5
    assert res["q_stat"] > res["df"] == 2
    assert res["hksj_se"] >= res["se"]
    assert res["hksj_ci95_low"] < res["ci95_low"]
    assert res["hksj_ci95_high"] > res["ci95_high"]
    assert res["hksj_ratio_ci95_low"] < res["ratio_ci95_low"]
    assert res["hksj_ratio_ci95_high"] > res["ratio_ci95_high"]


def test_propagate_scz_uncertainty_matches_scz_df_and_validates_inputs() -> None:
    """Deterministic propagate_scz_uncertainty (zero SE, point s) must match evaluate_pfc_scz_arms."""
    from jomission.lansa_scz import propagate_scz_uncertainty

    ref = load_pfc_healthy_reference()
    lrr = {p: (math.log(0.75) if p == "S_PV" else 0.0, 0.0) for p in POP_NAMES_12}
    s_bounds = {p: ((0.7, 0.7) if p == "S_PV" else (1.0, 1.0)) for p in POP_NAMES_12}
    mc = propagate_scz_uncertainty(lrr, s_bounds, n_draws=3, seed=42, degree_mode="compensated", ref_bundle=ref)

    d_exact = {p: (0.75 if p == "S_PV" else 1.0) for p in POP_NAMES_12}
    s_exact = {p: (0.7 if p == "S_PV" else 1.0) for p in POP_NAMES_12}
    single = evaluate_pfc_scz_arms(d_exact, s_exact, degree_mode="compensated", ref_bundle=ref)["arms"]["SCZ-DF"]["scores"]
    assert math.isclose(mc["ssim_100_median"], single["ssim_100"], rel_tol=1e-12)
    assert math.isclose(mc["r_ab_median"], single["r_ab"], rel_tol=1e-12)
    assert math.isclose(mc["r_gm40_median"], single["r_gm40"], rel_tol=1e-12)

    with pytest.raises(ValueError, match="n_draws"):
        propagate_scz_uncertainty(lrr, s_bounds, n_draws=0, ref_bundle=ref)
    with pytest.raises(ValueError, match="bounds"):
        propagate_scz_uncertainty(lrr, {"S_PV": (0.9, 0.5)}, n_draws=2, ref_bundle=ref)


def test_propagate_scz_uncertainty_emits_all_arms_and_metrics() -> None:
    """propagate_scz_uncertainty must emit medians/IQRs for all 4 tracked arms and spectral metrics."""
    from jomission.lansa_scz import propagate_scz_uncertainty

    ref = load_pfc_healthy_reference()
    lrr = {p: (math.log(0.75) if p == "S_PV" else 0.0, 0.05 if p == "S_PV" else 0.0) for p in POP_NAMES_12}
    s_bounds = {p: ((0.65, 0.80) if p == "S_PV" else (1.0, 1.0)) for p in POP_NAMES_12}
    mc = propagate_scz_uncertainty(lrr, s_bounds, n_draws=6, seed=123, degree_mode="proportional", ref_bundle=ref)

    assert set(mc["arms"].keys()) == {"SCZ-D", "SCZ-F", "SCZ-DF", "Spatial-Control"}
    for arm, summary in mc["arms"].items():
        for metric in ("ssim_100", "r_ab", "r_gm40", "M_slope", "ds_ab", "sd_gm40"):
            assert math.isfinite(summary[f"{metric}_median"]), f"Non-finite {arm}.{metric}_median"
            lo, hi = summary[f"{metric}_iqr"]
            assert lo <= summary[f"{metric}_median"] <= hi, f"IQR ordering failed for {arm}.{metric}"
        assert f"z_cross_mm_median" in summary
        assert f"z_cross_mm_iqr" in summary and len(summary["z_cross_mm_iqr"]) == 2


def _write_synthetic_mulvey_xlsx(path: pathlib.Path) -> None:
    rows = [
        ["cohort_id", "construct", "cell_type", "layer", "hc_mean", "hc_sd", "hc_n", "scz_mean", "scz_sd", "scz_n"],
        ["C1", "cell_density", "PV", "S", 10.0, 1.5, 20, 7.5, 1.4, 20],
        ["C2", "cell_density", "PV", "S", 12.0, 1.8, 25, 9.0, 1.6, 25],
        ["C1", "neuronal_loss", "SST", "S", 10.0, 1.2, 20, 8.5, 1.1, 20],
        ["C1", "mrna_expression", "PV", "S", 100.0, 12.0, 20, 60.0, 10.0, 20],
    ]
    try:
        import openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "MulveySynthetic"
        for r in rows:
            ws.append(r)
        wb.save(path)
        return
    except ImportError:
        pass

    import html
    import zipfile

    def _col_letter(idx: int) -> str:
        res = ""
        n = idx + 1
        while n > 0:
            n, rem = divmod(n - 1, 26)
            res = chr(65 + rem) + res
        return res

    row_xml = []
    for r_i, row in enumerate(rows, start=1):
        cells = []
        for c_i, val in enumerate(row):
            ref = f"{_col_letter(c_i)}{r_i}"
            if isinstance(val, (int, float)):
                cells.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{html.escape(str(val))}</t></is></c>')
        row_xml.append(f'<row r="{r_i}">{"".join(cells)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(row_xml)}</sheetData>'
        "</worksheet>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="MulveySynthetic" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def test_parse_mulvey_records_workbook_roundtrip_and_construct_separation(tmp_path: pathlib.Path) -> None:
    from jomission.lansa_scz import parse_mulvey_records

    xlsx = tmp_path / "synthetic_media2.xlsx"
    _write_synthetic_mulvey_xlsx(xlsx)
    wb = load_mulvey_spreadsheet(xlsx)

    density_recs = parse_mulvey_records(wb, construct="cell_density")
    assert len(density_recs) == 2
    assert all(r.cell_type == "PV" and r.layer == "S" for r in density_recs)

    loss_recs = parse_mulvey_records(wb, construct="neuronal_loss")
    assert len(loss_recs) == 1
    assert loss_recs[0].cell_type == "SST"

    mrna_recs = parse_mulvey_records(wb, construct="mrna_expression")
    assert len(mrna_recs) == 1
    assert math.isclose(mrna_recs[0].scz_mean, 60.0)

    with pytest.raises(ValueError, match="Unsupported construct"):
        parse_mulvey_records(wb, construct="invalid_construct")


def test_cli_exit_codes_and_full_pipeline_roundtrip(tmp_path: pathlib.Path) -> None:
    import json
    import subprocess
    import sys

    script = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "run_lansa_scz_p0_p2.py"
    missing = tmp_path / "missing_media2.xlsx"
    out_missing = tmp_path / "out_missing.json"
    proc_missing = subprocess.run(
        [sys.executable, str(script), "--xlsx", str(missing), "--out-json", str(out_missing)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 2
    assert "reCAPTCHA" in proc_missing.stderr
    assert not out_missing.exists()

    xlsx = tmp_path / "synthetic_media2.xlsx"
    _write_synthetic_mulvey_xlsx(xlsx)
    out_ok = tmp_path / "out_ok.json"
    proc_ok = subprocess.run(
        [
            sys.executable,
            str(script),
            "--xlsx",
            str(xlsx),
            "--construct",
            "cell_density",
            "--n-draws",
            "4",
            "--out-json",
            str(out_ok),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    payload = json.loads(out_ok.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "lansa_scz.p0_p2.v1"
    assert payload["construct"] == "cell_density"
    assert payload["n_parsed_records"] == 2
    assert "S_PV" in payload["meta_analysis"]
    assert set(payload["arms_by_degree_mode"].keys()) == {"proportional", "compensated"}
    assert set(payload["uncertainty_by_degree_mode"].keys()) == {"proportional", "compensated"}


def test_lean_scz_verification_receipt_integrity() -> None:
    root = pathlib.Path(__file__).resolve().parents[1] / "formal" / "scz_lean"
    invariants = (root / "SczLean" / "SczInvariants.lean").read_text(encoding="utf-8")
    axiom_check = (root / "SczLean" / "AxiomCheck.lean").read_text(encoding="utf-8")
    receipt = (root / "VERIFICATION_RECEIPT.md").read_text(encoding="utf-8")

    for forbidden in ("sorry", "admit", "\naxiom "):
        assert forbidden not in invariants

    expected_theorems = [
        "SczLean.healthy_degree_mode_invariance",
        "SczLean.proportional_vs_compensated_separation",
        "SczLean.rescue_duality",
        "SczLean.spatialControl_conserves_total",
        "SczLean.spatialControl_floor_ge_one",
        "SczLean.dl_tau2_nonneg",
        "SczLean.i2_lt_one",
        "SczLean.hksj_se_ge_dl_se",
        "SczLean.lrr_exp_pos",
    ]
    for thm in expected_theorems:
        assert f"#print axioms {thm}" in axiom_check
        assert f"'{thm}' depends on axioms:" in receipt
    assert "Build completed successfully" in receipt
    assert "0 `sorry`, 0 `admit`, 0 custom `axiom`" in receipt
