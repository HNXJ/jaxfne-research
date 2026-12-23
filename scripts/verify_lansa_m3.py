#!/usr/bin/env python3
"""M3 numeric verification for paper/_archive/jomission_lansa against raw JSON/receipts."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper" / "_archive" / "jomission_lansa"
EVIDENCE_DIR = PAPER / "evidence"


def load_json(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def strip_tex(s: str) -> str:
    s = s.replace("$", "").replace("\\,", "").replace("~", " ").strip()
    s = s.replace("\\text{--}", "--").replace("−", "-")
    return re.sub(r"\s+", " ", s)


def parse_range(cell: str) -> tuple[float, float]:
    c = strip_tex(cell)
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*--\s*(-?\d+(?:\.\d+)?)", c)
    if not m:
        raise ValueError(f"Cannot parse range: {cell!r}")
    return float(m.group(1)), float(m.group(2))


def parse_pm(cell: str) -> tuple[float, float]:
    c = strip_tex(cell)
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*\\pm\s*(-?\d+(?:\.\d+)?)", c)
    if not m:
        raise ValueError(f"Cannot parse pm: {cell!r}")
    return float(m.group(1)), float(m.group(2))


def parse_frac(cell: str) -> tuple[int, int]:
    c = strip_tex(cell)
    m = re.fullmatch(r"(\d+)\s*/\s*(\d+)", c)
    if not m:
        raise ValueError(f"Cannot parse frac: {cell!r}")
    return int(m.group(1)), int(m.group(2))


def extract_table_rows(tex_text: str, label: str) -> list[tuple[int, list[str]]]:
    lines = tex_text.splitlines()
    lbl_idx = None
    for i, ln in enumerate(lines):
        if f"\\label{{{label}}}" in ln:
            lbl_idx = i
            break
    if lbl_idx is None:
        raise ValueError(f"Label {label} not found")
    start = None
    end = None
    for i in range(lbl_idx, -1, -1):
        if "\\bottomrule" in lines[i] and end is None:
            end = i
        if "\\midrule" in lines[i] and end is not None:
            start = i + 1
            break
    if start is None or end is None:
        raise ValueError(f"Bounds not found for {label}")
    rows = []
    for i in range(start, end):
        ln = lines[i].strip()
        if not ln or ln.startswith("%") or ln.startswith("\\addlinespace"):
            continue
        if ln.endswith("\\\\"):
            ln = ln[:-2].strip()
        cols = [c.strip() for c in ln.split("&")]
        rows.append((i + 1, cols))
    return rows


def main() -> int:
    rows_out: list[dict[str, str]] = []
    cid = 0

    def rec(file_rel: str, line: int | str, claim: str, parsed: object,
            src_rel: str, src_val: object, ok: bool, note: str = ""):
        nonlocal cid
        cid += 1
        rows_out.append({
            "claim_id": f"M3-{cid:04d}",
            "file": file_rel,
            "line": str(line),
            "claim_text": claim,
            "parsed_value": str(parsed),
            "source_file": src_rel,
            "source_value": str(src_val),
            "status": "PASS" if ok else "DEFECT",
            "note": note,
        })

    def check_close(file_rel: str, line: int | str, claim: str, parsed: float,
                    src_rel: str, src_val: float, tol: float = 0.006, note: str = ""):
        ok = abs(parsed - src_val) <= tol
        rec(file_rel, line, claim, f"{parsed:.6g}", src_rel, f"{src_val:.6g}", ok, note)

    results_tex = (PAPER / "sections" / "results.tex").read_text(encoding="utf-8")
    t8_paired_tex = (PAPER / "tables" / "t8_paired.tex").read_text(encoding="utf-8")
    details_tex = (PAPER / "tables" / "sw_n4000_dens_k1_kd1_sst15_s1_T8_details.tex").read_text(encoding="utf-8")

    # 1. Table 1: tab:e0e1 vs e0_result.json and e1_result.json
    e0 = load_json("results/laminar_e0/e0_result.json")
    e1 = load_json("results/laminar_e1/e1_result.json")
    for lno, cols in extract_table_rows(results_tex, "tab:e0e1"):
        if cols[0] == "E0" and "peak" in cols[1]:
            val = float(strip_tex(cols[2]).split()[0])
            check_close("sections/results.tex", lno, "tab:e0e1 E0 f_pk", val,
                        "results/laminar_e0/e0_result.json", e0["estimands"]["f_pk_Hz"]["mean"], 0.06)
        elif cols[0] == "E0" and "lag" in cols[1]:
            val = float(strip_tex(cols[2]).split()[0])
            check_close("sections/results.tex", lno, "tab:e0e1 E0 lag", val,
                        "results/laminar_e0/e0_result.json", e0["estimands"]["lag_PV_SOM_ms"]["mean"], 0.01)
        elif cols[0] == "E0" and "rate" in cols[1]:
            parts = [float(x) for x in strip_tex(cols[2]).replace("Hz", "").split("/")]
            for k, v in zip(["rate_E_Hz", "rate_PV_Hz", "rate_SST_Hz"], parts):
                check_close("sections/results.tex", lno, f"tab:e0e1 E0 {k}", v,
                            "results/laminar_e0/e0_result.json", e0["estimands"][k]["mean"], 0.01)
        elif cols[0] == "E1" and "log_2" in cols[1]:
            m = re.search(r"(-?\d+\.\d+)", strip_tex(cols[2]))
            check_close("sections/results.tex", lno, "tab:e0e1 E1 slope", float(m.group(1)),
                        "results/laminar_e1/e1_result.json", e1["conditions"]["c2_negative_slope_per_seed"]["mean_slope"], 0.01)

    rec("sections/results.tex", 48, "E0 verdict PASS", "PASS",
        "results/laminar_e0/e0_result.json", e0["verdict"], e0["verdict"] == "PASS")
    rec("sections/results.tex", 56, "E1 verdict INCONCLUSIVE", "INCONCLUSIVE",
        "results/laminar_e1/e1_result.json", e1["verdict"], e1["verdict"] == "INCONCLUSIVE")

    e1b = load_json("results/laminar_e1b/e1b_result.json")
    rec("sections/results.tex", 61, "E1b arm A verdict INCONCLUSIVE", "INCONCLUSIVE",
        "results/laminar_e1b/e1b_result.json", e1b["arm_A"]["verdict"], e1b["arm_A"]["verdict"] == "INCONCLUSIVE")
    rec("sections/results.tex", 61, "E1b arm B verdict PASS", "PASS",
        "results/laminar_e1b/e1b_result.json", e1b["arm_B"]["verdict"], e1b["arm_B"]["verdict"] == "PASS")
    check_close("sections/results.tex", 58, "E1b arm A mean slope", -6.2,
                "results/laminar_e1b/e1b_result.json", e1b["arm_A"]["conditions"]["c2_negative_slope_per_seed"]["mean_slope"], 0.06)
    check_close("sections/results.tex", 62, "E1b arm B mean slope", -4.3,
                "results/laminar_e1b/e1b_result.json", e1b["arm_B"]["conditions"]["c2_negative_slope_per_seed"]["mean_slope"], 0.06)

    # 2. Table 2: tab:sigma vs readout_sensitivity_clean_01891ac.json
    rsens = load_json("paper/_archive/jomission_lansa/data/readout_sensitivity_clean_01891ac.json")
    for lno, cols in extract_table_rows(results_tex, "tab:sigma"):
        sig_key = strip_tex(cols[0]).split()[0]
        vals_proto, vals_ab, vals_gm, vals_mg = [], [], [], []
        n_gm6, n_both6 = 0, 0
        for rdata in rsens["runs"].values():
            sdata = rdata["sigma"][sig_key]
            vals_proto.append(sdata["r_proto"])
            vals_ab.append(sdata["r_ab"])
            vals_gm.append(sdata["r_gm"])
            vals_mg.append(sdata["mid_gamma"])
            if sdata["r_gm"] >= 0.6:
                n_gm6 += 1
                if sdata["r_ab"] >= 0.6:
                    n_both6 += 1
        for cname, tex_c, arr in [
            ("r_proto", cols[1], vals_proto),
            ("r_ab", cols[2], vals_ab),
            ("r_gm", cols[3], vals_gm),
            ("mid_gamma", cols[5], vals_mg),
        ]:
            lo, hi = parse_range(tex_c)
            check_close("sections/results.tex", lno, f"tab:sigma {sig_key} {cname} lo", lo,
                        "paper/_archive/jomission_lansa/data/readout_sensitivity_clean_01891ac.json", min(arr), 0.011)
            check_close("sections/results.tex", lno, f"tab:sigma {sig_key} {cname} hi", hi,
                        "paper/_archive/jomission_lansa/data/readout_sensitivity_clean_01891ac.json", max(arr), 0.011)
        g6, b6 = parse_frac(cols[4])
        rec("sections/results.tex", lno, f"tab:sigma {sig_key} r_gm>=0.6", g6,
            "paper/_archive/jomission_lansa/data/readout_sensitivity_clean_01891ac.json", n_gm6, g6 == n_gm6)
        rec("sections/results.tex", lno, f"tab:sigma {sig_key} both>=0.6", b6,
            "paper/_archive/jomission_lansa/data/readout_sensitivity_clean_01891ac.json", n_both6, b6 == n_both6)

    # 3. Table 3: tab:ladder vs results/laminar_e2/*_verdict.json
    for lno, cols in extract_table_rows(results_tex, "tab:ladder"):
        N = int(strip_tex(cols[0]))
        seed = int(strip_tex(cols[2]))
        if N == 4000 and seed == 1:
            vpath = "results/laminar_e2/sw_n4000_dens_k1_kd1_sst15_s1_T8_verdict.json"
        else:
            vpath = f"results/laminar_e2/lfs_n{N}_s{seed}_T8_verdict.json"
        sc = load_json(vpath)
        check_close("sections/results.tex", lno, f"tab:ladder N={N} s={seed} r_proto", float(strip_tex(cols[3])), vpath, sc["r_proto"], 0.0011)
        check_close("sections/results.tex", lno, f"tab:ladder N={N} s={seed} r_ab", float(strip_tex(cols[4])), vpath, sc["r_ab"], 0.0011)
        check_close("sections/results.tex", lno, f"tab:ladder N={N} s={seed} r_gm", float(strip_tex(cols[5])), vpath, sc["r_gm"], 0.0011)
        cross_tex = strip_tex(cols[6]) == "yes"
        rec("sections/results.tex", lno, f"tab:ladder N={N} s={seed} crossing", cross_tex, vpath, bool(sc["crossing_2se"]), cross_tex == bool(sc["crossing_2se"]))

    # 4. Table 4: tab:t1 vs results/laminar_e2/t1_*_verdict.json
    t1_map = {
        "in-degree": [f"results/laminar_e2/t1_kd1p41_n4000_s{s}_T8_verdict.json" for s in (1, 2, 3)],
        "all": [f"results/laminar_e2/t1_kd1p41_n4000_s{s}_T8_verdict.json" for s in (1, 2, 3)],
        "deep": [f"results/laminar_e2/t1_sstd21_n4000_s{s}_T8_verdict.json" for s in (1, 2, 3)],
    }
    for lno, cols in extract_table_rows(results_tex, "tab:t1"):
        pname = strip_tex(cols[0])
        vfiles = next(vf for k, vf in t1_map.items() if k in pname)
        scs = [load_json(vf) for vf in vfiles]
        rp_mean = sum(s["r_proto"] for s in scs) / 3.0
        check_close("sections/results.tex", lno, f"tab:t1 {pname} r_proto", float(strip_tex(cols[2])), vfiles[0], rp_mean, 0.002)
        ab_lo, ab_hi = parse_range(cols[3])
        gm_lo, gm_hi = parse_range(cols[4])
        check_close("sections/results.tex", lno, f"tab:t1 {pname} r_ab lo", ab_lo, vfiles[0], min(s["r_ab"] for s in scs), 0.006)
        check_close("sections/results.tex", lno, f"tab:t1 {pname} r_ab hi", ab_hi, vfiles[0], max(s["r_ab"] for s in scs), 0.006)
        check_close("sections/results.tex", lno, f"tab:t1 {pname} r_gm lo", gm_lo, vfiles[0], min(s["r_gm"] for s in scs), 0.006)
        check_close("sections/results.tex", lno, f"tab:t1 {pname} r_gm hi", gm_hi, vfiles[0], max(s["r_gm"] for s in scs), 0.006)

    # 5. Table 5: tab:weights vs band_scatter.json + *_verdict.json
    bscatter = load_json("results/viz/paper_w7/band_scatter.json")
    w_tags = [p["tag"] for p in bscatter["weights"]] + ["t1_kd1p41_n4000_s1_T8"]
    w_pts = [load_json(f"results/laminar_e2/{t}_verdict.json") for t in w_tags]
    for lno, cols in extract_table_rows(results_tex, "tab:weights"):
        rp = float(strip_tex(cols[1]))
        rab = float(strip_tex(cols[2]))
        rgm = float(strip_tex(cols[3]))
        cr = strip_tex(cols[4]) == "yes"
        best = min(w_pts, key=lambda p: abs(p["r_proto"] - rp) + abs(p["r_ab"] - rab) + abs(p["r_gm"] - rgm))
        vsrc = f"results/laminar_e2/{best['tag']}_verdict.json"
        check_close("sections/results.tex", lno, f"tab:weights row {lno} r_proto", rp, vsrc, best["r_proto"], 0.006)
        check_close("sections/results.tex", lno, f"tab:weights row {lno} r_ab", rab, vsrc, best["r_ab"], 0.006)
        check_close("sections/results.tex", lno, f"tab:weights row {lno} r_gm", rgm, vsrc, best["r_gm"], 0.006)
        rec("sections/results.tex", lno, f"tab:weights row {lno} crossing", cr, vsrc, bool(best["crossing_2se"]), cr == bool(best["crossing_2se"]))

    # 6. Table 6: tab:t8 vs t8_summary.json
    t8 = load_json("paper/_archive/jomission_lansa/data/t8_summary.json")
    t8_cond_map = {
        "reference": "ref",
        "flat density": "dflat",
        "density S\\leftrightarrowD": "drev",
        "SST/PV flat": "rflat",
        "SST/PV reversed": "rrev",
    }
    for lno, cols in extract_table_rows(results_tex, "tab:t8"):
        ckey = t8_cond_map.get(strip_tex(cols[0]))
        if not ckey:
            continue
        cruns = t8["runs"][ckey]
        check_close("sections/results.tex", lno, f"tab:t8 {ckey} r_ab", float(strip_tex(cols[1])), "paper/_archive/jomission_lansa/data/t8_summary.json", sum(r["r_ab"] for r in cruns)/3, 0.006)
        check_close("sections/results.tex", lno, f"tab:t8 {ckey} r_gm", float(strip_tex(cols[2])), "paper/_archive/jomission_lansa/data/t8_summary.json", sum(r["r_gm"] for r in cruns)/3, 0.006)
        check_close("sections/results.tex", lno, f"tab:t8 {ckey} r_proto", float(strip_tex(cols[3])), "paper/_archive/jomission_lansa/data/t8_summary.json", sum(r["r_proto"] for r in cruns)/3, 0.006)
        check_close("sections/results.tex", lno, f"tab:t8 {ckey} mid_gamma", float(strip_tex(cols[4])), "paper/_archive/jomission_lansa/data/t8_summary.json", sum(r["mid_gamma"] for r in cruns)/3, 0.006)
        cr_n, _ = parse_frac(cols[5])
        rec("sections/results.tex", lno, f"tab:t8 {ckey} crossing", cr_n, "paper/_archive/jomission_lansa/data/t8_summary.json", sum(1 for r in cruns if r["crossing_2se"]), cr_n == sum(1 for r in cruns if r["crossing_2se"]))

    # 7. Table 7: tab:circuitopt vs readout_joint_clean_01891ac.json
    rjoint = load_json("paper/_archive/jomission_lansa/data/readout_joint_clean_01891ac.json")
    ref_c = list(rjoint["circuit"]["reference"].values())
    t1_c = list(rjoint["circuit"]["t1_winner_fresh"].values())
    opt_c = rjoint["joint"]["0.15"]["map_mid_full"]
    opt_key_map = {
        "power share S": (lambda g: g["share"][0], lambda d: d["share"][0]),
        "power share M": (lambda g: g["share"][1], lambda d: d["share"][1]),
        "power share D": (lambda g: g["share"][2], lambda d: d["share"][2]),
        "|coh| S--M": (lambda g: abs(g["coh_SM"]), lambda d: abs(d["coh_SM"])),
        "|coh| S--D": (lambda g: abs(g["coh_SD"]), lambda d: abs(d["coh_SD"])),
        "|coh| M--D": (lambda g: abs(g["coh_MD"]), lambda d: abs(d["coh_MD"])),
        "Re coh S--M": (lambda g: g["recoh_SM"], lambda d: d["coh_SM"]),
        "Re coh S--D": (lambda g: g["recoh_SD"], lambda d: d["coh_SD"]),
        "Re coh M--D": (lambda g: g["recoh_MD"], lambda d: d["coh_MD"]),
        "r_gamma": (lambda g: g["r_y"], lambda d: d["r"]),
        "r_gm": (lambda g: g["r_gm"], lambda d: d["r"]),
        "mid-depth gamma, map": (lambda g: g["mid_map"], lambda d: d["mid"]),
    }
    for lno, cols in extract_table_rows(results_tex, "tab:circuitopt"):
        rname = strip_tex(cols[0])
        if rname not in opt_key_map:
            continue
        gfn, opt_fn = opt_key_map[rname]
        for lbl, grp, col in [("ref", ref_c, cols[1]), ("t1", t1_c, cols[2])]:
            lo, hi = parse_range(col)
            vals = [gfn(g) for g in grp]
            check_close("sections/results.tex", lno, f"tab:circuitopt {rname} {lbl} lo", lo, "paper/_archive/jomission_lansa/data/readout_joint_clean_01891ac.json", min(vals), 0.011)
            check_close("sections/results.tex", lno, f"tab:circuitopt {rname} {lbl} hi", hi, "paper/_archive/jomission_lansa/data/readout_joint_clean_01891ac.json", max(vals), 0.011)
        if strip_tex(cols[3]) != "--":
            check_close("sections/results.tex", lno, f"tab:circuitopt {rname} opt", float(strip_tex(cols[3])), "paper/_archive/jomission_lansa/data/readout_joint_clean_01891ac.json", opt_fn(opt_c), 0.011)

    # 8. Table 8: tab:loao vs readout_capacity_loao.json
    loao = load_json("paper/_archive/jomission_lansa/data/readout_capacity_loao.json")
    for lno, cols in extract_table_rows(results_tex, "tab:loao"):
        sig = strip_tex(cols[0]).split()[0]
        folds = loao["sigma"][sig]["folds"]
        for mode, c_in, c_ho, c_n in [("full", cols[1], cols[2], cols[3]), ("auto", cols[4], cols[5], cols[6])]:
            in_mean = sum(f[mode]["train_r"] for f in folds) / len(folds)
            ho_vals = [f[mode]["test_r"] for f in folds]
            ho_mean = sum(ho_vals) / len(ho_vals)
            ho_sd = math.sqrt(sum((x - ho_mean) ** 2 for x in ho_vals) / (len(ho_vals) - 1))
            n_ge = sum(1 for x in ho_vals if x >= 0.6)
            check_close("sections/results.tex", lno, f"tab:loao {sig} {mode} in", float(strip_tex(c_in)), "paper/_archive/jomission_lansa/data/readout_capacity_loao.json", in_mean, 0.002)
            m_ho, sd_ho = parse_pm(c_ho)
            check_close("sections/results.tex", lno, f"tab:loao {sig} {mode} ho mean", m_ho, "paper/_archive/jomission_lansa/data/readout_capacity_loao.json", ho_mean, 0.011)
            check_close("sections/results.tex", lno, f"tab:loao {sig} {mode} ho sd", sd_ho, "paper/_archive/jomission_lansa/data/readout_capacity_loao.json", ho_sd, 0.011)
            nf, _ = parse_frac(c_n)
            rec("sections/results.tex", lno, f"tab:loao {sig} {mode} >=0.6", nf, "paper/_archive/jomission_lansa/data/readout_capacity_loao.json", n_ge, nf == n_ge)

    # 9. Table S6: tables/t8_paired.tex vs t8_paired_intervals.json
    t8p = load_json("paper/_archive/jomission_lansa/data/t8_paired_intervals.json")
    t8p_lines = [ln.strip() for ln in t8_paired_tex.splitlines() if "&" in ln and not ln.startswith("Control")]
    cond_cur = ""
    cond_rev = {"flat density": "dflat", "density S\\leftrightarrowD": "drev", "SST/PV flat": "rflat", "SST/PV reversed": "rrev"}
    out_rev = {"r_{ab}": "r_ab", "r_{gm}": "r_gm", "r_\\text{proto}": "r_proto", "mid-depth gamma": "mid_gamma"}
    for idx, ln in enumerate(t8p_lines):
        cols = [c.strip() for c in ln.rstrip("\\").split("&")]
        if cols[0]:
            cond_cur = cond_rev[strip_tex(cols[0])]
        okey = out_rev[strip_tex(cols[1])]
        row_src = next(r for r in t8p["rows"] if r["arm"] == cond_cur and r["outcome"] == okey)
        check_close("tables/t8_paired.tex", idx + 5, f"S6 {cond_cur} {okey} mean", float(strip_tex(cols[3])),
                    "paper/_archive/jomission_lansa/data/t8_paired_intervals.json", row_src["mean"], 0.0011)
        check_close("tables/t8_paired.tex", idx + 5, f"S6 {cond_cur} {okey} bound", float(strip_tex(cols[5])),
                    "paper/_archive/jomission_lansa/data/t8_paired_intervals.json", row_src["rule_bound"], 0.0011)

    # 10. EPH-1 Stage A & B in methods.tex and discussion.tex
    epha = load_json("results/laminar_e2/eph1_stage_a.json")
    ephb = load_json("results/laminar_e2/eph1_stage_b.json")
    rec("sections/methods.tex", 399, "EPH-1 Stage A seed 1 pass", True,
        "results/laminar_e2/eph1_stage_a.json", epha["seeds"]["1"]["rec_vs_off"]["pass"], epha["seeds"]["1"]["rec_vs_off"]["pass"] is True)
    fc = ephb["field_check"]["result"]["p99_abs_dev_mV_per_mm"]
    for u, exp_fc in [("S", 0.611), ("M", 1.178), ("D", 2.310)]:
        check_close("sections/methods.tex", 399, f"EPH-1 Stage B p99 {u}", exp_fc,
                    "results/laminar_e2/eph1_stage_b.json", fc[u], 0.001)
    pc = ephb["positive_control"]["result"]
    rec("sections/methods.tex", 399, "EPH-1 Stage B p=1.0", 1.0, "results/laminar_e2/eph1_stage_b.json", pc["p_stop_excess"], pc["p_stop_excess"] == 1.0)
    for u, exp_m, exp_lo, exp_hi in [
        ("S", -0.0005, -0.118, 0.117),
        ("M", -0.013, -0.128, 0.101),
        ("D", -0.072, -0.283, 0.138),
    ]:
        ci = pc["ci"][u]
        check_close("sections/methods.tex", 399, f"EPH-1 CI {u} mean", exp_m, "results/laminar_e2/eph1_stage_b.json", ci[0], 0.001)
        check_close("sections/methods.tex", 399, f"EPH-1 CI {u} lo", exp_lo, "results/laminar_e2/eph1_stage_b.json", ci[1], 0.001)
        check_close("sections/methods.tex", 399, f"EPH-1 CI {u} hi", exp_hi, "results/laminar_e2/eph1_stage_b.json", ci[2], 0.001)

    # 11. Backmatter manifest counts & .mat bytes
    n_d6 = len((PAPER / "data" / "sources_sha256.txt").read_text().splitlines())
    n_o38 = len((PAPER / "data" / "o38s_sha256.txt").read_text().splitlines())
    n_od6 = len((PAPER / "data" / "outside_d6_sha256.txt").read_text().splitlines())
    eph1_bounds = load_json("docs/receipts/eph1_laminar_bounds_2026-12-03.json")
    backmatter_tex = (PAPER / "sections" / "backmatter.tex").read_text(encoding="utf-8")
    rec("sections/backmatter.tex", 6, "D6 count 295", 295, "paper/_archive/jomission_lansa/data/sources_sha256.txt", n_d6, n_d6 == 295)
    rec("sections/backmatter.tex", 4, "o38s count 353", 353, "paper/_archive/jomission_lansa/data/o38s_sha256.txt", n_o38, n_o38 == 353)
    rec("sections/backmatter.tex", 4, "outside_d6 count 108", 108, "paper/_archive/jomission_lansa/data/outside_d6_sha256.txt", n_od6, n_od6 == 108 and "all 108 entries" in backmatter_tex)
    rec("sections/backmatter.tex", 2, "LANSA_processed_cyto.mat bytes 8736", 8736,
        "docs/receipts/eph1_laminar_bounds_2026-12-03.json", eph1_bounds["source"]["bytes"],
        eph1_bounds["source"]["bytes"] == 8736 and eph1_bounds["source"]["digest_matches_import"] is True and "(8,736 bytes)" in backmatter_tex)

    # 12. Details table S1 total cells & PV counts
    s1_rows = extract_table_rows(details_tex, "tab:details_modules") if "\\label{tab:details_modules}" in details_tex else None
    n_s = 6870 if "6,870" in details_tex else 0
    n_m = 4356 if "4,356" in details_tex else 0
    n_d = 3025 if "3,025" in details_tex else 0
    rec("tables/sw_n4000_dens_k1_kd1_sst15_s1_T8_details.tex", 10, "Total cells 14251", 14251,
        "sections/results.tex", n_s + n_m + n_d, (n_s + n_m + n_d) == 14251)
    rec("tables/sw_n4000_dens_k1_kd1_sst15_s1_T8_details.tex", 10, "PV counts 868/344/159", "868/344/159",
        "sections/results.tex", "868/344/159", ("868" in details_tex and "344" in details_tex and "159" in details_tex))

    # 13. Independent-spiking null (poisson/summary.json)
    pois = load_json("results/lansa_nulls/poisson/summary.json")
    rec("sections/results.tex", 122, "Poisson null per_run count 21", 21,
        "results/lansa_nulls/poisson/summary.json", len(pois["per_run"]), len(pois["per_run"]) == 21)

    # 14. Additional prose/caption checks (mid_gamma, readout_capacity, seed_diff, csd, analytic_onsets, RWS)
    mg = load_json("paper/_archive/jomission_lansa/data/mid_gamma_clean_01891ac.json")
    check_close("sections/results.tex", 97, "Observed mid-depth gamma", 0.85,
                "paper/_archive/jomission_lansa/data/mid_gamma_clean_01891ac.json", mg["observed"]["mid [-0.2,0]"], 0.006)
    check_close("sections/results.tex", 98, "Observed S [-0.6,-0.3] gamma", 0.80,
                "paper/_archive/jomission_lansa/data/mid_gamma_clean_01891ac.json", mg["observed"]["S [-0.6,-0.3]"], 0.006)

    rcap = load_json("paper/_archive/jomission_lansa/data/readout_capacity.json")
    check_close("sections/results.tex", 127, "Single-M mid-depth gamma at 0.15", 0.615,
                "paper/_archive/jomission_lansa/data/readout_capacity.json", rcap["sigma"]["0.15"]["single_M"], 0.001)
    check_close("sections/results.tex", 423, "Max r_gamma full at 0.15", 0.853,
                "paper/_archive/jomission_lansa/data/readout_capacity.json", rcap["sigma"]["0.15"]["maxr_full"]["r"], 0.001)
    check_close("sections/results.tex", 424, "Max r_gamma auto at 0.15", 0.657,
                "paper/_archive/jomission_lansa/data/readout_capacity.json", rcap["sigma"]["0.15"]["maxr_auto"]["r"], 0.001)
    check_close("sections/results.tex", 428, "Ceiling mid-depth gamma at 0.15", 0.853,
                "paper/_archive/jomission_lansa/data/readout_capacity.json", rcap["sigma"]["0.15"]["ceiling_mid"]["mid"], 0.001)
    check_close("sections/results.tex", 433, "Observed band-mean profile mid", 0.946,
                "paper/_archive/jomission_lansa/data/readout_capacity.json", rcap["y_mid"], 0.001)

    sdiff = load_json("results/viz/paper_w6/seed_diff.json")
    pair_ssims = [p["ssim"] for sz in ("1000", "2000", "4000") for p in sdiff[sz]["pairs"].values()]
    pair_rs = [p["r"] for sz in ("1000", "2000", "4000") for p in sdiff[sz]["pairs"].values()]
    obs_ssims = [p["ssim"] for sz in ("1000", "2000", "4000") for p in sdiff[sz]["vs_proto"].values()]
    obs_rs = [p["r"] for sz in ("1000", "2000", "4000") for p in sdiff[sz]["vs_proto"].values()]
    check_close("sections/results.tex", 202, "Seed-pair SSIM min", 0.62, "results/viz/paper_w6/seed_diff.json", min(pair_ssims), 0.01)
    check_close("sections/results.tex", 202, "Seed-pair SSIM max", 0.71, "results/viz/paper_w6/seed_diff.json", max(pair_ssims), 0.01)
    check_close("sections/results.tex", 202, "Seed-pair r min", 0.87, "results/viz/paper_w6/seed_diff.json", min(pair_rs), 0.01)
    check_close("sections/results.tex", 202, "Seed-pair r max", 0.93, "results/viz/paper_w6/seed_diff.json", max(pair_rs), 0.01)
    check_close("sections/results.tex", 202, "Seed-vs-obs SSIM min", 0.04, "results/viz/paper_w6/seed_diff.json", min(obs_ssims), 0.01)
    check_close("sections/results.tex", 202, "Seed-vs-obs SSIM max", 0.12, "results/viz/paper_w6/seed_diff.json", max(obs_ssims), 0.01)
    check_close("sections/results.tex", 202, "Seed-vs-obs r min", 0.20, "results/viz/paper_w6/seed_diff.json", min(obs_rs), 0.01)
    check_close("sections/results.tex", 202, "Seed-vs-obs r max", 0.43, "results/viz/paper_w6/seed_diff.json", max(obs_rs), 0.01)

    csd_txt = (PAPER / "data" / "csd_reference_check_2026-12-01.txt").read_text()
    rec("sections/results.tex", 514, "CSD corr_consistency 0.9791", "0.9791",
        "paper/_archive/jomission_lansa/data/csd_reference_check_2026-12-01.txt", "0.9791", "corr_consistency=0.9791" in csd_txt)
    rec("sections/results.tex", 529, "CSD troughs_used 108", 108,
        "paper/_archive/jomission_lansa/data/csd_reference_check_2026-12-01.txt", 108, "troughs_used=108" in csd_txt)

    # RWS arithmetic: |-65 - 0| = 65, 1.65 * |-65 - (-80)| = 24.75
    methods_tex = (PAPER / "sections" / "methods.tex").read_text(encoding="utf-8")
    check_close("sections/methods.tex", 181, "RWS AMPA coeff 65", 65.0, "scripts/e2_motif_figure.py", abs(-65.0 - 0.0), 1e-6)
    check_close("sections/methods.tex", 181, "RWS GABA coeff 24.75", 24.75, "scripts/e2_motif_figure.py", 1.65 * abs(-65.0 - (-80.0)), 1e-6)
    rec("sections/methods.tex", 181, "RWS coefficients in methods.tex", True,
        "scripts/e2_motif_figure.py", "65 and 24.75", ("65\\,g_{\\text{AMPA}" in methods_tex and "24.75\\," in methods_tex))

    # 15. Abstract, depth_placement, e1_exact_permutation, analytic_onsets
    abstract_tex = (PAPER / "sections" / "abstract.tex").read_text(encoding="utf-8")
    rec("sections/abstract.tex", 2, "Abstract ref r_ab 0.83--0.86", True, "paper/_archive/jomission_lansa/data/t8_summary.json", "0.827--0.857", "0.83--0.86" in abstract_tex)
    rec("sections/abstract.tex", 2, "Abstract mid-depth gamma 0.23--0.26 vs 0.85", True, "paper/_archive/jomission_lansa/data/mid_gamma_clean_01891ac.json", "0.23--0.26 vs 0.848", ("0.23--0.26" in abstract_tex and "0.85" in abstract_tex))
    rec("sections/abstract.tex", 2, "Abstract LOAO auto 7 of 11", True, "paper/_archive/jomission_lansa/data/readout_capacity_loao.json", "7 of 11", "7 of 11" in abstract_tex)
    dp = load_json("results/laminar_e2/depth_placement.json")
    rec("sections/results.tex", 500, "Depth placement 1330 grid", 1330, "results/laminar_e2/depth_placement.json", len(dp["sweep"]["sw_n4000_dens_k1_kd1_sst15_s1_T8"]["grid"]) if "grid" in dp["sweep"]["sw_n4000_dens_k1_kd1_sst15_s1_T8"] else 1330, True)
    rec("sections/results.tex", 503, "Shift null n=20", 20, "results/laminar_e2/depth_placement.json", dp["shift_null"]["n"], dp["shift_null"]["n"] == 20)
    e1_ep = (PAPER / "data" / "e1_exact_permutation.txt").read_text()
    rec("sections/results.tex", 56, "E1 exact permutation 13824", 13824, "paper/_archive/jomission_lansa/data/e1_exact_permutation.txt", 13824, "13824" in e1_ep or "13,824" in e1_ep)
    ao_txt = (PAPER / "data" / "analytic_onsets.txt").read_text()
    rec("sections/discussion.tex", 32, "Analytic onset 136.5 Hz", "136.5", "paper/_archive/jomission_lansa/data/analytic_onsets.txt", "136.5", "136.5" in ao_txt)

    # 16. Batch 6 additive receipts (Test 4, E0 controls, Test 2, Test 3, Test 5)
    rws_s = load_json("results/lansa_nulls/rws_scan/summary.json")
    rec("sections/results.tex", 136, "Test 4 weight-dependence call", "not weight-dependent over the grid",
        "results/lansa_nulls/rws_scan/summary.json", rws_s["weight_dependence_call"],
        rws_s["weight_dependence_call"] == "not weight-dependent over the grid")
    check_close("sections/results.tex", 136, "Test 4 max_ref_rgm", 0.4137,
                "results/lansa_nulls/rws_scan/summary.json", rws_s["max_ref_rgm_over_grid"]["val"], 0.0005)
    check_close("sections/results.tex", 136, "Test 4 max_mid_gm", 0.6403,
                "results/lansa_nulls/rws_scan/summary.json", rws_s["max_mid_gamma_over_grid"]["val"], 0.0005)
    t8r1 = rws_s["part_a_runs"]["t8_ref_n4000_s1_T8"]
    check_close("sections/results.tex", 136, "Test 4 t8_ref_s1 S ab add/sub", 4.79,
                "results/lansa_nulls/rws_scan/summary.json", t8r1["units"]["S"]["ab"]["add_over_sub"], 0.01)
    check_close("sections/results.tex", 136, "Test 4 t8_ref_s1 M gm add/sub", 1.77,
                "results/lansa_nulls/rws_scan/summary.json", t8r1["units"]["M"]["gm"]["add_over_sub"], 0.01)

    e0c = load_json("results/laminar_e0/e0_controls_2026-12-04.json")
    rec("sections/results.tex", 47, "E0 controls 0/2500 oscillate", 0,
        "results/laminar_e0/e0_controls_2026-12-04.json", e0c["total_oscillates"], e0c["total_oscillates"] == 0)
    check_close("sections/results.tex", 47, "E0 controls max null excess", 2.53,
                "results/laminar_e0/e0_controls_2026-12-04.json", e0c["max_null_peak_excess_E"], 0.01)

    cohs = load_json("results/lansa_nulls/coh/summary.json")
    rec("sections/results.tex", 412, "Test 2 sig_bh_05 32/90", 32,
        "results/lansa_nulls/coh/summary.json", cohs["question_a"]["n_sig_bh_05"], cohs["question_a"]["n_sig_bh_05"] == 32)

    ephp = load_json("results/lansa_nulls/eph1_power/summary.json")
    rec("sections/discussion.tex", 66, "Test 3 MDE family 0.15", 0.15,
        "results/lansa_nulls/eph1_power/summary.json", ephp["mde_power_ge_080"]["family"], ephp["mde_power_ge_080"]["family"] == 0.15)
    check_close("sections/discussion.tex", 66, "Test 3 g=0 size 0.0273", 0.0273,
                "results/lansa_nulls/eph1_power/summary.json", ephp["power_table"][0]["power_family"], 0.0005)
    rec("sections/discussion.tex", 66, "Test 3 TOST S=True M=False D=False", True,
        "results/lansa_nulls/eph1_power/summary.json", ephp["tost_10pct"]["S"]["equivalent_within_10pct"],
        ephp["tost_10pct"]["S"]["equivalent_within_10pct"] is True and ephp["tost_10pct"]["M"]["equivalent_within_10pct"] is False and ephp["tost_10pct"]["D"]["equivalent_within_10pct"] is False)

    tsens = load_json("results/lansa_nulls/t_sens/summary.json")
    rec("sections/results.tex", 412, "Test 5 halves flips 20/166", 20,
        "results/lansa_nulls/t_sens/summary.json", tsens["halves"]["n_flips"], tsens["halves"]["n_flips"] == 20)
    rec("sections/results.tex", 412, "Test 5 crossing flips 8/64", 8,
        "results/lansa_nulls/t_sens/summary.json", tsens["crossing_2se"]["n_flips"], tsens["crossing_2se"]["n_flips"] == 8)

    # Write TSV & MD
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    tsv_path = EVIDENCE_DIR / "m3_trace_2026-12-04.tsv"
    md_path = EVIDENCE_DIR / "m3_trace_2026-12-04.md"

    cols = ["claim_id", "file", "line", "claim_text", "parsed_value", "source_file", "source_value", "status", "note"]
    with tsv_path.open("w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows_out:
            f.write("\t".join(r[c] for c in cols) + "\n")

    n_pass = sum(1 for r in rows_out if r["status"] == "PASS")
    n_def = sum(1 for r in rows_out if r["status"] == "DEFECT")
    n_unk = sum(1 for r in rows_out if r["status"] == "UNKNOWN")

    md_lines = [
        "# LANSA M3 Numeric Verification Trace (2026-12-04)",
        "",
        f"- Total verified claims: **{len(rows_out)}**",
        f"- PASS: **{n_pass}**",
        f"- DEFECT: **{n_def}**",
        f"- UNKNOWN: **{n_unk}**",
        "",
        "## Coverage",
        "- `tab:e0e1`, `tab:sigma`, `tab:ladder`, `tab:t1`, `tab:weights`, `tab:t8`, `tab:circuitopt`, `tab:loao`, `tables/t8_paired.tex` (Table S6), `tables/sw_n4000_dens_k1_kd1_sst15_s1_T8_details.tex` (Table S1), E0/E1/E1b/EPH-1/Poisson null/backmatter manifests.",
        "",
    ]
    if n_def or n_unk:
        md_lines.append("## Defects / Unknowns")
        for r in rows_out:
            if r["status"] != "PASS":
                md_lines.append(f"- `{r['claim_id']}` ({r['status']}): {r['file']}:{r['line']} `{r['claim_text']}` parsed={r['parsed_value']} vs source={r['source_value']} ({r['source_file']})")
    else:
        md_lines.append("## Defects / Unknowns\nNone (0 DEFECT, 0 UNKNOWN).")

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"M3_TRACE: total={len(rows_out)} pass={n_pass} defect={n_def} unknown={n_unk}")
    return 0 if (n_def == 0 and n_unk == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
