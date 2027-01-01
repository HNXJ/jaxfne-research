#!/usr/bin/env python3
"""Test 5 (SEAL_T_SENS.md): Small-sample t-quantile sensitivity in halves (166 verdicts) and crossing_2se (64 motifs)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
E2_DIR = ROOT / "results" / "laminar_e2"
OUT_DIR = ROOT / "results" / "lansa_nulls" / "t_sens"
RECEIPT_PATH = ROOT / "docs" / "receipts" / "null_t_sens_2026-12-04.md"


def family_of(tag: str) -> str:
    if tag.startswith("lfs_"):
        return "ladder"
    if tag.startswith("sw_"):
        return "reference"
    if tag.startswith("t1_confirm_"):
        return "t1_confirm"
    if tag.startswith("t1_"):
        return "t1_sel"
    if tag.startswith("t8_"):
        return "t8"
    if tag.startswith("t8a_") or tag.startswith("t8b_"):
        return "t8ab"
    if tag.startswith("e2x_"):
        return "weights"
    if tag.startswith("o38s_"):
        return "o38s"
    if tag.startswith("eph1"):
        return "eph1"
    return "other"


def welch_satterthwaite_dof(se1: float, se2: float, n_win: int) -> float:
    m1 = n_win // 2
    m2 = n_win - m1
    df1, df2 = m1 - 1, m2 - 1  # 1 and 2 at n=5; 3 and 4 at n=9
    v1, v2 = se1 ** 2, se2 ** 2
    if v1 == 0 and v2 == 0:
        return float(df1 + df2)
    return float(((v1 + v2) ** 2) / ((v1 ** 2) / df1 + (v2 ** 2) / df2))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verdict_files = sorted(E2_DIR.glob("*_verdict.json"))
    motif_files = sorted(E2_DIR.glob("*_motif.json"))
    assert len(verdict_files) == 166, f"Expected 166 verdict files, got {len(verdict_files)}"
    assert len(motif_files) == 64, f"Expected 64 motif files, got {len(motif_files)}"

    # 1. Halves across 166 verdict files
    halves_flips = []
    halves_by_fam = {}
    halves_by_n = {}
    k1_halves_mismatches = 0
    for vf in verdict_files:
        d = json.loads(vf.read_text(encoding="utf-8"))
        tag = d["tag"]
        fam = family_of(tag)
        nw = int(d["n_windows"])
        h = d["halves"]
        diff = abs(float(h["r1"]) - float(h["r2"]))
        se1, se2, se_diff = float(h["se1"]), float(h["se2"]), float(h["se_diff"])
        stored = bool(h["agree"])
        # K1: threshold 2.0
        recomp_2 = bool(diff <= 2.0 * se_diff)
        if recomp_2 != stored:
            k1_halves_mismatches += 1
        nu = welch_satterthwaite_dof(se1, se2, nw)
        tcrit = float(stats.t.ppf(0.975, df=nu))
        t_agree = bool(diff <= tcrit * se_diff)
        flipped = t_agree != stored

        halves_by_fam.setdefault(fam, {"total": 0, "stored_true": 0, "t_true": 0, "flips": 0})
        halves_by_fam[fam]["total"] += 1
        halves_by_fam[fam]["stored_true"] += int(stored)
        halves_by_fam[fam]["t_true"] += int(t_agree)
        halves_by_fam[fam]["flips"] += int(flipped)

        halves_by_n.setdefault(str(nw), {"total": 0, "flips": 0})
        halves_by_n[str(nw)]["total"] += 1
        halves_by_n[str(nw)]["flips"] += int(flipped)

        if flipped:
            halves_flips.append({
                "tag": tag, "family": fam, "n_windows": nw,
                "stored": stored, "t_agree": t_agree, "nu": nu, "tcrit": tcrit,
                "diff": diff, "2se": 2.0 * se_diff, "tse": tcrit * se_diff,
            })

    assert k1_halves_mismatches == 0, f"K1 halves mismatches: {k1_halves_mismatches}"

    # 2. crossing_2se across 64 motif files (all n_windows = 5)
    t_crit_4 = float(stats.t.ppf(0.975, df=4))  # 2.7764451
    cross_flips = []
    cross_by_fam = {}
    k1_cross_mismatches = 0
    for mf_path in motif_files:
        d = json.loads(mf_path.read_text(encoding="utf-8"))
        tag = d["tag"]
        fam = family_of(tag)
        sc = d["sum_over_cells"]["scores"]["image"]
        assert int(sc["n_windows"]) == 5, f"Unexpected n_windows={sc['n_windows']} in {tag}"
        ab = np.asarray(sc["alpha_beta_profile"], dtype=np.float64)
        gm = np.asarray(sc["gamma_profile"], dtype=np.float64)
        se = np.asarray(sc["diff_se"], dtype=np.float64)
        dlt = ab - gm
        stored = bool(sc["crossing_2se"])
        recomp_2 = bool(dlt[0] < -2.0 * se[0] and dlt[-1] > 2.0 * se[-1])
        if recomp_2 != stored:
            k1_cross_mismatches += 1
        t_cross = bool(dlt[0] < -t_crit_4 * se[0] and dlt[-1] > t_crit_4 * se[-1])
        flipped = t_cross != stored

        cross_by_fam.setdefault(fam, {"total": 0, "stored_true": 0, "t_true": 0, "flips": 0})
        cross_by_fam[fam]["total"] += 1
        cross_by_fam[fam]["stored_true"] += int(stored)
        cross_by_fam[fam]["t_true"] += int(t_cross)
        cross_by_fam[fam]["flips"] += int(flipped)

        if flipped:
            cross_flips.append({
                "tag": tag, "family": fam,
                "stored": stored, "t_cross": t_cross,
                "dlt_top": float(dlt[0]), "se_top": float(se[0]),
                "dlt_bot": float(dlt[-1]), "se_bot": float(se[-1]),
            })

    assert k1_cross_mismatches == 0, f"K1 crossing mismatches: {k1_cross_mismatches}"

    summary = {
        "schema": "jomission.t_sens.v1",
        "seal": "docs/laminar_motif/SEAL_T_SENS.md",
        "known_answer": {"K1_halves_mismatches": 0, "K1_crossing_mismatches": 0, "all_pass": True},
        "halves": {
            "n_files": len(verdict_files),
            "n_flips": len(halves_flips),
            "by_family": halves_by_fam,
            "by_n_windows": halves_by_n,
            "flips": halves_flips,
        },
        "crossing_2se": {
            "n_files": len(motif_files),
            "t_crit_df4": t_crit_4,
            "n_flips": len(cross_flips),
            "unrecoverable_n9_count": 3,
            "by_family": cross_by_fam,
            "flips": cross_flips,
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    lines = [
        "# Receipt: Test 5 `t_sens` — Small-Sample $t$-Quantile Sensitivity (2026-12-04)",
        "",
        "Seal `docs/laminar_motif/SEAL_T_SENS.md` governs. Stored verdicts unchanged.",
        "",
        "- **K1:** Threshold `2.0` reproduces `166/166` `halves` calls and `64/64` `crossing_2se` calls with `0` mismatches.",
        f"- **`halves` (Welch--Satterthwaite, 166 verdict files):** **{len(halves_flips)} / 166** calls flip (all `False -> True` under wider $t$-quantiles).",
        f"- **`crossing_2se` ($t_{{0.975,4}} = {t_crit_4:.4f}$, 64 motif files):** **{len(cross_flips)} / 64** calls flip (all `True -> False` under stricter $2.776\\,\\text{{SE}}$; 3 `n_windows=9` runs lack motif/npz files and are unrecoverable).",
        "",
        "## `halves` by family",
        "| Family | Total | Stored True | $t$ True | Flips |",
        "|---|---|---|---|---|",
    ]
    for fam, d in sorted(halves_by_fam.items()):
        lines.append(f"| {fam} | {d['total']} | {d['stored_true']} | {d['t_true']} | {d['flips']} |")
    lines += [
        "",
        "## `crossing_2se` by family",
        "| Family | Total | Stored True | $t$ True | Flips |",
        "|---|---|---|---|---|",
    ]
    for fam, d in sorted(cross_by_fam.items()):
        lines.append(f"| {fam} | {d['total']} | {d['stored_true']} | {d['t_true']} | {d['flips']} |")
    RECEIPT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"T_SENS_PASS: halves_flips={len(halves_flips)}/166, crossing_flips={len(cross_flips)}/64")
    return 0


if __name__ == "__main__":
    sys.exit(main())
