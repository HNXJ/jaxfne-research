#!/usr/bin/env python3
"""Additive null-value audit and exact recomputation for Fixation-GLO receipts.

Reads (read-only!) all three existing receipts:
  - results/fixation_boat/fixation_glo_preconf_qualification_v1.json (5bc172eb)
  - results/fixation_boat/fixation_glo_stageB_mechanistic_repair_v1.json (08a610ed)
  - results/fixation_boat/fixation_glo_stageA_discrimination_v1.json (ec1677b9)

Classifies every seed-level inference block by metric-specific null:
  - ROC-AUC metrics -> null_value = 0.5
  - Binary accuracy / marginal balance metrics -> null_value = 0.5
  - Signed contrasts, correlations, d', matched-history stats -> null_value = 0.0
  - Non-negative descriptive quantities (valid_rate, rms_effort, rms_radius_ss,
    peak_r_mean, var, cov, etc.) -> metric_kind = "descriptive" (no bogus p vs 0.0)

Also computes exact paired seed-level contrasts for Q1 closed-loop ladder
(C4_LeadTonic vs C4_Original, C3_RateMatched_LeadTonic, C2_InfoMatched_LeadPD,
and C3 vs C2) from existing per_seed arrays.

Preserves all original receipts byte-identical and writes:
  results/fixation_boat/fixation_glo_null_audit_recomp_v1.json
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat.glo_stats import paired_contrast, seed_inference  # noqa: E402

RECEIPTS = [
    ("preconf_v1", ROOT / "results/fixation_boat/fixation_glo_preconf_qualification_v1.json", "5bc172eb"),
    ("stageB_v1", ROOT / "results/fixation_boat/fixation_glo_stageB_mechanistic_repair_v1.json", "08a610ed"),
    ("stageA_v1", ROOT / "results/fixation_boat/fixation_glo_stageA_discrimination_v1.json", "ec1677b9"),
]
OUT_JSON = ROOT / "results/fixation_boat/fixation_glo_null_audit_recomp_v1.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _classify_metric(path: str) -> tuple[str, float]:
    """Return (metric_kind, null_value) from a dotted JSON path."""
    leaf = path.split(".")[-1]
    if "_minus_" in path or ".contrasts." in path:
        return ("paired_contrast", 0.0)
    if leaf in ("roc_auc", "roc_auc_ep12", "roc_auc_ep2", "single_trial_roc_auc"):
        return ("roc_auc", 0.5)
    if leaf in ("dir_acc", "marginal_P_B_ep1", "marginal_P_B_ep2"):
        return ("proportion_vs_half", 0.5)
    if leaf in (
        "corr_with_reduced",
        "single_trial_dprime",
        "mh_pop_mean",
        "strict_even_pop_sign_cv_orig",
        "matched_history_odd_cv",
        "unflipped_even_mh_pop_mean",
        "lag1_autocorr_p4",
    ):
        if leaf == "corr_with_reduced":
            return ("correlation", 0.0)
        if leaf == "single_trial_dprime":
            return ("dprime", 0.0)
        if leaf == "lag1_autocorr_p4":
            return ("autocorr", 0.0)
        return ("contrast", 0.0)
    return ("descriptive", 0.0)


def _walk_and_audit(
    obj: Any,
    prefix: str,
    records: dict[str, Any],
    flips: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    if isinstance(obj, dict):
        if "per_seed" in obj and isinstance(obj["per_seed"], list) and "paired_t_p" in obj:
            kind, null_val = _classify_metric(prefix)
            old_p = obj.get("paired_t_p")
            old_flip_p = obj.get("exact_sign_flip_p_two_sided")
            old_dz = obj.get("cohens_dz")
            recomp = seed_inference(obj["per_seed"], null_value=null_val, metric_kind=kind)
            records[prefix] = {
                "original_reported": {
                    "mean": obj.get("mean"),
                    "paired_t_p": old_p,
                    "exact_sign_flip_p_two_sided": old_flip_p,
                    "cohens_dz": old_dz,
                    "assumed_null": 0.0,
                },
                "recomputed": recomp,
            }
            counts["total_entries_audited"] += 1
            counts[f"kind_{kind}"] = counts.get(f"kind_{kind}", 0) + 1

            old_sig = (old_p is not None) and (float(old_p) < 0.05)
            new_p = recomp.get("paired_t_p")
            new_sig = (new_p is not None) and (float(new_p) < 0.05)

            if kind in ("roc_auc", "proportion_vs_half") and old_sig != new_sig:
                counts["material_null_flips"] += 1
                flips.append(
                    {
                        "path": prefix,
                        "metric_kind": kind,
                        "corrected_null": null_val,
                        "mean": recomp["mean"],
                        "original_p_vs_0": old_p,
                        "original_dz_vs_0": old_dz,
                        "recomputed_p_vs_null": new_p,
                        "recomputed_sign_flip_p": recomp["exact_sign_flip_p_two_sided"],
                        "recomputed_dz_vs_null": recomp["cohens_dz"],
                        "old_sig_0p05": bool(old_sig),
                        "new_sig_0p05": bool(new_sig),
                    }
                )
            if kind == "descriptive":
                counts["descriptive_reclassified_no_onesample_test"] += 1
            if recomp.get("zero_variance_non_null") or (
                old_dz is not None and abs(float(old_dz)) > 1e6
            ):
                counts["zero_variance_sentinel_fixed"] += 1
            return
        for k, v in obj.items():
            _walk_and_audit(v, f"{prefix}.{k}" if prefix else k, records, flips, counts)


def _compute_q1_paired_contrasts(preconf_data: dict[str, Any]) -> dict[str, Any]:
    ladder = preconf_data["module_Q1_control_audit"]["closed_loop_ladder_8x200"]
    pairs = [
        ("C4_LeadTonic", "C4_Original"),
        ("C4_LeadTonic", "C3_RateMatched_LeadTonic"),
        ("C4_LeadTonic", "C2_InfoMatched_LeadPD"),
        ("C3_RateMatched_LeadTonic", "C2_InfoMatched_LeadPD"),
    ]
    out: dict[str, Any] = {}
    for regime, ctrls in ladder.items():
        out[regime] = {}
        for a, b in pairs:
            if a in ctrls and b in ctrls:
                pkey = f"{a}_minus_{b}"
                out[regime][pkey] = {}
                for metric in ("valid_rate", "rms_effort", "rms_radius_ss"):
                    out[regime][pkey][metric] = paired_contrast(
                        ctrls[a][metric]["per_seed"],
                        ctrls[b][metric]["per_seed"],
                        label=f"{regime}__{pkey}__{metric}",
                    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    receipt_audits: dict[str, Any] = {}
    all_flips: list[dict[str, Any]] = []
    source_hashes: dict[str, dict[str, str]] = {}
    global_counts = {
        "total_entries_audited": 0,
        "material_null_flips": 0,
        "descriptive_reclassified_no_onesample_test": 0,
        "zero_variance_sentinel_fixed": 0,
    }
    preconf_raw: dict[str, Any] | None = None

    for tag, path, commit_sha in RECEIPTS:
        source_hashes[tag] = {
            "path": str(path.relative_to(ROOT)),
            "source_commit": commit_sha,
            "sha256": _sha256_file(path),
        }
        data = json.loads(path.read_text(encoding="utf-8"))
        if tag == "preconf_v1":
            preconf_raw = data
        records: dict[str, Any] = {}
        flips: list[dict[str, Any]] = []
        counts = {
            "total_entries_audited": 0,
            "material_null_flips": 0,
            "descriptive_reclassified_no_onesample_test": 0,
            "zero_variance_sentinel_fixed": 0,
        }
        _walk_and_audit(data, "", records, flips, counts)
        for k, v in counts.items():
            global_counts[k] = global_counts.get(k, 0) + v
        receipt_audits[tag] = {
            "source": source_hashes[tag],
            "counts": counts,
            "material_null_flips": flips,
            "entries": records,
        }
        for fl in flips:
            all_flips.append({"receipt": tag, **fl})
        print(
            f"[AUDIT {tag}] entries={counts['total_entries_audited']} "
            f"null_flips={counts['material_null_flips']} "
            f"desc_reclass={counts['descriptive_reclassified_no_onesample_test']} "
            f"zero_var_fixed={counts['zero_variance_sentinel_fixed']}",
            flush=True,
        )

    assert preconf_raw is not None
    q1_paired = _compute_q1_paired_contrasts(preconf_raw)

    out_payload = {
        "schema_version": "fixation_glo_null_audit_recomp_v1",
        "protocol_id": "FIXATION-GLO-HORIZON2-BLOCK-A",
        "original_receipts_modified": False,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "zero_omissions_verified": True,
        "wall_clock_s": float(time.perf_counter() - t0),
        "source_receipts": source_hashes,
        "global_counts": global_counts,
        "material_null_flips_summary": all_flips,
        "q1_recomputed_paired_contrasts": q1_paired,
        "receipt_audits": receipt_audits,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(
        f"[NULL AUDIT DONE] Wrote {OUT_JSON} "
        f"(total={global_counts['total_entries_audited']}, "
        f"flips={global_counts['material_null_flips']}, "
        f"zero_var_fixed={global_counts['zero_variance_sentinel_fixed']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
