#!/usr/bin/env python3
"""Fail-closed prospective confirmation runner for SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.

STRICTLY REFUSES to execute reserved confirmation seeds 9901..9930 unless:
  1. ``--owner-authorized-sha`` is supplied (40 hex chars);
  2. It matches ``git rev-parse HEAD``;
  3. It matches a signed, non-placeholder ``Authorized Commit SHA:`` in the spec;
  4. The target immutable receipt path does not already exist.

Use ``--dry-run-check`` to verify spec SHA-256, seed disjointness, budgets, and
fail-closed refusal behavior WITHOUT executing any confirmation seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from jomission.biophysics_identifiability import git_head

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "docs" / "programme" / "SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md"
RECEIPT_PATH = REPO_ROOT / "results" / "biophysics" / "biophys_oed2_prospective_confirm_v1.json"

SEEDS_HC1 = list(range(9901, 9911))
SEEDS_HC2 = list(range(9911, 9921))
SEEDS_HC3 = list(range(9921, 9931))
ALL_CONFIRM_SEEDS = SEEDS_HC1 + SEEDS_HC2 + SEEDS_HC3
DEV_SEED_RANGE = set(range(9301, 9900))


def _spec_sha256() -> str:
    return hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()


def _parse_signed_sha(spec_text: str) -> str | None:
    m = re.search(r"Authorized Commit SHA:\**\s*`([0-9a-f]{40})`", spec_text)
    return m.group(1) if m else None


def check_authorization_gate(owner_sha: str | None) -> tuple[bool, str]:
    if not owner_sha or not re.fullmatch(r"[0-9a-f]{40}", owner_sha):
        return False, "REFUSED: --owner-authorized-sha missing or not a 40-char lowercase hex SHA."
    head_sha = git_head(REPO_ROOT)
    if owner_sha != head_sha:
        return False, f"REFUSED: --owner-authorized-sha ({owner_sha[:8]}) != HEAD ({head_sha[:8]})."
    signed = _parse_signed_sha(SPEC_PATH.read_text())
    if signed is None:
        return False, "REFUSED: SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md is UNSIGNED (placeholder SHA)."
    if signed != owner_sha:
        return False, f"REFUSED: spec signed SHA ({signed[:8]}) != --owner-authorized-sha ({owner_sha[:8]})."
    if RECEIPT_PATH.exists():
        return False, f"REFUSED: immutable receipt already exists at {RECEIPT_PATH}."
    return True, "AUTHORIZED"


def dry_run_check() -> dict[str, object]:
    spec_text = SPEC_PATH.read_text()
    overlap = sorted(set(ALL_CONFIRM_SEEDS) & DEV_SEED_RANGE)
    signed = _parse_signed_sha(spec_text)
    ok_empty, msg_empty = check_authorization_gate(None)
    report = {
        "mode": "dry_run_check_only_zero_seeds_executed",
        "spec_path": str(SPEC_PATH.relative_to(REPO_ROOT)),
        "spec_sha256": _spec_sha256(),
        "spec_signed": signed is not None,
        "head_sha": git_head(REPO_ROOT),
        "n_confirm_seeds": len(ALL_CONFIRM_SEEDS),
        "seed_allocation": {"H-C1": [9901, 9910], "H-C2": [9911, 9920], "H-C3": [9921, 9930]},
        "overlap_with_dev_9301_9899": overlap,
        "budgets_fwd_equiv": {"H-C1": 700, "H-C2": 600, "H-C3_powell": 180},
        "multiplicity": "Holm-Bonferroni (m=3 paired two-sided Wilcoxon, alpha=0.05)",
        "immutable_receipt_exists": RECEIPT_PATH.exists(),
        "fail_closed_without_owner_sha": (not ok_empty),
        "fail_closed_message": msg_empty,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Fail-closed OED-2 prospective confirmation runner.")
    parser.add_argument("--dry-run-check", action="store_true", help="Verify protocol and gate without running seeds.")
    parser.add_argument("--owner-authorized-sha", type=str, default=None, help="Exact 40-char signed commit SHA.")
    args = parser.parse_args()

    if args.dry_run_check:
        rep = dry_run_check()
        print(json.dumps(rep, indent=2))
        if rep["overlap_with_dev_9301_9899"] or not rep["fail_closed_without_owner_sha"]:
            return 2
        return 0

    ok, msg = check_authorization_gate(args.owner_authorized_sha)
    if not ok:
        print(msg, file=sys.stderr)
        return 3

    # Confirmation execution body intentionally gated behind explicit owner signature.
    raise RuntimeError(
        "Owner authorization verified, but execution requires an explicit signed-SHA run turn "
        "(see SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md)."
    )


if __name__ == "__main__":
    raise SystemExit(main())
