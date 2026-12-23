"""Offline Phase 6 verification demo script (read-only over sealed JSONs and PDFs)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    lansa_json = json.loads((ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase6_kinetics_and_joint_v1.json").read_text(encoding="utf-8"))
    fix_json = json.loads((ROOT / "results" / "fixation_boat" / "fixation_glo_phase6_2025_v1.json").read_text(encoding="utf-8"))
    eph_json = json.loads((ROOT / "results" / "lansa_divergence" / "ephaptic_functional_utility_v1.json").read_text(encoding="utf-8"))

    assert lansa_json["max_kirchhoff_err"] < 1e-12
    assert fix_json["seed_2026_locked"] is True and fix_json["omissions_excluded"] is True
    assert eph_json["independent_opt_J_star_frontier"]["alpha_0.0"]["d_prime"] > 1.8

    for p in (
        ROOT / "paper" / "_archive" / "jomission_lansa_v3_herrera" / "main.pdf",
        ROOT / "paper" / "_archive" / "jomission_fixation_glo_v1" / "main.pdf",
    ):
        assert p.exists() and p.stat().st_size > 100_000, f"Missing or empty {p}"

    print("DEMO_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
