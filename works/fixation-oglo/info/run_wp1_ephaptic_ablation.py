"""Run WP-1 paired CRN unipolar vs. zero-DC diffusive ephaptic ablation on disjoint dev seeds."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from jomission.omission_techtree.ephaptic_ablation import run_wp1_ablation

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_JSON = REPO_ROOT / "works" / "fixation-oglo" / "data" / "techtree_lite_ephaptic_ablation_v1.json"


def main() -> int:
    res = run_wp1_ablation()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} in {res['elapsed_s']:.2f}s")
    for name, arm in res["arms"].items():
        print(
            f"  {name}: {arm['completed_count']}/{arm['n_seeds']} "
            f"err={arm['mean_active_error']['mean']:.4f} "
            f"rate={arm['mean_exc_rate_hz']['mean']:.2f}Hz "
            f"phi={arm['mean_phi_mV_per_ms']['mean']:+.5f}"
        )
    for cname, c in res["paired_contrasts_active_error"].items():
        print(f"  dErr {cname}: {c['mean']:+.4f} [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}] p_sf={c['p_sign_flip_exact']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
