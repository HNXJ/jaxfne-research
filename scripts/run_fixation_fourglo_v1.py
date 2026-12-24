"""Run Fixation-FourGLO v1 benchmark on fresh FOURGLO_DEV_SEEDS_8 seeds."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.fixation_fourglo.fourglo_v1 import run_fourglo_v1

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "fixation_fourglo" / "fixation_fourglo_v1.json"


def main() -> None:
    res = run_fourglo_v1()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"FOURGLO_V1_DONE elapsed={res['elapsed_s']:.2f}s")
    for arm, d in res["arms"].items():
        c = d["contrasts_m4"]
        print(
            f"  {arm}: SSA={c['pure_ssa_V1_AAAA_minus_ABCD']['mean']:+.3f} "
            f"LO={c['expected_change_LO_V1_AAAB_minus_ABCD']['mean']:+.3f} "
            f"GO_rep={c['global_repeat_GO_PFC_AAAA_minus_AAAB']['mean']:+.3f} "
            f"GO_nov={c['novel_identity_GO_PFC_AAAC_minus_AAAB']['mean']:+.3f}"
        )


if __name__ == "__main__":
    main()
