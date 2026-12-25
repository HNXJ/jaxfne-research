"""Run Fixation-FourGLO v2 (OCMA Automata Round 2)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.fixation_fourglo.fourglo_v2 import run_fourglo_v2
from jomission.harness.seals import check_unsealed_overwrite

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "fixation_fourglo" / "fixation_fourglo_v2.json"


def main() -> None:
    check_unsealed_overwrite(OUT_PATH)
    res = run_fourglo_v2()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"FOURGLO_V2_DONE elapsed={res['elapsed_s']:.2f}s m4_pass={res['all_m4_holm_lt_0p05']} -> {OUT_PATH}")
    for name, a in res["arms"].items():
        ef = a["effects_hz"]
        print(f"  [{name}] SSA={ef['pure_ssa_V1']:+.3f} LO={ef['expected_change_LO_V1']:+.3f} GO_rep={ef['global_repeat_GO_PFC']:+.3f} GO_nov={ef['novel_identity_GO_PFC']:+.3f} PFC={a['admissibility']['pfc_mean_e_hz']:.2f}Hz")


if __name__ == "__main__":
    main()
