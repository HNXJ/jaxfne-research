"""Run Fixation-DMS v2 (OCMA Automata Round 2)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.fixation_dms.dms_v2 import run_dms_v2
from jomission.harness.seals import check_unsealed_overwrite

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "fixation_dms" / "fixation_dms_v2.json"


def main() -> None:
    check_unsealed_overwrite(OUT_PATH)
    res = run_dms_v2()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"DMS_V2_DONE elapsed={res['elapsed_s']:.2f}s m4_pass={res['all_m4_holm_lt_0p05']} -> {OUT_PATH}")
    for name, a in res["arms"].items():
        print(f"  [{name}] acc={a['delay_decode_acc_mean']:.3f} sw_acc={a['switch_trial_acc_mean']:.3f} AUC={a['roc_auc_mean']:.3f} shuf={a['shuffled_roc_auc_mean']:.3f} PFC={a['pfc_mean_e_hz']:.2f}Hz")


if __name__ == "__main__":
    main()
