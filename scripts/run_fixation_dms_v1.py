"""Run Fixation-DMS v1 benchmark on fresh DMS_DEV_SEEDS_8 seeds."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.fixation_dms.dms_v1 import run_dms_v1

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "fixation_dms" / "fixation_dms_v1.json"


def main() -> None:
    res = run_dms_v1()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"DMS_V1_DONE elapsed={res['elapsed_s']:.2f}s")
    for arm, d in res["arms"].items():
        print(
            f"  {arm}: AUC={d['roc_auc_mean']:.3f} (shuf={d['shuffled_roc_auc_mean']:.3f}) "
            f"acc={d['delay_decode_acc_mean']:.3f} PFC_E={d['pfc_mean_e_hz']:.2f}"
        )


if __name__ == "__main__":
    main()
