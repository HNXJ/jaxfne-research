"""Run Fixation-DMS v5 (subcritical hierarchical WM + dynamic gate) on DMS_DEV_SEEDS_8."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.fixation_dms.dms_v5 import run_dms_v5
from jomission.harness.seals import check_unsealed_overwrite

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "fixation_dms" / "fixation_dms_v5.json"


def main() -> None:
    check_unsealed_overwrite(OUT_PATH)
    res = run_dms_v5()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"DMS_V5_DONE elapsed={res['elapsed_s']:.2f}s "
        f"all_m4_holm_lt_0p05={res['all_m4_holm_lt_0p05']} "
        f"all_m4_positive_and_holm_lt_0p05={res['all_m4_positive_and_holm_lt_0p05']} -> {OUT_PATH}"
    )
    for name, d in res["arms"].items():
        print(
            f"  {name}: acc={d['delay_decode_acc_mean']:.3f} sw_acc={d['switch_trial_acc_mean']:.3f} "
            f"AUC={d['roc_auc_mean']:.3f} shuf={d['shuffled_roc_auc_mean']:.3f} PFC={d['pfc_mean_e_hz']:.2f}Hz"
        )
    print(f"  holm_p_sf_m4={res['holm_p_sf_m4']}")
    print(
        f"  secondary: a3-a2={res['secondary']['a3_da0p5_minus_a2_da0p0']['mean']:+.4f} "
        f"(p_sf={res['secondary']['a3_da0p5_minus_a2_da0p0']['p_sf']:.5f}) "
        f"aug2x_acc_diff={res['secondary']['aug2x_acc_diff']:.5f}"
    )


if __name__ == "__main__":
    main()
