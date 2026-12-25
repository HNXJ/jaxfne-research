"""Run Fixation-OGLO 7-area Stage 6f on OGLO_7AREA_DEV_8."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.fixation_oglo.oglo_7area_stage6f import run_oglo_7area_stage6f
from jomission.harness.seals import check_unsealed_overwrite

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "fixation_oglo" / "fixation_oglo_7area_stage6f_v1.json"


def main() -> None:
    check_unsealed_overwrite(OUT_PATH)
    res = run_oglo_7area_stage6f()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"OGLO_6F_DONE elapsed={res['elapsed_s']:.2f}s "
        f"all_m4_holm_lt_0p05={res['all_m4_holm_lt_0p05']} "
        f"all_m4_positive_and_holm_lt_0p05={res['all_m4_positive_and_holm_lt_0p05']} -> {OUT_PATH}"
    )
    for name, d in res["arms"].items():
        print(
            f"  {name}: T_hat={d['t_hat_mean_s']:.3f}s ({d['t_hat_rel_bias_pct']:+.2f}%) "
            f"sel={d['selectivity_mean']:+.3f} O_del={d['pfc_o_temp_delay_hz_mean']:+.2f} "
            f"O_ident={d['pfc_o_ident_hz_mean']:+.2f}Hz PFC={d['p4_intact_pfc_e_hz_mean']:.2f}Hz"
        )
    print(
        f"  holm_p_sf_m4={res['holm_p_sf_m4']} "
        f"aug2x_diff={res['aug2x_t_hat_diff_s']:.5f}s dt_diff={res['dt_conv_t_hat_diff_s']:.5f}s"
    )


if __name__ == "__main__":
    main()
