"""Run Fixation-OGLO 7-area Stage 6c (OCMA Automata Round 2)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.fixation_oglo.oglo_7area_stage6c import run_oglo_7area_stage6c
from jomission.harness.seals import check_unsealed_overwrite

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "fixation_oglo" / "fixation_oglo_7area_stage6c_v1.json"


def main() -> None:
    check_unsealed_overwrite(OUT_PATH)
    res = run_oglo_7area_stage6c()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"OGLO_7AREA_STAGE6C_DONE elapsed={res['elapsed_s']:.2f}s m4_pass={res['all_m4_holm_lt_0p05']} -> {OUT_PATH}")
    for name, a in res["arms"].items():
        print(f"  [{name}] T_hat={a['t_hat_mean_s']:.3f}s ({a['t_hat_rel_bias_pct']:+.2f}%) sel={a['selectivity_mean']:+.3f} O_del={a['pfc_o_temp_delay_hz_mean']:+.2f}Hz O_id={a['pfc_o_ident_hz_mean']:+.2f}Hz PFC={a['p4_intact_pfc_e_hz_mean']:.2f}Hz")


if __name__ == "__main__":
    main()
