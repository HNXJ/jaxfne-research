"""Run District 3/4 jaxfne-integrated City v2 (TC-RE, Ketamine NMDA, Multi-Condition FIM)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.integrated.pharmacology_circuit_v2 import run_integrated_city_v2_benchmark

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "integrated_city" / "jaxfne_integrated_city_v2_pharm_tcre_fim.json"


def main() -> None:
    res = run_integrated_city_v2_benchmark()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    inv = res["invariants"]
    qc = res["qualitative_checks"]
    fim = res["fim_rank_analysis"]
    print(f"CITY_V2_DONE elapsed={res['elapsed_s']:.2f}s all_physics_pass={inv['all_physics_pass']}")
    print(f"  propofol_high_dE={qc['propofol_high_delta_e_hz']:+.3f} (suppresses={qc['propofol_high_suppresses_e']})")
    print(
        f"  ketamine_sub_dE={qc['ketamine_subanes_delta_e_hz']:+.3f} vs "
        f"anes_dE={qc['ketamine_anes_delta_e_hz']:+.3f} (disinhib={qc['ketamine_subanes_disinhibits_vs_anes']})"
    )
    print(
        f"  FIM ranks: single={fim['SingleCondition_Baseline_MEG_EEG']['effective_rank']}/4, "
        f"multi_pharm_MEG_EEG={fim['MultiCondition_Pharm_MEG_EEG']['effective_rank']}/4, "
        f"multi_pharm_4mod={fim['MultiCondition_Pharm_4Modality']['effective_rank']}/4"
    )


if __name__ == "__main__":
    main()
