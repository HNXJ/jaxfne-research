"""Run Full-CSD 2-Compartment Dendritic Pharmacology v2 Benchmark."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.integrated.dendritic_pharmacology_v2 import (
    DENDRITIC_PHARM_V2_SEEDS,
    run_dendritic_pharmacology_v2_benchmark,
)

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "integrated_city" / "dendritic_pharmacology_v2.json"


def main() -> None:
    t0 = time.perf_counter()
    res = run_dendritic_pharmacology_v2_benchmark(seeds=list(DENDRITIC_PHARM_V2_SEEDS))
    res["elapsed_s"] = float(time.perf_counter() - t0)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(
        f"DENDRITIC_PHARM_V2_DONE elapsed={res['elapsed_s']:.2f}s "
        f"all_passed={res['all_passed']} max_kirch={res['max_kirchhoff_error_nA']:.2e} "
        f"meg_rad={res['radial_meg_eeg_check']['max_abs_meg_radial_T_per_Am']:.2e}"
    )
    for cname, c in res["conditions"].items():
        c2s = c["cross_to_self_full_csd_float32"]
        print(
            f"  [{cname}] E={c['rates_hz']['E']:.2f} PV={c['rates_hz']['PV']:.2f} "
            f"vd={c['mean_v_d_mV']:.2f}mV vs={c['mean_v_s_mV']:.2f}mV "
            f"dip={c['dipole_power_Am2']:.3e} eeg={c['eeg_rms_V']:.3e} meg={c['meg_rms_T']:.3e} "
            f"kErr={c['kirchhoff_error_max_nA']:.1e} c2s_shape={c2s['M_shape']} finite={c2s['all_finite']}"
        )
    print(f"  CHECKS: {res['checks']}")


if __name__ == "__main__":
    main()
