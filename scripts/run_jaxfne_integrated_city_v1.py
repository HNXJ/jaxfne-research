"""Run District 0-2 jaxfne-integrated city benchmark (MEG/EEG/LFP/SPK + pharmacology)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.integrated.city_benchmarks import run_integrated_city_v1_benchmark

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "integrated_city" / "jaxfne_integrated_city_v1.json"


def main() -> None:
    res = run_integrated_city_v1_benchmark()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    inv = res["invariants"]
    print(f"INTEGRATED_CITY_V1_DONE elapsed={res['elapsed_s']:.2f}s all_physics_pass={inv['all_physics_pass']}")
    print(f"  zero_dose_exact={inv['all_zero_dose_exact']} radial_meg_null={inv['radial_meg_vs_eeg']['max_abs_meg_radial_T_per_Am']:.2e}")
    print(f"  pk_closed_rel_err={inv['pk_closed_mass_balance']['relative_mass_balance_error']:.2e}")
    print(f"  qualitative={res['qualitative_checks']}")


if __name__ == "__main__":
    main()
