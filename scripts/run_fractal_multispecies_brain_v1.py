"""Run Contest 4 Brick 0: Real biophysical multi-region AdEx fractal JDNA brains on jaxfne==0.5.19."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.integrated.fractal_multi_species import run_fractal_multispecies_benchmark

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "integrated_city" / "fractal_multispecies_brain_v1.json"


def main() -> None:
    res = run_fractal_multispecies_benchmark(sim_ms=300.0)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    inv = res["within_region_invariance"]
    print(
        f"FRACTAL_BRAIN_DONE elapsed={res['elapsed_s']:.2f}s "
        f"invariance={inv['exact_within_region_invariance']} ({inv['region0_d3_synapses']} syn) "
        f"zero_ov={res['all_zero_overflows']} fin={res['all_finite']}"
    )
    for sp, dmap in res["species_4region_simulations"].items():
        for dk, e in dmap.items():
            print(
                f"  {sp:8s} {dk}: {e['n_cells']:4d} cells, {e['n_synapses']:6d} syn, "
                f"{e['genome_bytes']}B ({e['bytes_per_neuron']:.3f} B/n), "
                f"E={e['rates_hz']['E']:.2f} PV={e['rates_hz']['PV']:.2f} "
                f"SOM={e['rates_hz']['SOM']:.2f} VIP={e['rates_hz']['VIP']:.2f} Hz, "
                f"FF={e['e_fano_50ms']:.2f} ov={e['overflow_spikes']}"
            )


if __name__ == "__main__":
    main()
