"""LANSA P21, why R0 failed (exploratory: written after R0 was known; no closing rule, no result of P21 changes).

D1. P18's own route (condition S1) on this processor, seeds 1001 to 1003. If it gives P21's centre-probe values, the
    difference from the stored P18 does not come from P21's code; system, processor and package builds stay possible causes.
D2. The column of seed 1002 with five other input draws, everything else as in P21 arm A: the spread of one
    column's scores. The drive is not calibrated again, so that variation is left out.

Usage: python scripts/run_lansa_p21_r0_diagnostic.py
"""
from __future__ import annotations

import json

import numpy as np

import run_lansa_p21_corrected_depth as p21

KEYS = ("r_ab", "r_gm40", "ssim_100")
OUT = p21.OUT_DIR.parent / "lansa_p21_r0_diagnostic_v1.json"
INPUT_DRAWS = (2001, 2002, 2003, 2004, 2005)


def main():
    import jax
    import jaxfne
    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive
    from run_lansa_p7_mechanistic_dissection import _exact_with_map_metrics
    from run_lansa_p8_scientific_closure import _simulate_4490, build_exact_lsa_4490_kernels

    p20 = p21.p20
    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx = np.array([int(np.argmin(np.abs(f_w - q))) for q in p20.FREQS], dtype=np.int64)
    p18 = json.loads(p20.P18_JSON.read_text(encoding="utf-8"))["summary"]["S1_PerSeedWiring_n8"]
    out = {"study": "LANSA-P21-R0-diagnostic", "class": "exploratory", "jaxfne": jaxfne.__version__,
           "backend": jax.default_backend(), "D1": {}, "D2": {}}
    for i, seed in enumerate((1001, 1002, 1003)):
        sp, x, y, z = p21.build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed)
        all_e, kernels, _, _ = build_exact_lsa_4490_kernels(x, y, z, sp, rho_excl_mm=0.030)
        n_e = tuple(int(sp["pop_slices"][f"{lay}_E"].stop - sp["pop_slices"][f"{lay}_E"].start) for lay in p21.em.LAYERS)
        cur = _simulate_4490(sp, calibrate_rate_matched_drive(sp, n_iters=8), all_e, seed, alpha_eph=1.0)[0]
        got = _exact_with_map_metrics(cur, kernels, n_e, idx)["scores_exact"]
        arm = json.loads((p21.OUT_DIR / f"seed{seed}.json").read_text(encoding="utf-8"))["arms"]["A"]
        out["D1"][seed] = {k: {"P18_route_here": float(got[k]), "P21": arm["centre_probe"]["published"]["network/lsa/pia"][k],
                               "P18_stored": p18[k]["values"][i]} for k in KEYS}
        print("D1", seed, out["D1"][seed], flush=True)
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    seed = 1002
    sp = p21.build(seed, 1.0, 0.20)
    drive = json.loads((p21.OUT_DIR / f"seed{seed}.json").read_text(encoding="utf-8"))["arms"]["A"]["drive_hz"]
    geo = p20.draw_geometry(sp["counts"], seed, 20261215)
    for draw in (seed, *INPUT_DRAWS):  # the first repeats P21 and must equal it
        cur, _, _ = p21.simulate(sp, drive, draw, 0.2)
        power = p21.cell_sums(geo, p21.taper_spectra(cur), depth=1.0, cap=False, length_scale=1.0)[("network", "lsa", "pia")]
        mean_map = (power / power.max(axis=1, keepdims=True)).mean(axis=0)
        out["D2"][draw] = {"centre": {k: p21.score(power[0])[k] for k in KEYS}, "seven_probes": {k: p21.score(mean_map)[k] for k in KEYS}}
        if draw == seed:
            stored = json.loads((p21.OUT_DIR / f"seed{seed}.json").read_text(encoding="utf-8"))["arms"]["A"]["centre_probe"]["published"]["network/lsa/pia"]
            assert all(abs(out["D2"][draw]["centre"][k] - stored[k]) < 1e-3 for k in KEYS), "does not repeat P21"
        print("D2", draw, out["D2"][draw], flush=True)
    for view in ("centre", "seven_probes"):
        out[f"D2_{view}_sd"] = {k: float(np.std([out["D2"][d][view][k] for d in out["D2"]], ddof=1)) for k in KEYS}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print({k: v for k, v in out.items() if k.endswith("_sd")})


if __name__ == "__main__":
    main()
