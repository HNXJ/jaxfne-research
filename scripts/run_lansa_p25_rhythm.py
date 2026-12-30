"""LANSA P25, exploratory: does the unchanged 1.75 mm network have a rhythm of its own in the alpha/beta band?

Repeats the base circuit of a finished P25 seed with its stored drive, checks that the stored score comes back, and stores the absolute
field power (network, and single cells without cross-power) and the spectra of the population spike counts. Decided after the P25 maps were seen.
Usage: python scripts/run_lansa_p25_rhythm.py {seed N | collect}
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.signal.windows import dpss

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_lansa_p20_passive_geometry as p20  # noqa: E402
import run_lansa_p21_corrected_depth as p21  # noqa: E402
import run_lansa_p22_corrected_circuit as p22  # noqa: E402
import run_lansa_p25_time_step as p25  # noqa: E402

OUT = ROOT / "results" / "lansa_divergence" / "p25_rhythm"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p25_rhythm_v1.json"
HZ = np.arange(1, 101)
BAND, FLANKS = (HZ >= 20) & (HZ <= 28), ((HZ >= 10) & (HZ <= 15)) | ((HZ >= 35) & (HZ <= 45))


def count_spectrum(spikes, dt_ms):
    """Spectrum of a population's spike count at 1 to 100 Hz, divided by the level of independent Poisson cells (1 = no shared timing)."""
    per_ms = int(round(1 / dt_ms))
    count = spikes.reshape(-1, per_ms, spikes.shape[1]).sum(axis=(1, 2), dtype=np.float64)
    tapers = dpss(1000, 2.0, Kmax=3)
    p = [np.abs(np.fft.rfft(tp * (w - w.mean()))[HZ]) ** 2 for w in count.reshape(-1, 1000) for tp in tapers]
    return np.mean(p, axis=0) / count.mean()


def run_seed(seed):
    import jax

    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE

    stored = json.loads((p25.OUT_DIR / f"seed{seed}.json").read_text(encoding="utf-8"))["arms"]
    sp, kept = p25.p24.build_base(seed)[0], {}
    geo = p22.geometry(sp, seed)
    for dt in p25.STEPS:
        arm = stored[f"base@{dt}"]
        cur, _, spikes = p21.simulate(sp, arm["drive_hz"], seed, dt)
        maps = p21.cell_sums(geo, p21.taper_spectra(cur), depth=p22.DEPTH, cap=True, length_scale=1.0)
        for o in p20.OPERATORS:
            v = maps[("network", o, "pia")]
            again = p21.score((v / v.max(axis=1, keepdims=True)).mean(axis=0))
            if abs(again["r_ab"] - arm["scores"][o]["r_ab"]) > 1e-3 or abs(again["r_gm40"] - arm["scores"][o]["r_gm40"]) > 1e-3:
                raise SystemExit(f"seed {seed}, step {dt}, {o}: the stored score did not come back: {again}")
            kept.update({f"{dt}/{s}/{o}": maps[(s, o, "pia")].mean(axis=0) for s in ("network", "self")})
        kept.update({f"{dt}/spikes/{pop}": count_spectrum(spikes[:, sl], dt) for pop, sl in sp["pop_slices"].items()})
        print(f"seed {seed} step {dt} repeated", flush=True)
        del cur, spikes, maps
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"seed{seed}.npz", **{k: v.astype(np.float32) for k, v in kept.items()})


def collect():
    runs = [np.load(OUT / f"seed{s}.npz") for s in p25.SEEDS]
    out = {"study": "LANSA-P25-Rhythm", "status": "exploratory", "seeds": p25.SEEDS, "steps_ms": p25.STEPS, "band_hz": [20, 28], "flanks_hz": [[10, 15], [35, 45]]}
    pops = [k.split("/")[2] for k in runs[0].files if k.startswith("0.2/spikes/")]
    f = p20.FREQS
    fb, ff = (f >= 20) & (f <= 28), ((f >= 10) & (f <= 15)) | ((f >= 35) & (f <= 45))
    for dt in p25.STEPS:
        row = {"spikes": {}, "field": {}}
        for pop in pops:
            s = np.array([r[f"{dt}/spikes/{pop}"] for r in runs])
            row["spikes"][pop] = {"mean_spectrum": s.mean(axis=0).round(3).tolist(), "band_over_flanks": p25.summary(s[:, BAND].mean(axis=1) / s[:, FLANKS].mean(axis=1)),
                                  "peak_hz_10_45": [int(HZ[(HZ >= 10) & (HZ <= 45)][x[(HZ >= 10) & (HZ <= 45)].argmax()]) for x in s]}
        for src in ("network", "self"):
            for o in p20.OPERATORS:
                p = np.array([r[f"{dt}/{src}/{o}"] for r in runs])
                for name, rows in (("superficial", p20.SUP), ("middle", ~(p20.SUP | p20.DEEP)), ("deep", p20.DEEP)):
                    m = p[:, rows].mean(axis=1)
                    row["field"][f"{src}/{o}/{name}"] = {"mean_power": m.mean(axis=0).tolist(), "band_over_flanks": p25.summary(m[:, fb].mean(axis=1) / m[:, ff].mean(axis=1))}
        out[str(dt)] = row
    out["field_hz"] = f.tolist()
    OUT_JSON.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for dt in p25.STEPS:
        for kind, sel in (("spikes", pops), ("field", [k for k in out[str(dt)]["field"]])):
            for k in sel:
                q = out[str(dt)][kind][k]
                print(dt, kind, k, f"{q['band_over_flanks']['mean']:.2f} [{q['band_over_flanks']['lo']:.2f}, {q['band_over_flanks']['hi']:.2f}]", q.get("peak_hz_10_45", ""))


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        run_seed(int(sys.argv[2]))
    else:
        collect()
