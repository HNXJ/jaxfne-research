"""PVE-KIN-1 Stage 1 isolated-M execution driver (pilot calibration, V1, and 60-run production sweep).

Enforces:
- jaxfne 0.5.9 (351f6048) via JAXFNE_SITE
- vlix CPU (JAX_PLATFORMS=cpu), edge_delivery=event
- BLAS threads = 1, max_workers <= 11
- outputs stored in gitignored outputs/pve_kin_1_stage1/
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = "/home/hamm/.venvs/jomission058/bin/python"
JAXFNE_SITE = "/mnt/d/repos/_work/_temp_jaxfne_351f6048"
OUT_ROOT = ROOT / "outputs" / "pve_kin_1_stage1"
PILOT_DIR = OUT_ROOT / "pilot"
CALIB_PATH = PILOT_DIR / "calibration.json"

BASE_LAY = "m_iso_kd1_sst15"
PILOT_SEEDS = (901, 902)
PROD_SEEDS = tuple(range(11, 21))
T_S = 8.0
DISCARD_S = 2.0
DT_MS = 0.1
MAX_WORKERS_CAP = 11

ARM_SPECS = {
    "Ref_isoM": BASE_LAY,
    "A1_tau4p5_Q40": f"{BASE_LAY}_pveM4p5",
    "A2_tau3p0_Q40": f"{BASE_LAY}_pveM3p0",
    "W1_tau8_Q22p5": f"{BASE_LAY}_wpeM0p5625",
    "C1_delay1p0": f"{BASE_LAY}_dpveM1p0",
    "B0_pv_ctrl": BASE_LAY,
}
CAL_ARMS = ("A1_tau4p5_Q40", "A2_tau3p0_Q40", "W1_tau8_Q22p5", "C1_delay1p0")


def fmt_ipv_token(val: float) -> str:
    if abs(val) < 1e-9:
        return ""
    rounded = round(val, 2)
    s = f"{abs(rounded):g}".replace(".", "p")
    return f"_ipvMm{s}" if rounded < 0 else f"_ipvM{s}"


def arm_layout(arm: str, ipv_m: float) -> str:
    base = ARM_SPECS[arm]
    return f"{base}{fmt_ipv_token(ipv_m)}"


def _run_one(seed: int, tag: str, lay: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_p = out_dir / f"{tag}.npz"
    json_p = out_dir / f"{tag}.json"
    if npz_p.is_file() and json_p.is_file():
        me_hz = _validate_run(tag, out_dir)
        return {"tag": tag, "skipped": True, "rc": 0, "M_E_hz": round(me_hz, 4)}
    env = os.environ.copy()
    env.update(
        {
            "JAXFNE_SITE": JAXFNE_SITE,
            "JAXFNE_EDGE_DELIVERY": "event",
            "JAX_PLATFORMS": "cpu",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "RUN_E2_OUT_DIR": str(out_dir),
        }
    )
    cmd = [PY, "-u", str(ROOT / "scripts" / "run_e2_stack.py"), str(seed), str(T_S), tag, lay]
    log_p = out_dir / f"{tag}.log"
    t0 = time.time()
    with log_p.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    if proc.returncode != 0 or not (npz_p.is_file() and json_p.is_file()):
        tail = log_p.read_text(encoding="utf-8", errors="ignore")[-800:]
        raise RuntimeError(f"Run {tag} failed (rc={proc.returncode}):\n{tail}")
    me_hz = _validate_run(tag, out_dir)
    return {"tag": tag, "skipped": False, "rc": 0, "wall_s": round(dt, 2), "M_E_hz": round(me_hz, 4)}


def _run_wave(jobs: list[tuple[int, str, str, Path]], workers: int) -> list[dict]:
    w = min(max(1, workers), MAX_WORKERS_CAP, len(jobs))
    results = []
    with ThreadPoolExecutor(max_workers=w) as ex:
        futs = {ex.submit(_run_one, s, t, l, d): t for s, t, l, d in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            print(json.dumps(res), flush=True)
            results.append(res)
    return results


def _validate_run(tag: str, out_dir: Path) -> float:
    """Validate provenance + stop states (0.1 <= M_E <= 100 Hz, finite arrays) and return M_E firing rate."""
    rec = json.loads((out_dir / f"{tag}.json").read_text(encoding="utf-8"))
    if rec.get("jaxfne_version") != "0.5.9":
        raise RuntimeError(f"{tag}: jaxfne_version={rec.get('jaxfne_version')} != 0.5.9")
    if rec.get("edge_delivery") != "event":
        raise RuntimeError(f"{tag}: edge_delivery={rec.get('edge_delivery')} != 'event'")
    if rec.get("jax_devices") != ["cpu:0"]:
        raise RuntimeError(f"{tag}: jax_devices={rec.get('jax_devices')} != ['cpu:0']")
    if rec.get("git_dirty"):
        raise RuntimeError(f"{tag}: git_dirty is True")
    with np.load(out_dir / f"{tag}.npz") as z:
        for arr_k in ("counts", "g_nS", "lfp_pA"):
            arr = z[arr_k]
            if not np.isfinite(arr).all():
                raise RuntimeError(f"{tag}: non-finite values in {arr_k}")
        counts = z["counts"]
        keys = [str(k) for k in z["block_keys"]]
    i0 = int(round(DISCARD_S * 1000.0 / DT_MS))
    idx_e = keys.index("M_E")
    n_e = int(rec["sizes"]["M"]["E"])
    dur_s = (counts.shape[0] - i0) * (DT_MS / 1000.0)
    me_hz = float(counts[i0:, idx_e].sum() / (n_e * dur_s))
    if me_hz < 0.1 or me_hz > 100.0:
        raise RuntimeError(f"{tag}: stop state M_E={me_hz:.4f} Hz outside [0.1, 100.0] Hz")
    return me_hz


def _pilot_mean_rate(arm: str, ipv_m: float, out_dir: Path, workers: int) -> tuple[float, dict[int, float]]:
    tok = fmt_ipv_token(ipv_m).lstrip("_") or "ipvM0"
    jobs = [(s, f"pilot_{arm}_{tok}_s{s}", arm_layout(arm, ipv_m), out_dir) for s in PILOT_SEEDS]
    _run_wave(jobs, workers)
    rates = {s: _validate_run(f"pilot_{arm}_{tok}_s{s}", out_dir) for s in PILOT_SEEDS}
    return float(np.mean(list(rates.values()))), rates


def run_pilot(workers: int) -> dict:
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    # Wave 1: Ref_isoM + 4 experimental arms at ipvM = 0 across s901, s902 (10 runs)
    wave1 = [(s, f"pilot_{arm}_ipvM0_s{s}", arm_layout(arm, 0.0), PILOT_DIR)
             for arm in ("Ref_isoM",) + CAL_ARMS for s in PILOT_SEEDS]
    _run_wave(wave1, workers)
    ref_rates = {s: _validate_run(f"pilot_Ref_isoM_ipvM0_s{s}", PILOT_DIR) for s in PILOT_SEEDS}
    ref_mean = float(np.mean(list(ref_rates.values())))
    print(f"PILOT Ref_isoM mean M_E = {ref_mean:.4f} Hz ({ref_rates})", flush=True)

    cal: dict[str, dict] = {
        "Ref_isoM": {"ipvM_pA": 0.0, "mean_M_E_hz": ref_mean, "per_seed_hz": ref_rates, "rel_diff": 0.0}
    }
    for arm in CAL_ARMS:
        r0_seeds = {s: _validate_run(f"pilot_{arm}_ipvM0_s{s}", PILOT_DIR) for s in PILOT_SEEDS}
        r0 = float(np.mean(list(r0_seeds.values())))
        rel0 = (r0 - ref_mean) / ref_mean
        if abs(rel0) <= 0.05:
            cal[arm] = {"ipvM_pA": 0.0, "mean_M_E_hz": r0, "per_seed_hz": r0_seeds, "rel_diff": rel0}
            print(f"PILOT {arm}: ipvM=0.0 pA already within +-5% ({r0:.4f} Hz, {rel0:+.2%})", flush=True)
            continue

        # Higher ipvM -> more PV firing -> lower M_E; lower ipvM -> higher M_E.
        x_lo, y_lo = 0.0, r0
        step = 30.0 if r0 > ref_mean else -30.0
        x_hi = step
        y_hi, y_hi_seeds = _pilot_mean_rate(arm, x_hi, PILOT_DIR, workers)
        bracketed = (y_lo - ref_mean) * (y_hi - ref_mean) <= 0
        for _ in range(12):
            if bracketed:
                break
            x_lo, y_lo = x_hi, y_hi
            next_x = x_hi + step * 1.5
            if abs(next_x) > 500.0:
                if abs(x_hi) == 500.0:
                    break
                next_x = 500.0 if step > 0 else -500.0
            x_hi = next_x
            y_hi, y_hi_seeds = _pilot_mean_rate(arm, x_hi, PILOT_DIR, workers)
            bracketed = (y_lo - ref_mean) * (y_hi - ref_mean) <= 0
        if not bracketed:
            raise RuntimeError(f"PILOT {arm}: failed to bracket {ref_mean:.3f} Hz within |ipvM| <= 500 pA")

        best_x, best_y, best_seeds = x_hi, y_hi, y_hi_seeds
        for _ in range(6):
            if abs(best_y - ref_mean) / ref_mean <= 0.05:
                break
            if abs(y_hi - y_lo) > 1e-6:
                x_new = x_lo + (ref_mean - y_lo) * (x_hi - x_lo) / (y_hi - y_lo)
            else:
                x_new = 0.5 * (x_lo + x_hi)
            x_new = round(x_new * 2.0) / 2.0
            if x_new == x_lo or x_new == x_hi:
                x_new = round(0.5 * (x_lo + x_hi), 2)
            y_new, y_new_seeds = _pilot_mean_rate(arm, x_new, PILOT_DIR, workers)
            if abs(y_new - ref_mean) < abs(best_y - ref_mean):
                best_x, best_y, best_seeds = x_new, y_new, y_new_seeds
            if (y_lo - ref_mean) * (y_new - ref_mean) <= 0:
                x_hi, y_hi = x_new, y_new
            else:
                x_lo, y_lo = x_new, y_new

        rel = (best_y - ref_mean) / ref_mean
        if abs(rel) > 0.05 or best_y < 0.1 or best_y > 100.0:
            raise RuntimeError(f"PILOT {arm} calibration failed: ipvM={best_x}, M_E={best_y:.4f} Hz ({rel:+.2%})")
        cal[arm] = {"ipvM_pA": best_x, "mean_M_E_hz": best_y, "per_seed_hz": best_seeds, "rel_diff": rel}
        print(f"PILOT {arm}: calibrated ipvM={best_x:+.1f} pA -> M_E={best_y:.4f} Hz ({rel:+.2%})", flush=True)

    # B0_pv_ctrl uses the signed ipvM with largest magnitude among {A1, A2, W1, C1} (tie-break positive)
    b0_ipv = max((cal[a]["ipvM_pA"] for a in CAL_ARMS), key=lambda v: (abs(v), v))
    b0_mean, b0_seeds = _pilot_mean_rate("B0_pv_ctrl", b0_ipv, PILOT_DIR, workers)
    if b0_mean < 0.1 or b0_mean > 100.0:
        raise RuntimeError(f"PILOT B0_pv_ctrl hit stop state: M_E={b0_mean:.4f} Hz at ipvM={b0_ipv}")
    cal["B0_pv_ctrl"] = {
        "ipvM_pA": b0_ipv,
        "mean_M_E_hz": b0_mean,
        "per_seed_hz": b0_seeds,
        "rel_diff": (b0_mean - ref_mean) / ref_mean,
    }
    payload = {"pilot_seeds": list(PILOT_SEEDS), "ref_mean_M_E_hz": ref_mean, "arms": cal}
    CALIB_PATH.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {CALIB_PATH}", flush=True)
    return payload


def _load_calib() -> dict[str, float]:
    doc = json.loads(CALIB_PATH.read_text(encoding="utf-8"))
    return {arm: float(info["ipvM_pA"]) for arm, info in doc["arms"].items()}


def run_v1(workers: int) -> None:
    ipv = _load_calib()
    jobs = [(11, f"pve_kin1_s1_{arm}_s11", arm_layout(arm, ipv[arm]), OUT_ROOT) for arm in ("Ref_isoM", "A1_tau4p5_Q40")]
    _run_wave(jobs, workers)


def run_prod(workers: int) -> None:
    ipv = _load_calib()
    jobs = [
        (s, f"pve_kin1_s1_{arm}_s{s}", arm_layout(arm, ipv[arm]), OUT_ROOT)
        for s in PROD_SEEDS
        for arm in ARM_SPECS
    ]
    _run_wave(jobs, workers)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("pilot", "v1", "prod"), required=True)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS_CAP)
    args = ap.parse_args()
    if args.workers < 1 or args.workers > MAX_WORKERS_CAP:
        raise SystemExit(f"--workers must be in [1, {MAX_WORKERS_CAP}]")
    if args.phase == "pilot":
        run_pilot(args.workers)
    elif args.phase == "v1":
        run_v1(args.workers)
    else:
        run_prod(args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
