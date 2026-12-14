#!/usr/bin/env python3
"""Block 2 (GDSS P1): Phase 3 NameError repair verification & Part A reproduction audit.

Verifies:
  1. Seal-overwrite guard on scripts/run_fixation_glo_phase3_demand_and_hierarchy.py
     refuses to overwrite sealed results/fixation_boat/fixation_glo_phase3_2025_v1.json.
  2. Minimal smoke test (ep_end=4) runs with 0 NameError, fast_plant_parity < 1e-12,
     and jit_equivalence.bit_identical == True.
  3. Part 0 accounting reconciliation + Part A beta=0.50 (seed 2025+303) and beta=0.05
     (seed 2025+404) reproduction compared side-by-side against sealed
     results/fixation_boat/fixation_glo_phase3_2025_v1.json.

Strictly read-only on sealed fixation_glo_phase3_2025_v1.json.
Outputs: results/fixation_boat/fixation_glo_phase3_repro_audit_v1.json
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_fixation_glo_phase3_demand_and_hierarchy as p3  # noqa: E402

SEALED_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase3_2025_v1.json"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase3_repro_audit_v1.json"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compare_regime(repro: dict[str, Any], sealed: dict[str, Any]) -> dict[str, Any]:
    arms = ["Passive_W0_zero", "Best_Position_only_P", "Learned_T1_B6_spiking", "Matched_Linear_PD_oracle_ref"]
    diffs: dict[str, Any] = {}
    max_abs_diff = 0.0
    for arm in arms:
        arm_diff = {}
        for k in ("acquisition_rate", "valid_reward_rate", "mean_rms_radius_all"):
            v_rep = float(repro[arm][k])
            v_sea = float(sealed[arm][k])
            d = abs(v_rep - v_sea)
            max_abs_diff = max(max_abs_diff, d)
            arm_diff[k] = {"reproduced": v_rep, "sealed": v_sea, "abs_diff": d}
        diffs[arm] = arm_diff
    td_rep = float(repro["temporal_advantage_delta"])
    td_sea = float(sealed["temporal_advantage_delta"])
    max_abs_diff = max(max_abs_diff, abs(td_rep - td_sea))
    diffs["temporal_advantage_delta"] = {
        "reproduced": td_rep,
        "sealed": td_sea,
        "abs_diff": abs(td_rep - td_sea),
    }
    diffs["max_abs_diff"] = max_abs_diff
    return diffs


def main() -> None:
    t0 = time.perf_counter()
    sha_before = _sha256(SEALED_JSON)
    sealed = json.loads(SEALED_JSON.read_text(encoding="utf-8"))

    # 1. Verify seal-overwrite guard
    guard_proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_fixation_glo_phase3_demand_and_hierarchy.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    guard_blocked = guard_proc.returncode != 0 and "Refusing to overwrite sealed artifact" in (
        guard_proc.stderr + guard_proc.stdout
    )
    if not guard_blocked:
        raise RuntimeError(
            f"Seal-overwrite guard failed: rc={guard_proc.returncode}, stderr={guard_proc.stderr}"
        )

    # 2. Populate Part A globals on p3 module (same repair as p3.main)
    pa = p3._import_part_a()
    p3.__dict__.update(pa)

    plant_err = float(pa["_verify_plant_parity"]())
    model = pa["build_dev100"]()
    runner = pa["JitLifRunner"](model)
    jit_eq = pa["verify_jit_equivalence"](model, runner)

    hom_s = pa["_measure_pool_tonic_and_slope"](runner, np.zeros(5))["eff_slope_hz_per_amp"]
    rec_st = pa["_measure_pool_tonic_and_slope"](runner, pa["RECRUIT_OFFSETS"])
    eta0 = 4.50 / max(rec_st["eff_slope_hz_per_amp"] / max(hom_s, 1e-6), 1.0)
    starts_train = pa["_dev_starts_2025"](12)
    W0 = np.full((4, 8), 0.30, dtype=np.float64) * pa["_AXIS_SEGREGATED_MASK_4X8"]

    # 3. Minimal smoke test (ep_end=4)
    W_smoke = p3._train_episodes_demand(
        runner,
        W_init=W0,
        eta0=eta0,
        starts_train=starts_train,
        ep_end=4,
        rng=np.random.default_rng(2025 + 303),
        beta=0.50,
    )
    smoke_ok = bool(
        np.all(np.isfinite(W_smoke))
        and plant_err < 1e-5
        and abs(plant_err - float(sealed["fast_plant_parity_max_abs_err"])) < 1e-12
        and bool(jit_eq["bit_identical"])
    )

    # 4. Part 0 accounting reconciliation
    acc_rec = p3._reconcile_phase2_accounting()
    part0_ok = bool(
        acc_rec["glo_block_conservation_err"] == 0
        and acc_rec["rrrr_conservation_err"] == 0
        and acc_rec["combined_acq_conservation_err"] == 0
    )

    # 5. Part A beta=0.50 & beta=0.05 (ep_end=60) reproduction
    W_b050 = p3._train_episodes_demand(
        runner,
        W_init=W0,
        eta0=eta0,
        starts_train=starts_train,
        ep_end=60,
        rng=np.random.default_rng(2025 + 303),
        beta=0.50,
    )
    W_low = p3._train_episodes_demand(
        runner,
        W_init=W0,
        eta0=eta0,
        starts_train=starts_train,
        ep_end=60,
        rng=np.random.default_rng(2025 + 404),
        beta=0.05,
    )

    rep_zs_050 = p3._eval_demand_regime(runner, W_ref=W_b050, beta=0.50)
    rep_zs_005 = p3._eval_demand_regime(runner, W_ref=W_b050, beta=0.05)
    rep_low_050 = p3._eval_demand_regime(runner, W_ref=W_low, beta=0.50)
    rep_low_005 = p3._eval_demand_regime(runner, W_ref=W_low, beta=0.05)

    sealed_zs = sealed["partA_5axis_demand_sweep"]["axis1_plant_damping_W_beta050_zeroshot"]
    sealed_low = sealed["partA_5axis_demand_sweep"]["axis1_plant_damping_W_lowdamp"]

    comparisons = {
        "beta_0.5_zeroshot_W050": _compare_regime(rep_zs_050, sealed_zs["beta_0.5_zeroshot_W050"]),
        "beta_0.05_zeroshot_W050": _compare_regime(rep_zs_005, sealed_zs["beta_0.05_zeroshot_W050"]),
        "W_lowdamp_beta_0.5": _compare_regime(rep_low_050, sealed_low["beta_0.5"]),
        "W_lowdamp_beta_0.05": _compare_regime(rep_low_005, sealed_low["beta_0.05"]),
    }
    max_repro_diff = max(c["max_abs_diff"] for c in comparisons.values())
    sha_after = _sha256(SEALED_JSON)

    out = {
        "schema_version": "fixation_glo_phase3_repro_audit_v1",
        "sealed_json": str(SEALED_JSON.relative_to(ROOT)),
        "sealed_sha256_before": sha_before,
        "sealed_sha256_after": sha_after,
        "sealed_json_untouched": sha_before == sha_after,
        "seal_overwrite_guard_verified": guard_blocked,
        "smoke_ep4": {
            "passed": smoke_ok,
            "fast_plant_parity_max_abs_err": plant_err,
            "jit_equivalence": jit_eq,
            "W_smoke_norm": float(np.linalg.norm(W_smoke)),
        },
        "part0_accounting_ok": part0_ok,
        "part0_accounting": acc_rec,
        "partA_axis1_reproduction": comparisons,
        "max_abs_metric_diff_vs_sealed": max_repro_diff,
        "reproduction_verdict": "PASS_EXACT" if max_repro_diff < 1e-12 else ("PASS_FLOAT32_TOL" if max_repro_diff < 1e-4 else "DIVERGED"),
        "runtime_s": float(time.perf_counter() - t0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {OUT_JSON} (guard={guard_blocked}, smoke={smoke_ok}, "
        f"max_diff={max_repro_diff:.3e}, verdict={out['reproduction_verdict']})"
    )


if __name__ == "__main__":
    main()
