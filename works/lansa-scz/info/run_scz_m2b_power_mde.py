"""Read-only statistical-power (MDE_80, exact sign-flip, 90% TOST) audit for frozen SCZ-M2b (n=5).

Zero new simulations; strictly analyzes frozen ``results/lansa_scz/scz_m2b_dual_ampa_nmda_v1.json``.
Preserves the published verdict ``NULL_OR_INCONCLUSIVE`` verbatim.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, stats

REPO_ROOT = Path(__file__).resolve().parents[3]
SCZ_M2B_JSON = REPO_ROOT / "results" / "lansa_scz" / "scz_m2b_dual_ampa_nmda_v1.json"
OUT_JSON = REPO_ROOT / "works" / "lansa-scz" / "data" / "scz_m2b_power_mde_v1.json"


def _two_sided_ncp(df: int, power: float, alpha: float = 0.05) -> float:
    t_crit = float(stats.t.isf(alpha / 2.0, df))

    def objective(ncp: float) -> float:
        p_hi = float(stats.nct.sf(t_crit, df, ncp))
        p_lo = float(stats.nct.cdf(-t_crit, df, ncp))
        if not math.isfinite(p_lo):
            p_lo = 0.0
        return (p_hi + p_lo) - power

    return float(optimize.brentq(objective, 1e-6, 10.0, xtol=1e-10))


def _required_n_paired(delta_abs: float, sd_diff: float, power: float = 0.80, alpha: float = 0.05) -> int:
    if delta_abs <= 0.0 or sd_diff <= 0.0:
        return 0
    for n in range(2, 2001):
        ncp = abs(delta_abs) / (sd_diff / math.sqrt(n))
        t_crit = float(stats.t.isf(alpha / 2.0, n - 1))
        pw = float(stats.nct.sf(t_crit, n - 1, ncp) + stats.nct.cdf(-t_crit, n - 1, ncp))
        if pw >= power:
            return n
    return 2001


def _exact_sign_flip_p(diffs: np.ndarray) -> float:
    n = diffs.size
    obs = abs(float(np.mean(diffs)))
    count = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        val = abs(float(np.mean(diffs * np.asarray(signs, dtype=np.float64))))
        if val >= obs - 1e-15:
            count += 1
    return float(count) / float(total)


def analyze_paired_diffs(
    diffs: np.ndarray,
    *,
    baseline_mean: float | None = None,
    target_delta: float = 0.02,
    alpha: float = 0.05,
) -> dict[str, Any]:
    diffs = np.asarray(diffs, dtype=np.float64)
    n = int(diffs.size)
    df = n - 1
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    se_d = sd_d / math.sqrt(n)
    t_crit95 = float(stats.t.isf(alpha / 2.0, df))
    t_crit90 = float(stats.t.isf(0.05, df))
    t_stat = mean_d / se_d if se_d > 0.0 else 0.0
    p_t = float(2.0 * stats.t.sf(abs(t_stat), df)) if se_d > 0.0 else 1.0
    p_sf = _exact_sign_flip_p(diffs)
    dz = mean_d / sd_d if sd_d > 0.0 else 0.0
    ncp_80 = _two_sided_ncp(df, 0.80, alpha)
    ncp_90 = _two_sided_ncp(df, 0.90, alpha)
    mde_80 = ncp_80 * se_d
    mde_90 = ncp_90 * se_d
    tost_lo = mean_d - t_crit90 * se_d
    tost_hi = mean_d + t_crit90 * se_d
    return {
        "n": n,
        "df": df,
        "exact_sign_flip_floor": float(2.0 / (1 << n)),
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "ci95_low": mean_d - t_crit95 * se_d,
        "ci95_high": mean_d + t_crit95 * se_d,
        "n_positive": int(np.sum(diffs > 0.0)),
        "t_stat": t_stat,
        "p_t_two_sided": p_t,
        "p_sign_flip_exact": p_sf,
        "cohens_dz": dz,
        "ncp_80": ncp_80,
        "ncp_90": ncp_90,
        "mde_80": mde_80,
        "mde_90": mde_90,
        "mde_80_pct_of_baseline": (100.0 * mde_80 / abs(baseline_mean)) if (baseline_mean and baseline_mean != 0.0) else None,
        "mde_80_over_obs_ratio": (mde_80 / abs(mean_d)) if abs(mean_d) > 0.0 else None,
        "n_required_80_at_target_delta": _required_n_paired(target_delta, sd_d, 0.80, alpha),
        "target_delta_for_n_req": target_delta,
        "tost_90_ci_low": tost_lo,
        "tost_90_ci_high": tost_hi,
        "tost_90_min_equiv_bound": max(abs(tost_lo), abs(tost_hi)),
    }


def _holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj


def run_audit(scz_path: Path = SCZ_M2B_JSON, out_path: Path = OUT_JSON) -> dict[str, Any]:
    raw = json.loads(scz_path.read_text(encoding="utf-8"))
    seeds = [str(s) for s in raw["seeds"]]
    ps = raw["per_seed"]
    condition = "StimDC"

    contrast_defs = [
        ("C0_N0b_minus_N0a", "N0b_Dual_AMPA_NMDA", "N0a_AMPA_Only"),
        ("C1_N1_minus_N0b", "N1_NMDA_50pct", "N0b_Dual_AMPA_NMDA"),
        ("C2_N2_minus_N0b", "N2_AMPA_50pct", "N0b_Dual_AMPA_NMDA"),
        ("C3_N1_minus_N2", "N1_NMDA_50pct", "N2_AMPA_50pct"),
        ("C4_N1_minus_N3", "N1_NMDA_50pct", "N3_Nonspecific_Gain_75pct"),
    ]
    metrics = [
        ("S_epv_gamma_coh", 0.02),
        ("S_epv_gamma_phase_rad", 0.20),
    ]

    n0b_coh = float(np.mean([ps["N0b_Dual_AMPA_NMDA"][condition][s]["S_epv_gamma_coh"] for s in seeds]))
    n0b_ph = float(np.mean([ps["N0b_Dual_AMPA_NMDA"][condition][s]["S_epv_gamma_phase_rad"] for s in seeds]))
    baselines = {"S_epv_gamma_coh": n0b_coh, "S_epv_gamma_phase_rad": n0b_ph}

    results: dict[str, dict[str, Any]] = {}
    for metric, target_d in metrics:
        m_res: dict[str, Any] = {}
        p_t_map: dict[str, float] = {}
        p_sf_map: dict[str, float] = {}
        for cname, arm_a, arm_b in contrast_defs:
            va = np.array([ps[arm_a][condition][s][metric] for s in seeds], dtype=np.float64)
            vb = np.array([ps[arm_b][condition][s][metric] for s in seeds], dtype=np.float64)
            diffs = va - vb
            row = analyze_paired_diffs(diffs, baseline_mean=baselines[metric], target_delta=target_d)
            # Cross-check mean_diff against frozen receipt summary
            ref_mean = raw["contrasts_StimDC"][cname][metric]["mean_diff"]
            row["frozen_mean_diff_abs_err"] = abs(row["mean_diff"] - float(ref_mean))
            assert row["frozen_mean_diff_abs_err"] < 1e-12, (cname, metric, row["frozen_mean_diff_abs_err"])
            m_res[cname] = row
            if cname in ("C1_N1_minus_N0b", "C3_N1_minus_N2", "C4_N1_minus_N3"):
                p_t_map[cname] = row["p_t_two_sided"]
                p_sf_map[cname] = row["p_sign_flip_exact"]
        pt_holm = _holm_adjust(p_t_map)
        psf_holm = _holm_adjust(p_sf_map)
        for cname in ("C1_N1_minus_N0b", "C3_N1_minus_N2", "C4_N1_minus_N3"):
            m_res[cname]["p_t_holm_m3"] = pt_holm[cname]
            m_res[cname]["p_sf_holm_m3"] = psf_holm[cname]
        results[metric] = m_res

    payload = {
        "schema_version": "jaxfne_research.scz_m2b_power_mde.v1",
        "work": "lansa-scz",
        "roadmap_id": "SCZ-M2B-MDE",
        "source_receipt": "results/lansa_scz/scz_m2b_dual_ampa_nmda_v1.json",
        "preserved_verdict": raw["verdict"],
        "condition": condition,
        "seeds": raw["seeds"],
        "n_seeds": len(seeds),
        "exact_sign_flip_floor": float(2.0 / (1 << len(seeds))),
        "baseline_N0b_means": baselines,
        "metrics": results,
        "empirical_omission_data_accessed": False,
        "note": "Read-only post-hoc power/TOST audit on frozen n=5 SCZ-M2b receipt; zero new simulations.",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_audit()
    print(f"Wrote {OUT_JSON} (verdict preserved: {res['preserved_verdict']})")
    for metric, rows in res["metrics"].items():
        print(f"\n=== {metric} (N0b baseline = {res['baseline_N0b_means'][metric]:.4f}) ===")
        for cname, r in rows.items():
            print(
                f"  {cname}: mean={r['mean_diff']:+.5f} [{r['ci95_low']:+.5f}, {r['ci95_high']:+.5f}] "
                f"p_t={r['p_t_two_sided']:.4f} p_sf={r['p_sign_flip_exact']:.4f} "
                f"MDE80={r['mde_80']:.5f} ({r['mde_80_pct_of_baseline']:.1f}%) "
                f"TOST90={r['tost_90_min_equiv_bound']:.5f} n_req={r['n_required_80_at_target_delta']}"
            )
