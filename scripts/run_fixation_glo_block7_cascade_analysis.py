#!/usr/bin/env python3
"""Block 7 — Pure analytical characterization of the 2-stage temporal cascade.

Evaluates:
  1. Equal-time-constant limit & continuity across tau2/tau1 in [0.5 .. 2.0]
  2. Sequence timing / SOA dependence (slot_dur in [0.25 .. 1.00] s)
  3. ITI duration dependence (iti_s in [0.5 .. 8.0] s)
  4. Mean cascade timescale scaling (tau_scale in [0.4 .. 2.5])
  5. Direct comparison against the 1-stage saturating z_slow trace baseline

Outputs:
  results/fixation_boat/fixation_glo_block7_cascade_analysis_v1.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat.glo_cascade import (  # noqa: E402
    C3_ALPHA,
    C3_BETA,
    C3_GATE,
    C3_SIGMA,
    C3_TAU1_NP,
    C3_THETA_NP,
    cascade_impulse_peak_time_s,
    cascade_rbf_features_np,
    exact_cascade_trace_step_np,
)
from jomission.fixation_boat.glo_full288 import (  # noqa: E402
    ALPHA_SLOW,
    N_TRACE,
    TAU_SLOW_NP,
    THETA_H_NP,
    THETA_SIGMA,
    exact_trace_step_np,
)

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block7_cascade_analysis_v1.json"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na > 0.0 and nb > 0.0 else 0.0


def _sim_analytical_block(
    *,
    use_cascade: bool = True,
    tau1_s: np.ndarray = C3_TAU1_NP,
    tau2_s: np.ndarray | None = None,
    slot_dur_s: float = 0.50,
    stim_frac: float = 0.70,
    iti_s: float = 2.0,
    r_px: float = 0.70,
) -> dict[str, Any]:
    if tau2_s is None:
        tau2_s = 1.2 * tau1_s
    t_on = float(slot_dur_s) * float(stim_frac)
    t_off = float(slot_dur_s) * (1.0 - float(stim_frac)) + float(slot_dur_s)  # remainder of slot + blank

    def _run_seqs(seqs: list[tuple[int, int, int, int]]):
        z1 = np.zeros(N_TRACE, dtype=np.float64)
        z2 = np.zeros(N_TRACE, dtype=np.float64)
        W = np.zeros((2, N_TRACE), dtype=np.float64)
        p3_epos, p4_epos, p3_eabs, p4_eabs = [], [], [], []
        h3_last, h4_last = np.zeros(N_TRACE), np.zeros(N_TRACE)
        for seq in seqs:
            for si, tok in enumerate(seq):
                if use_cascade:
                    h = cascade_rbf_features_np(z2, theta=C3_THETA_NP, sigma=C3_SIGMA, gate=C3_GATE)
                else:
                    h = np.exp(-0.5 * ((z1 - THETA_H_NP) / THETA_SIGMA) ** 2) * (z1 > 0.12)
                pred = np.clip(W @ h, 0.0, 1.5)
                r_vec = np.array([r_px if tok == 0 else 0.0, r_px if tok == 1 else 0.0], dtype=np.float64)
                epos = float(np.sum(np.maximum(0.0, r_vec - pred)))
                eabs = float(np.sum(np.abs(r_vec - pred)))
                if si == 2:
                    p3_epos.append(epos)
                    p3_eabs.append(eabs)
                    h3_last = h.copy()
                if si == 3:
                    p4_epos.append(epos)
                    p4_eabs.append(eabs)
                    h4_last = h.copy()

                drv = np.zeros(N_TRACE, dtype=np.float64)
                drv[: N_TRACE // 2] = r_vec[0]
                drv[N_TRACE // 2 :] = r_vec[1]
                if use_cascade:
                    z1, z2 = exact_cascade_trace_step_np(z1, z2, drv, t_on, tau1_s=tau1_s, tau2_s=tau2_s, alpha=C3_ALPHA, beta=C3_BETA)
                    z1, z2 = exact_cascade_trace_step_np(z1, z2, np.zeros(N_TRACE), t_off, tau1_s=tau1_s, tau2_s=tau2_s, alpha=C3_ALPHA, beta=C3_BETA)
                else:
                    z1 = exact_trace_step_np(z1, drv, t_on, TAU_SLOW_NP, ALPHA_SLOW, True)
                    z1 = exact_trace_step_np(z1, np.zeros(N_TRACE), t_off, TAU_SLOW_NP, ALPHA_SLOW, False)
                    z2 = z1
                dw = 0.30 * np.outer(r_vec - pred, h) - 0.01 * (W * h[None, :])
                W = np.clip(W + dw, 0.0, 2.5)
            if use_cascade:
                z1, z2 = exact_cascade_trace_step_np(z1, z2, np.zeros(N_TRACE), iti_s, tau1_s=tau1_s, tau2_s=tau2_s, alpha=C3_ALPHA, beta=C3_BETA)
            else:
                z1 = exact_trace_step_np(z1, np.zeros(N_TRACE), iti_s, TAU_SLOW_NP, ALPHA_SLOW, False)
                z2 = z1
        return np.array(p3_epos), np.array(p4_epos), np.array(p3_eabs), np.array(p4_eabs), _cos(h3_last, h4_last)

    main_seqs = [(0, 0, 0, 1)] * 120 + [(0, 0, 0, 1) if i % 5 else (0, 0, 0, 0) for i in range(100)]
    ctrl_seqs = [(0, 0, 0, 0) if i % 2 == 0 else (1, 1, 1, 1) for i in range(200)]
    m_go = [120 + i for i in range(100) if i % 5 == 0]
    c_go = [120 + i for i in range(80) if i % 2 == 0]

    m3p, m4p, m3a, m4a, cos34 = _run_seqs(main_seqs)
    c3p, c4p, c3a, c4a, _ = _run_seqs(ctrl_seqs)

    dp3_pos = float(np.mean(m3p[m_go]) - np.mean(c3p[c_go]))
    dp4_pos = float(np.mean(m4p[m_go]) - np.mean(c4p[c_go]))
    ddp_pos = dp4_pos - dp3_pos
    dp3_abs = float(np.mean(m3a[m_go]) - np.mean(c3a[c_go]))
    dp4_abs = float(np.mean(m4a[m_go]) - np.mean(c4a[c_go]))
    ddp_abs = dp4_abs - dp3_abs
    t_peak = float(np.mean(cascade_impulse_peak_time_s(tau1_s, tau2_s))) if use_cascade else 0.0
    return {
        "t_peak_mean_s": t_peak,
        "cos_h_P3_P4": cos34,
        "go_dP3_pos": dp3_pos,
        "go_dP4_pos": dp4_pos,
        "go_ddP_pos": ddp_pos,
        "go_dP3_abs": dp3_abs,
        "go_dP4_abs": dp4_abs,
        "go_ddP_abs": ddp_abs,
    }


def main() -> None:
    baseline_1stage = _sim_analytical_block(use_cascade=False)
    ratio_sweep = [
        {"tau2_over_tau1": float(r), **_sim_analytical_block(use_cascade=True, tau1_s=C3_TAU1_NP, tau2_s=C3_TAU1_NP * r)}
        for r in (0.5, 0.8, 0.999, 1.0, 1.001, 1.2, 1.5, 2.0)
    ]
    soa_sweep = [
        {
            "slot_dur_s": float(sd),
            "soa_s": float(2.0 * sd),
            "cascade": _sim_analytical_block(use_cascade=True, slot_dur_s=sd),
            "single_stage": _sim_analytical_block(use_cascade=False, slot_dur_s=sd),
        }
        for sd in (0.25, 0.35, 0.50, 0.75, 1.00)
    ]
    iti_sweep = [
        {
            "iti_s": float(iti),
            "cascade": _sim_analytical_block(use_cascade=True, iti_s=iti),
            "single_stage": _sim_analytical_block(use_cascade=False, iti_s=iti),
        }
        for iti in (0.5, 1.0, 2.0, 4.0, 8.0)
    ]
    tau_scale_sweep = [
        {
            "tau_scale": float(ts),
            "mean_tau1_s": float(np.mean(C3_TAU1_NP * ts)),
            **_sim_analytical_block(use_cascade=True, tau1_s=C3_TAU1_NP * ts, tau2_s=1.2 * C3_TAU1_NP * ts),
        }
        for ts in (0.4, 0.7, 1.0, 1.5, 2.5)
    ]

    payload = {
        "schema_version": "fixation_glo_block7_cascade_analysis_v1",
        "baseline_single_stage": baseline_1stage,
        "ratio_sweep_tau2_over_tau1": ratio_sweep,
        "soa_sweep": soa_sweep,
        "iti_sweep": iti_sweep,
        "tau_scale_sweep": tau_scale_sweep,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Cascade Analysis] Wrote {OUT_JSON}")
    print(f"  1-stage baseline: cos34={baseline_1stage['cos_h_P3_P4']:.3f} dP3_pos={baseline_1stage['go_dP3_pos']:+.3f} dP4_pos={baseline_1stage['go_dP4_pos']:+.3f} ddP_pos={baseline_1stage['go_ddP_pos']:+.3f} ddP_abs={baseline_1stage['go_ddP_abs']:+.3f}")
    print("  Ratio sweep (tau2/tau1):")
    for row in ratio_sweep:
        print(f"    r={row['tau2_over_tau1']:.3f} t_pk={row['t_peak_mean_s']:.2f}s cos34={row['cos_h_P3_P4']:.3f} ddP_pos={row['go_ddP_pos']:+.3f} ddP_abs={row['go_ddP_abs']:+.3f}")
    print("  SOA sweep (slot_dur -> ddP_pos cascade vs 1-stage):")
    for row in soa_sweep:
        print(f"    slot={row['slot_dur_s']:.2f}s (SOA={row['soa_s']:.2f}s): casc={row['cascade']['go_ddP_pos']:+.3f} (cos={row['cascade']['cos_h_P3_P4']:.3f}) | 1stg={row['single_stage']['go_ddP_pos']:+.3f}")
    print("  ITI sweep (iti_s -> ddP_pos cascade vs 1-stage):")
    for row in iti_sweep:
        print(f"    iti={row['iti_s']:.1f}s: casc={row['cascade']['go_ddP_pos']:+.3f} (cos={row['cascade']['cos_h_P3_P4']:.3f}) | 1stg={row['single_stage']['go_ddP_pos']:+.3f}")


if __name__ == "__main__":
    main()
