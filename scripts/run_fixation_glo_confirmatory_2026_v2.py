#!/usr/bin/env python3
"""Fixation-GLO Single-Pass Held-Out Confirmatory Protocol V2 (seed 2026).

Protocol: docs/programme/SPEC_FIXATION_GLO_CONFIRMATORY_2026_V2.md (frozen at 83dcf9e9).
Authorization: HN explicit authorization 2026-12-20 14:37 for single-pass seed 2026
execution of Arms 1-3 and continued autonomous Fixation-GLO research.

Hard invariants:
  - Single pass on held-out seed 2026 ONLY; ZERO post-hoc retuning.
  - Zero stimulus omissions (OGLO firewall strictly intact).
  - k_v = 0.0 on all neural and causal conventional motor arms.
  - zero_u_ab_oracle_in_pfc = true; s_est_free_readout = true.
  - Epistemic scope: single held-out seed = independent out-of-sample computational
    check, NOT broad statistical replication.
  - Every PASS, PARTIAL, or FAIL criterion is recorded verbatim.

Output:
  results/fixation_boat/fixation_glo_confirmatory_2026_v2_receipt.json
"""
from __future__ import annotations

import json
import math
import os as _os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.fixation_boat.glo_full288 import (  # noqa: E402
    assert_omission_free,
    basis_dim,
    build_calibrated_weights,
    build_full288_runner,
    make_init_state,
)
from jomission.fixation_boat.glo_hierarchy_audit import build_lgn_drive_dt  # noqa: E402
from jomission.fixation_boat.glo_stats import paired_contrast, roc_auc  # noqa: E402
from jomission.harness import gates as _harness_gates  # noqa: F401,E402
from jomission.paradigm.conditions import STIMULUS_OMITTED  # noqa: E402

CONF_SEED = 2026
SPEC_SHA = "83dcf9e9"
V4_SPONT_BASE_FROZEN = 0.403  # Frozen from Block C DEV_SEEDS_8 calibration; zero tuning on 2026
G_PRED_FROZEN = 0.35
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_confirmatory_2026_v2_receipt.json"
PHASE4_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"


def _gen_task_stream_2026(task_name: str, *, salt: int) -> list[tuple[str, str, str, str]]:
    rg = np.random.default_rng(CONF_SEED + salt)
    stream: list[tuple[str, str, str, str]] = []
    if task_name == "1st_order_80_20":
        p_rule = 0.80
        for _ in range(80):
            p3 = "A" if rg.random() < 0.5 else "B"
            p4 = ("B" if p3 == "A" else "A") if (rg.random() < p_rule) else p3
            stream.append((p3, p3, p3, p4))
        for _ in range(80):
            p3 = "A" if rg.random() < 0.5 else "B"
            p4 = p3 if (rg.random() < p_rule) else ("B" if p3 == "A" else "A")
            stream.append((p3, p3, p3, p4))
        for _ in range(80):
            p3 = "A" if rg.random() < 0.5 else "B"
            p4 = "A" if rg.random() < 0.5 else "B"
            stream.append((p3, p3, p3, p4))
    elif task_name in ("2nd_order_p1p3_xor_det", "2nd_order_p1p3_xor_80_20", "nonadj_distractor_p1p3_xor_80_20"):
        p_rule = 1.0 if task_name.endswith("_det") else 0.80
        indep_p2 = task_name.startswith("nonadj_")
        for _ in range(80):
            p1 = "A" if rg.random() < 0.5 else "B"
            p2 = ("A" if rg.random() < 0.5 else "B") if indep_p2 else p1
            p3 = "A" if rg.random() < 0.5 else "B"
            target = "B" if (p1 == p3) else "A"
            p4 = target if (rg.random() < p_rule) else ("A" if target == "B" else "B")
            stream.append((p1, p2, p3, p4))
        for _ in range(80):
            p1 = "A" if rg.random() < 0.5 else "B"
            p2 = ("A" if rg.random() < 0.5 else "B") if indep_p2 else p1
            p3 = "A" if rg.random() < 0.5 else "B"
            target = "A" if (p1 == p3) else "B"
            p4 = target if (rg.random() < p_rule) else ("A" if target == "B" else "B")
            stream.append((p1, p2, p3, p4))
        for _ in range(80):
            p1 = "A" if rg.random() < 0.5 else "B"
            p2 = ("A" if rg.random() < 0.5 else "B") if indep_p2 else p1
            p3 = "A" if rg.random() < 0.5 else "B"
            p4 = "A" if rg.random() < 0.5 else "B"
            stream.append((p1, p2, p3, p4))
    else:
        raise ValueError(f"Unknown task: {task_name!r}")
    for seq in stream:
        assert STIMULUS_OMITTED not in seq
    return stream


def _build_weights_2026_local(fb_scale: float = 1.0) -> dict[str, Any]:
    """Identical calibrated weight generator as glo_full288.build_calibrated_weights, unlocked for seed 2026 only."""
    import jax.numpy as jnp
    from jomission.fixation_boat.glo_full288 import HALF_L, N_E, N_L, N_PV, N_SST, N_TRACE

    ch_mask = np.full((N_L, N_L), 0.10, dtype=np.float32)
    ch_mask[:HALF_L, :HALF_L] = 1.0
    ch_mask[HALF_L:, HALF_L:] = 1.0
    ee_ch_mask = np.tile(np.where(ch_mask > 0.5, 1.35, 0.15).astype(np.float32), (3, 3))

    rng = np.random.default_rng(CONF_SEED + 41000)
    w_ee_all, w_epv_all, w_esst_all, w_pve_all, w_sste_all = [], [], [], [], []
    for _ in range(3):
        wee = (rng.random((N_E, N_E)) < 0.16) * rng.uniform(0.018, 0.036, size=(N_E, N_E)) * ee_ch_mask
        wee[:N_L, N_L : 2 * N_L] *= 2.8
        wee[N_L : 2 * N_L, 2 * N_L :] *= 1.5
        w_ee_all.append(wee.astype(np.float32))
        w_epv_all.append(((rng.random((N_E, N_PV)) < 0.25) * rng.uniform(0.05, 0.10, size=(N_E, N_PV))).astype(np.float32))
        w_esst_all.append(((rng.random((N_E, N_SST)) < 0.20) * rng.uniform(0.04, 0.08, size=(N_E, N_SST))).astype(np.float32))
        w_pve_all.append(((rng.random((N_PV, N_E)) < 0.30) * rng.uniform(0.09, 0.16, size=(N_PV, N_E))).astype(np.float32))
        w_sste_all.append(((rng.random((N_SST, N_E)) < 0.25) * rng.uniform(0.05, 0.10, size=(N_SST, N_E))).astype(np.float32))

    w_ff14 = ((rng.random((N_L, N_L)) < 0.45) * rng.uniform(0.11, 0.17, size=(N_L, N_L)) * ch_mask).astype(np.float32)
    w_ff4p = ((rng.random((N_L, N_L)) < 0.45) * rng.uniform(0.09, 0.14, size=(N_L, N_L)) * ch_mask).astype(np.float32)
    w_nmda_pfc = rng.uniform(0.005, 0.010, size=(2, 2 * N_L)).astype(np.float32)
    mm = (rng.random(2 * N_L) < 0.30).astype(np.float32)
    w_err_pfc = (mm[None, :] * rng.uniform(0.040, 0.070, size=(2, 2 * N_L))).astype(np.float32)
    w_fbp4 = (fb_scale * (rng.random((N_L, 2 * N_L)) < 0.25) * rng.uniform(0.025, 0.045, size=(N_L, 2 * N_L))).astype(np.float32)
    w_fb41 = (fb_scale * (rng.random((N_L, 2 * N_L)) < 0.25) * rng.uniform(0.025, 0.045, size=(N_L, 2 * N_L))).astype(np.float32)
    wt = np.zeros((2, N_TRACE), dtype=np.float32)
    wt[0, : N_TRACE // 2] = 1.0
    wt[1, N_TRACE // 2 :] = 1.0

    return {
        "W_ee_all": jnp.stack([jnp.asarray(x[None, ...]) for x in w_ee_all], axis=0),
        "W_epv_all": jnp.stack([jnp.asarray(x[None, ...]) for x in w_epv_all], axis=0),
        "W_esst_all": jnp.stack([jnp.asarray(x[None, ...]) for x in w_esst_all], axis=0),
        "W_pve_all": jnp.stack([jnp.asarray(x[None, ...]) for x in w_pve_all], axis=0),
        "W_sste_all": jnp.stack([jnp.asarray(x[None, ...]) for x in w_sste_all], axis=0),
        "W_ff_v1_v4": jnp.asarray(w_ff14[None, ...]),
        "W_ff_v4_pfc": jnp.asarray(w_ff4p[None, ...]),
        "W_v1_pfc_nmda": jnp.asarray(w_nmda_pfc[None, ...]),
        "W_err_pfc": jnp.asarray(w_err_pfc[None, ...]),
        "W_fb_pfc_v4": jnp.asarray(w_fbp4[None, ...]),
        "W_fb_v4_v1": jnp.asarray(w_fb41[None, ...]),
        "W_v1_trace": jnp.asarray(wt[None, ...]),
    }


def _auc_with_ci_and_mwu(scores: np.ndarray, dirs: np.ndarray, *, rng_seed: int = 9026) -> dict[str, Any]:
    pos = scores[dirs > 0]
    neg = scores[dirs < 0]
    auc = roc_auc(pos, neg)
    if pos.size == 0 or neg.size == 0 or (float(np.std(scores)) <= 1e-12):
        return {"auc": float(auc), "null_value": 0.5, "mwu_p_two_sided": 1.0, "ci95_boot": [float(auc), float(auc)]}
    u_res = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    rg = np.random.default_rng(rng_seed)
    boots = np.empty(2000, dtype=np.float64)
    for bi in range(2000):
        pb = pos[rg.integers(0, pos.size, size=pos.size)]
        nb = neg[rg.integers(0, neg.size, size=neg.size)]
        boots[bi] = roc_auc(pb, nb)
    return {
        "auc": float(auc),
        "null_value": 0.5,
        "mwu_p_two_sided": float(u_res.pvalue),
        "ci95_boot": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
    }


def main() -> None:
    t0 = time.perf_counter()

    import jax
    import jax.numpy as jnp
    from jaxfne._construct_lif import lif_edge_arrays
    from jaxfne.emitters_lif import simulate_lif_edge
    from run_fixation_glo_h2_contextual_computation import (
        _eval_1step_tracker,
        _eval_2step_sufficient_table,
        _eval_min_rnn,
    )
    from run_fixation_glo_h2_control_dissection import (
        LEAD_TONIC_BIAS,
        MOTOR_POOLS_20,
        NONMOTOR_E_200,
        T2_GAIN_DIFF,
        _build_dev200,
        build_lead_tonic_weights,
    )
    from run_fixation_glo_h2_cov_decomp import _exact_decomp
    from run_fixation_gain_compensation_and_credit_oracle import RECRUIT_OFFSETS
    from run_fixation_stage1_dev_qualification import (
        CALIBRATED_G_D,
        D0,
        DT_MS,
        DT_S,
        F0_DECODER,
        MOTOR_POOLS,
        JitLifRunner,
        build_dev100,
    )

    p4 = json.loads(PHASE4_JSON.read_text(encoding="utf-8"))
    W_t2 = np.asarray(p4["partA_stability_and_T2_adaptive"]["learned_W_t2_summary"]["W_t2"], dtype=np.float64)
    W_lt = build_lead_tonic_weights(W_t2)
    tonic_5 = np.full(5, LEAD_TONIC_BIAS, dtype=np.float64)
    tonic_20 = np.full(20, LEAD_TONIC_BIAS, dtype=np.float64)

    m100 = build_dev100()
    r100 = JitLifRunner(m100)
    _v100_0 = jax.jit(jax.vmap(lambda d: r100._jit_fn(d, None)))
    _v100_n = jax.jit(jax.vmap(lambda d, st: r100._jit_fn(d, {k: v for k, v in st.items() if k != "step_index"})))

    m200 = _build_dev200(seed_model=0, dt_ms=DT_MS, control_ms=20.0)
    e200 = lif_edge_arrays(m200)
    lp200 = m200.params["emitter"].to_lif_params()
    ep200, epo200, ew200, ed200 = e200["pre"], e200["post"], e200["weight"], e200["delay_steps"]

    @jax.jit
    def _j200(d1, st):
        d2 = jnp.broadcast_to(d1, (20, 200))
        ii = None if st is None else {**st, "t_last": st["t_last"] - 20, "step_index": 0}
        return simulate_lif_edge(lp200, n_steps=20, dt_ms=DT_MS, edge_pre=ep200, edge_post=epo200, edge_weight=ew200, edge_delay_steps=ed200, I_ext_pA=d2, record_v=False, init_state=ii, return_state=True)

    _v200_0 = jax.jit(jax.vmap(lambda d: _j200(d, None)))
    _v200_n = jax.jit(jax.vmap(lambda d, st: _j200(d, {k: v for k, v in st.items() if k != "step_index"})))

    # Frozen f-I LUTs (same as Block B)
    amp_grid = np.linspace(-1.5, 6.0, 31)
    obs100, obs200 = [], []
    for a in amp_grid:
        st1, st2 = None, None
        rr1, rr2 = [], []
        for _ in range(12):
            d1 = np.zeros(100, dtype=np.float64)
            for mi, pool in enumerate(MOTOR_POOLS):
                d1[pool] = np.maximum(0.0, (a if mi == 0 else 0.0) + tonic_5)
            s1, st1 = r100.step_interval(d1, st1)
            rr1.append(float(s1[:, MOTOR_POOLS[0]].sum() / (5.0 * DT_S)))
            d2 = np.zeros(200, dtype=np.float64)
            for mi, pool in enumerate(MOTOR_POOLS_20):
                d2[pool] = np.maximum(0.0, (a if mi == 0 else 0.0) + tonic_20)
            o2 = _j200(jnp.asarray(d2, jnp.float32), st2)
            st2 = o2["lif_state"]
            rr2.append(float(np.asarray(o2["spikes"])[:, MOTOR_POOLS_20[0]].sum() / (20.0 * DT_S)))
        obs100.append(float(np.mean(rr1[3:])))
        obs200.append(float(np.mean(rr2[3:])))
    slope_100 = float(np.mean(np.array(obs100)[amp_grid >= 0.5] - obs100[10]))
    slope_200 = float(np.mean(np.array(obs200)[amp_grid >= 0.5] - obs200[10]))
    gain_match_200 = float(np.clip(slope_100 / max(slope_200, 1e-6), 0.75, 1.35))

    def _det_rates_lt(m_amps):
        return np.interp(m_amps, amp_grid, obs100)

    def _enc(pa):
        x, y = pa[:, 0], pa[:, 1]
        arr = np.stack([np.maximum(x, 0.0), np.maximum(y, 0.0), np.maximum(-x, 0.0), np.maximum(-y, 0.0)], axis=1)
        return arr / (arr + 1.0)

    af, as1 = DT_S / 0.020, DT_S / 0.100

    # =========================================================================
    # ARM 1 — Autonomous Spiking Control & Population-Covariance (n=200)
    # =========================================================================
    print("[CONF-2026 Arm 1] Running held-out seed 2026 control & covariance confirmation (n=200/regime)...", flush=True)
    regimes = [
        ("beta0.50_m1.0_d0ms", 0.50, 1.0, 0),
        ("beta0.05_m1.0_d0ms", 0.05, 1.0, 0),
        ("beta0.00_m1.0_d0ms", 0.00, 1.0, 0),
        ("beta0.10_m2.0_d0ms", 0.10, 2.0, 0),
        ("beta0.15_m1.0_d40ms", 0.15, 1.0, 2),
        ("beta0.15_m1.0_d200ms", 0.15, 1.0, 10),
    ]
    anchor_regimes = {"beta0.50_m1.0_d0ms", "beta0.15_m1.0_d200ms"}
    arms_spec = [
        {"name": "C2_InfoMatched_LeadPD", "kind": "linear", "tau_out_ms": 0.0, "noise": "none"},
        {"name": "C3_RateMatched_LeadTonic", "kind": "rate", "tau_out_ms": 0.0, "noise": "none"},
        {"name": "C4_Original", "kind": "spk100", "tau_out_ms": 0.0, "noise": "none"},
        {"name": "C4_LeadTonic", "kind": "spk100", "tau_out_ms": 0.0, "noise": "none"},
        {"name": "C4_LT_PostSyn20ms", "kind": "spk100", "tau_out_ms": 20.0, "noise": "none"},
        {"name": "C4_LT_Pop20", "kind": "spk200", "tau_out_ms": 0.0, "noise": "none"},
        {"name": "C4_LT_Pop20_IndepNoise", "kind": "spk200", "tau_out_ms": 0.0, "noise": "indep"},
        {"name": "C4_LT_Pop20_SharedNoise", "kind": "spk200", "tau_out_ms": 0.0, "noise": "shared"},
    ]

    def _run_arm1_2026(spec: dict[str, Any], beta: float, mass: float, dly: int, n_tr: int = 200) -> dict[str, Any]:
        cname, kind, tau_ms, noise_mode = spec["name"], spec["kind"], spec["tau_out_ms"], spec["noise"]
        alpha_out = 1.0 if tau_ms <= 0.0 else (1.0 - math.exp(-DT_S / (tau_ms * 1e-3)))
        h_id = int(round(beta * 100 + mass * 10 + dly))
        re = np.random.default_rng(CONF_SEED + 18800 + h_id)
        rn = np.random.default_rng(CONF_SEED + 29900 + h_id)
        angles = re.uniform(0.0, 2.0 * math.pi, size=n_tr)
        dists = re.normal(0.0, 0.45, size=(381, n_tr, 2))
        p = np.stack([2.5 * np.cos(angles), 2.5 * np.sin(angles)], axis=1)
        v = np.zeros((n_tr, 2), dtype=np.float64)
        p_buf = [p.copy() for _ in range(dly + 1)]
        ff = _enc(p)
        fs1 = ff.copy()
        lst_b = None
        act_filt = np.zeros((n_tr, 2), dtype=np.float64)
        acq_ok = np.zeros(n_tr, dtype=bool)
        hold_ok = np.ones(n_tr, dtype=bool)
        rip_sq = np.zeros(n_tr, dtype=np.float64)
        rad_ss_sq = np.zeros(n_tr, dtype=np.float64)
        n_ss = 0
        W_u = W_lt if cname != "C4_Original" else W_t2
        offs_u = tonic_5 if cname != "C4_Original" else RECRUIT_OFFSETS
        c0_snaps, c1_snaps = [], []

        for st in range(381):
            p_obs = p_buf[0]
            up = _enc(p_obs)
            ff = (1.0 - af) * ff + af * up
            fs1 = (1.0 - as1) * fs1 + as1 * up
            on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
            off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
            psi = np.concatenate([ff, on1, off1], axis=1)
            m_lt = CALIBRATED_G_D * (psi @ W_lt.T)
            rts_sig = _det_rates_lt(m_lt)
            u_sig = np.clip(np.stack([F0_DECODER * (rts_sig[:, 0] - rts_sig[:, 1]) / 60.0, F0_DECODER * (rts_sig[:, 2] - rts_sig[:, 3]) / 60.0], axis=1), -6.0, 6.0)
            if kind == "linear":
                raw = np.stack([F0_DECODER * (m_lt[:, 0] - m_lt[:, 1]) / 3.0, F0_DECODER * (m_lt[:, 2] - m_lt[:, 3]) / 3.0], axis=1)
            elif kind == "rate":
                raw = u_sig
            elif kind == "spk100":
                ma = CALIBRATED_G_D * (psi @ W_u.T)
                drv = np.zeros((n_tr, 100), dtype=np.float32)
                ed = np.hypot(p_obs[:, 0], p_obs[:, 1])
                drv[:, 20:80] = (CALIBRATED_G_D * ed / (ed + D0))[:, None]
                for mi, pool in enumerate(MOTOR_POOLS):
                    drv[:, pool] = np.maximum(0.0, ma[:, mi : mi + 1] + offs_u[None, :])
                ob = _v100_0(jnp.asarray(drv)) if lst_b is None else _v100_n(jnp.asarray(drv), lst_b)
                spk = np.asarray(ob["spikes"], dtype=np.float32)
                lst_b = ob["lif_state"]
                r0 = spk[:, :, MOTOR_POOLS[0]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r1 = spk[:, :, MOTOR_POOLS[1]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r2 = spk[:, :, MOTOR_POOLS[2]].sum(axis=(1, 2)) / (5.0 * DT_S)
                r3 = spk[:, :, MOTOR_POOLS[3]].sum(axis=(1, 2)) / (5.0 * DT_S)
                raw = np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)
                if st >= 175 and (st % 10 == 0):
                    c0_snaps.append(spk[:, :, MOTOR_POOLS[0]].sum(axis=1))
                    c1_snaps.append(spk[:, :, MOTOR_POOLS[1]].sum(axis=1))
            else:
                ma = CALIBRATED_G_D * (psi @ W_u.T)
                drv = np.zeros((n_tr, 200), dtype=np.float32)
                ed = np.hypot(p_obs[:, 0], p_obs[:, 1])
                drv[:, NONMOTOR_E_200] = (CALIBRATED_G_D * ed / (ed + D0))[:, None]
                if noise_mode == "indep":
                    en = rn.normal(0.0, 0.35, size=(n_tr, 200))
                elif noise_mode == "shared":
                    sh = rn.normal(0.0, 0.35, size=(n_tr, 4))
                    en = np.zeros((n_tr, 200), dtype=np.float64)
                    for mi, pool in enumerate(MOTOR_POOLS_20):
                        en[:, pool] = sh[:, mi : mi + 1]
                else:
                    en = None
                for mi, pool in enumerate(MOTOR_POOLS_20):
                    val = ma[:, mi : mi + 1] + tonic_20[None, :]
                    if en is not None:
                        val = val + en[:, pool]
                    drv[:, pool] = np.maximum(0.0, val)
                ob = _v200_0(jnp.asarray(drv)) if lst_b is None else _v200_n(jnp.asarray(drv), lst_b)
                spk = np.asarray(ob["spikes"], dtype=np.float32)
                lst_b = ob["lif_state"]
                r0 = spk[:, :, MOTOR_POOLS_20[0]].sum(axis=(1, 2)) / (20.0 * DT_S)
                r1 = spk[:, :, MOTOR_POOLS_20[1]].sum(axis=(1, 2)) / (20.0 * DT_S)
                r2 = spk[:, :, MOTOR_POOLS_20[2]].sum(axis=(1, 2)) / (20.0 * DT_S)
                r3 = spk[:, :, MOTOR_POOLS_20[3]].sum(axis=(1, 2)) / (20.0 * DT_S)
                raw = gain_match_200 * np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)
                if st >= 175 and (st % 10 == 0):
                    c0_snaps.append(spk[:, :, MOTOR_POOLS_20[0]].sum(axis=1))
                    c1_snaps.append(spk[:, :, MOTOR_POOLS_20[1]].sum(axis=1))

            act_filt = (1.0 - alpha_out) * act_filt + alpha_out * raw
            act = np.clip(act_filt, -6.0, 6.0)
            rip_sq += np.sum((act - u_sig) ** 2, axis=1) * DT_S
            a_acc = (act + dists[st] - beta * v) / mass
            p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_acc
            v = v + DT_S * a_acc
            p_buf.append(p.copy())
            p_buf.pop(0)
            rad = np.linalg.norm(p, axis=1)
            if st == 149:
                acq_ok = rad <= 1.0
            if st >= 175:
                hold_ok &= (rad <= 1.0)
                rad_ss_sq += rad ** 2
                n_ss += 1

        rms_rip_per_tr = np.sqrt(rip_sq / (381.0 * DT_S))
        out: dict[str, Any] = {
            "valid_rate": float(np.mean(acq_ok & hold_ok)),
            "rms_effort_ripple": float(np.mean(rms_rip_per_tr)),
            "rms_radius_ss": float(np.mean(np.sqrt(rad_ss_sq / max(n_ss, 1)))),
            "block10_rms_ripple": [float(np.mean(rms_rip_per_tr[b * 20 : (b + 1) * 20])) for b in range(10)],
        }
        if c0_snaps:
            n_pool = 5 if kind == "spk100" else 20
            gain_u = 1.0 if kind == "spk100" else gain_match_200
            sc = float(F0_DECODER * gain_u / (60.0 * n_pool * DT_S))
            c0_all = np.stack(c0_snaps, axis=0)  # (snaps, n_tr, n_pool)
            c1_all = np.stack(c1_snaps, axis=0)
            out["cov_decomp_pooled"] = _exact_decomp(c0_all.reshape(-1, n_pool), c1_all.reshape(-1, n_pool), sc)
            c0_dm = (c0_all - c0_all.mean(axis=0, keepdims=True)).reshape(-1, n_pool)
            c1_dm = (c1_all - c1_all.mean(axis=0, keepdims=True)).reshape(-1, n_pool)
            out["cov_decomp_demeaned"] = _exact_decomp(c0_dm, c1_dm, sc)
            b_cov, b_rho, b_fano = [], [], []
            for b in range(10):
                lo, hi = b * 20, (b + 1) * 20
                dec_b = _exact_decomp(c0_all[:, lo:hi, :].reshape(-1, n_pool), c1_all[:, lo:hi, :].reshape(-1, n_pool), sc)
                b_cov.append(dec_b["pool0_cov_within_unnorm"])
                b_rho.append(dec_b["pool0_rho_corr_mean"])
                b_fano.append(dec_b["pool0_fano_20ms"])
            out["block10_cov_within"] = b_cov
            out["block10_rho_corr"] = b_rho
            out["block10_fano"] = b_fano
        return out

    arm1_out: dict[str, Any] = {}
    arm1_cov_contrasts: dict[str, Any] = {}
    for rn, beta, mass, dly in regimes:
        arm1_out[rn] = {}
        for sp in arms_spec:
            if sp["kind"] == "spk200" and rn not in anchor_regimes:
                continue
            arm1_out[rn][sp["name"]] = _run_arm1_2026(sp, beta, mass, dly, 200)
        if rn in anchor_regimes:
            sh = arm1_out[rn]["C4_LT_Pop20_SharedNoise"]
            ind = arm1_out[rn]["C4_LT_Pop20_IndepNoise"]
            arm1_cov_contrasts[rn] = {
                "Shared_minus_Indep__cov_within": paired_contrast(sh["block10_cov_within"], ind["block10_cov_within"], label=f"{rn}__cov"),
                "Shared_minus_Indep__rho_corr": paired_contrast(sh["block10_rho_corr"], ind["block10_rho_corr"], label=f"{rn}__rho"),
                "Shared_minus_Indep__fano": paired_contrast(sh["block10_fano"], ind["block10_fano"], label=f"{rn}__fano"),
                "Shared_minus_Indep__rms_ripple": paired_contrast(sh["block10_rms_ripple"], ind["block10_rms_ripple"], label=f"{rn}__rip"),
            }
        print(
            f"  Arm1[{rn}] C4_Orig={arm1_out[rn]['C4_Original']['valid_rate']:.3f} "
            f"C4_LT={arm1_out[rn]['C4_LeadTonic']['valid_rate']:.3f}(rip={arm1_out[rn]['C4_LeadTonic']['rms_effort_ripple']:.2f}) "
            f"Syn20={arm1_out[rn]['C4_LT_PostSyn20ms']['valid_rate']:.3f}(rip={arm1_out[rn]['C4_LT_PostSyn20ms']['rms_effort_ripple']:.2f})",
            flush=True,
        )

    # Evaluate V2 Arm 1 pass criteria verbatim
    v1_thresh = {
        "beta0.50_m1.0_d0ms": 0.90,
        "beta0.05_m1.0_d0ms": 0.90,
        "beta0.00_m1.0_d0ms": 0.88,
        "beta0.10_m2.0_d0ms": 0.80,
        "beta0.15_m1.0_d40ms": 0.90,
        "beta0.15_m1.0_d200ms": 0.90,
    }
    arm1_checks = {
        "c4_lt_beats_orig_all6": all(arm1_out[rn]["C4_LeadTonic"]["valid_rate"] > arm1_out[rn]["C4_Original"]["valid_rate"] for rn in v1_thresh),
        "c4_lt_v1_thresholds": {rn: bool(arm1_out[rn]["C4_LeadTonic"]["valid_rate"] >= thr) for rn, thr in v1_thresh.items()},
        "postsyn20_ripple_cut_ge_35pct_and_dvr_le_0p03": {
            rn: bool(
                ((arm1_out[rn]["C4_LeadTonic"]["rms_effort_ripple"] - arm1_out[rn]["C4_LT_PostSyn20ms"]["rms_effort_ripple"]) / arm1_out[rn]["C4_LeadTonic"]["rms_effort_ripple"] >= 0.35)
                and (abs(arm1_out[rn]["C4_LT_PostSyn20ms"]["valid_rate"] - arm1_out[rn]["C4_LeadTonic"]["valid_rate"]) <= 0.03)
            )
            for rn in v1_thresh
        },
        "indep_lt_shared_cov_rho_fano_rip_p05": {
            rn: {
                k: bool(v["mean"] > 0.0 and v["paired_t_p"] < 0.05)
                for k, v in arm1_cov_contrasts[rn].items()
            }
            for rn in sorted(anchor_regimes)
        },
    }

    # =========================================================================
    # ARM 2 — Stabilized Full-288 & 2nd-Order Contextual Computation (seed 2026)
    # =========================================================================
    print("[CONF-2026 Arm 2] Running held-out seed 2026 full-288 contextual computation...", flush=True)
    drives = build_lgn_drive_dt("westerberg_xiong_500ms", 2.0)
    t_p_base, t_d = int(drives["A"].shape[0]), int(drives["D"].shape[0])
    t_p_max = t_p_base + 40
    drv_lut = jnp.asarray(np.stack([
        np.pad(np.asarray(drives["A"], np.float32), ((0, t_p_max - t_p_base), (0, 0))),
        np.pad(np.asarray(drives["B"], np.float32), ((0, t_p_max - t_p_base), (0, 0))),
    ], axis=0))
    drv_d = jnp.asarray(np.pad(np.asarray(drives["D"], np.float32), ((0, t_p_max - t_d), (0, 0))))
    w_2026 = _build_weights_2026_local(fb_scale=1.0)
    st0 = make_init_state(1, 2.0)
    d_add, d_conj = basis_dim("additive"), basis_dim("conjunctive")
    run_add = build_full288_runner(1, t_p_max, t_d, dt_ms_val=2.0, basis_mode="additive", v4_spont_base=V4_SPONT_BASE_FROZEN, lr_scale=1.0, record_w_traj=False)
    run_conj_rec = build_full288_runner(1, t_p_max, t_d, dt_ms_val=2.0, basis_mode="conjunctive", v4_spont_base=V4_SPONT_BASE_FROZEN, lr_scale=1.0, record_w_traj=True)
    run_conj = build_full288_runner(1, t_p_max, t_d, dt_ms_val=2.0, basis_mode="conjunctive", v4_spont_base=V4_SPONT_BASE_FROZEN, lr_scale=1.0, record_w_traj=False)

    eval_idx = np.array(list(range(15, 80)) + list(range(95, 160)), dtype=np.int64)
    ep2_idx = np.array(list(range(95, 160)), dtype=np.int64)
    tasks_2026 = [
        ("1st_order_80_20", 83000),
        ("2nd_order_p1p3_xor_det", 84000),
        ("2nd_order_p1p3_xor_80_20", 85000),
        ("nonadj_distractor_p1p3_xor_80_20", 86000),
    ]
    arm2_tasks: dict[str, Any] = {}
    saved_ctx: dict[str, dict[str, np.ndarray]] = {}
    saved_dirs: dict[str, np.ndarray] = {}

    for tname, salt in tasks_2026:
        stream = _gen_task_stream_2026(tname, salt=salt)
        assert_omission_free([stream])
        seq_np = np.array([[[0 if seq[pos] == "A" else 1 for pos in range(4)]] for seq in stream], dtype=np.int32)
        p4_dirs = np.array([1.0 if seq[3] == "B" else -1.0 for seq in stream], dtype=np.float64)
        saved_dirs[tname] = p4_dirs
        seq_j = jnp.asarray(seq_np)
        slen_0 = jnp.full((240, 1), t_p_base, dtype=jnp.int32)
        rg_j = np.random.default_rng(CONF_SEED + 77000 + salt)
        slen_80 = jnp.asarray(np.clip(t_p_base + rg_j.integers(-40, 41, size=(240, 1)), 100, t_p_max).astype(np.int32))
        seq_perm_np = seq_np.copy()
        p4_dirs_perm = p4_dirs.copy()
        rg_p = np.random.default_rng(CONF_SEED + 99100 + salt)
        for lo, hi in ((0, 80), (80, 160), (160, 240)):
            pm = rg_p.permutation(hi - lo)
            seq_perm_np[lo:hi] = seq_perm_np[lo + pm]
            p4_dirs_perm[lo:hi] = p4_dirs[lo + pm]
        seq_perm_j = jnp.asarray(seq_perm_np)

        ctx: dict[str, np.ndarray] = {}
        ctx["M0_Reactive"] = np.zeros(240, dtype=np.float64)
        ctx["M1_ConstCarrier"] = np.full(240, 0.65, dtype=np.float64)
        m2 = np.zeros(240, dtype=np.float64)
        mm = 0.5
        for ti, sq in enumerate(stream):
            m2[ti] = 2.0 * mm - 1.0
            mm = 0.85 * mm + 0.15 * (1.0 if sq[3] == "B" else 0.0)
        ctx["M2_1DOF_LeakyTracker"] = m2
        ctx["M2_Cond_1Step_Tracker"] = _eval_1step_tracker(stream)
        ctx["M2_Cond_2Step_SufficientTable"] = _eval_2step_sufficient_table(stream)
        ctx["M2_MinRNN"] = _eval_min_rnn(stream, CONF_SEED)

        Wp_add = jnp.zeros((1, 2, d_add), jnp.float32)
        Wp_conj = jnp.zeros((1, 2, d_conj), jnp.float32)
        dum_add = jnp.zeros((240, 1, 2, d_add), jnp.float32)
        dum_conj = jnp.zeros((240, 1, 2, d_conj), jnp.float32)

        pr_m4, r_m4, _, _, _, _ = run_conj(st0, Wp_conj, seq_j, drv_lut, drv_d, jnp.zeros(240, jnp.float32), w_2026, jax.random.PRNGKey(61001 + salt), slen_0, jnp.float32(0.0), dum_conj, jnp.int32(-1), jnp.int32(0), jnp.float32(0.0))
        ctx["M4_Static_288"] = np.asarray(pr_m4[:, 0], np.float64)
        r_stat_mean = {"V1_E": float(np.mean(r_m4[:, 0, 0])), "V4_E": float(np.mean(r_m4[:, 0, 1])), "PFC_E": float(np.mean(r_m4[:, 0, 2]))}

        mask_f = jnp.asarray([1.0] * 80 + [0.0] * 160, jnp.float32)
        pr_frz, _, _, _, _, _ = run_conj(st0, Wp_conj, seq_j, drv_lut, drv_d, mask_f, w_2026, jax.random.PRNGKey(61002 + salt), slen_0, jnp.float32(0.0), dum_conj, jnp.int32(-1), jnp.int32(0), jnp.float32(0.0))
        ctx["M5_Frozen_Ep1_288"] = np.asarray(pr_frz[:, 0], np.float64)

        pr_add, r_add, _, _, _, _ = run_add(st0, Wp_add, seq_j, drv_lut, drv_d, jnp.ones(240, jnp.float32), w_2026, jax.random.PRNGKey(61003 + salt), slen_0, jnp.float32(0.0), dum_add, jnp.int32(-1), jnp.int32(0), jnp.float32(0.0))
        ctx["M5a_Additive_288"] = np.asarray(pr_add[:, 0], np.float64)
        r_add_mean = {"V1_E": float(np.mean(r_add[:, 0, 0])), "V4_E": float(np.mean(r_add[:, 0, 1])), "PFC_E": float(np.mean(r_add[:, 0, 2]))}
        pl_shift_pct = float(100.0 * max(abs(r_add_mean[k] - r_stat_mean[k]) / max(r_stat_mean[k], 1e-6) for k in ("V1_E", "V4_E", "PFC_E")))

        pr_m5b0, _, _, _, _, w_traj = run_conj_rec(st0, Wp_conj, seq_j, drv_lut, drv_d, jnp.ones(240, jnp.float32), w_2026, jax.random.PRNGKey(61004 + salt), slen_0, jnp.float32(0.0), dum_conj, jnp.int32(-1), jnp.int32(0), jnp.float32(0.0))
        ctx["M5b_Conjunctive_288_0ms"] = np.asarray(pr_m5b0[:, 0], np.float64)

        pr_rep, _, _, _, _, _ = run_conj(st0, Wp_conj, seq_perm_j, drv_lut, drv_d, jnp.zeros(240, jnp.float32), w_2026, jax.random.PRNGKey(61005 + salt), slen_0, jnp.float32(1.0), w_traj, jnp.int32(-1), jnp.int32(0), jnp.float32(0.0))
        ctx["M5_OnlineReplay_288"] = np.asarray(pr_rep[:, 0], np.float64)

        pr_m5b80, _, _, _, _, _ = run_conj(st0, Wp_conj, seq_j, drv_lut, drv_d, jnp.ones(240, jnp.float32), w_2026, jax.random.PRNGKey(61006 + salt), slen_80, jnp.float32(0.0), dum_conj, jnp.int32(-1), jnp.int32(0), jnp.float32(0.0))
        ctx["M5b_Conjunctive_288_80ms"] = np.asarray(pr_m5b80[:, 0], np.float64)

        saved_ctx[tname] = ctx
        arms_sum: dict[str, Any] = {}
        for aname, arr in ctx.items():
            a12 = _auc_with_ci_and_mwu(arr[eval_idx], p4_dirs[eval_idx], rng_seed=CONF_SEED + salt + hash(aname) % 1000)
            a2 = _auc_with_ci_and_mwu(arr[ep2_idx], p4_dirs[ep2_idx], rng_seed=CONF_SEED + salt + 5000 + hash(aname) % 1000)
            arms_sum[aname] = {"ep12": a12, "ep2": a2}
            if aname == "M5_OnlineReplay_288":
                arms_sum[aname]["replayed_stream_ep12"] = _auc_with_ci_and_mwu(arr[eval_idx], p4_dirs_perm[eval_idx], rng_seed=CONF_SEED + salt + 8000)
        arm2_tasks[tname] = {
            "static_rates_hz": r_stat_mean,
            "plastic_m5a_rates_hz": r_add_mean,
            "plasticity_max_shift_pct": pl_shift_pct,
            "arms": arms_sum,
        }
        print(
            f"  Arm2[{tname}] PFC={r_add_mean['PFC_E']:.2f}Hz(shift={pl_shift_pct:.1f}%) "
            f"M5a={arms_sum['M5a_Additive_288']['ep12']['auc']:.3f}(ep2={arms_sum['M5a_Additive_288']['ep2']['auc']:.3f}) "
            f"M5b={arms_sum['M5b_Conjunctive_288_0ms']['ep12']['auc']:.3f} "
            f"1Step={arms_sum['M2_Cond_1Step_Tracker']['ep12']['auc']:.3f} "
            f"MinRNN={arms_sum['M2_MinRNN']['ep12']['auc']:.3f} "
            f"Replay(u)={arms_sum['M5_OnlineReplay_288']['ep12']['auc']:.3f}",
            flush=True,
        )

    d1_a = arm2_tasks["1st_order_80_20"]["arms"]
    d2_a = arm2_tasks["2nd_order_p1p3_xor_det"]["arms"]
    arm2_checks = {
        "pfc_e_lt_30_all": all(arm2_tasks[t]["plastic_m5a_rates_hz"]["PFC_E"] < 30.0 for t in ("1st_order_80_20", "2nd_order_p1p3_xor_det", "2nd_order_p1p3_xor_80_20")),
        "plasticity_shift_lt_15pct_all": all(arm2_tasks[t]["plasticity_max_shift_pct"] < 15.0 for t in ("1st_order_80_20", "2nd_order_p1p3_xor_det", "2nd_order_p1p3_xor_80_20")),
        "d1_m5a_ep2_ge_0p65": bool(d1_a["M5a_Additive_288"]["ep2"]["auc"] >= 0.65),
        "d1_m5a_gt_static_replay_frozen_ep2": bool(
            d1_a["M5a_Additive_288"]["ep2"]["auc"] > max(d1_a["M4_Static_288"]["ep2"]["auc"], d1_a["M5_OnlineReplay_288"]["ep2"]["auc"], d1_a["M5_Frozen_Ep1_288"]["ep2"]["auc"])
        ),
        "d2_det_m5a_ep12_ge_0p58": bool(d2_a["M5a_Additive_288"]["ep12"]["auc"] >= 0.58),
        "d2_det_m5a_gt_1step_and_minrnn": bool(
            d2_a["M5a_Additive_288"]["ep12"]["auc"] > max(d2_a["M2_Cond_1Step_Tracker"]["ep12"]["auc"], d2_a["M2_MinRNN"]["ep12"]["auc"])
        ),
        "d2_det_controls_in_chance_band_40_60": {
            k: bool(0.40 <= d2_a[k]["ep12"]["auc"] <= 0.60)
            for k in ("M2_Cond_1Step_Tracker", "M4_Static_288", "M5_OnlineReplay_288")
        },
    }

    # =========================================================================
    # ARM 3 — Exploratory Integrated Closed-Loop Predictive Control (seed 2026)
    # =========================================================================
    print("[CONF-2026 Arm 3] Running exploratory integrated predictive control (C4_LeadTonic & Pop20_IndepNoise)...", flush=True)
    arm3_out: dict[str, Any] = {}
    for ctrl_name, use_pop20 in (("C4_LeadTonic", False), ("C4_LT_Pop20_IndepNoise", True)):
        arm3_out[ctrl_name] = {}
        for tname in ("1st_order_80_20", "2nd_order_p1p3_xor_80_20"):
            arm3_out[ctrl_name][tname] = {}
            pk_store: dict[str, np.ndarray] = {}
            for aname in ("M0_Reactive", "M2_Cond_1Step_Tracker", "M4_Static_288", "M5_Frozen_Ep1_288", "M5_OnlineReplay_288", "M5b_Conjunctive_288_0ms"):
                n_tr = int(eval_idx.size)
                rng_e = np.random.default_rng(CONF_SEED + 66000)
                rng_n = np.random.default_rng(CONF_SEED + 67000)
                p = np.zeros((n_tr, 2), dtype=np.float64)
                v = np.zeros((n_tr, 2), dtype=np.float64)
                ff = np.zeros((n_tr, 4), dtype=np.float64)
                fs1 = np.zeros((n_tr, 4), dtype=np.float64)
                lst_b = None
                peak_r = np.zeros(n_tr, dtype=np.float64)
                hold_ok = np.ones(n_tr, dtype=bool)
                c_ev = np.clip(saved_ctx[tname][aname][eval_idx], -1.5, 1.5)
                d_ev = saved_dirs[tname][eval_idx]
                for st in range(30):
                    up = _enc(p)
                    ff = (1.0 - af) * ff + af * up
                    fs1 = (1.0 - as1) * fs1 + as1 * up
                    on1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (ff - fs1)))
                    off1 = np.minimum(2.0, np.maximum(0.0, T2_GAIN_DIFF * (fs1 - ff)))
                    psi = np.concatenate([ff, on1, off1], axis=1)
                    ma = CALIBRATED_G_D * (psi @ W_lt.T)
                    bx = -float(G_PRED_FROZEN) * c_ev * (1.0 if st < 15 else 0.35)
                    ma[:, 0] += np.maximum(0.0, bx)
                    ma[:, 1] += np.maximum(0.0, -bx)
                    if use_pop20:
                        drv = np.zeros((n_tr, 200), dtype=np.float32)
                        ed = np.hypot(p[:, 0], p[:, 1])
                        drv[:, NONMOTOR_E_200] = (CALIBRATED_G_D * ed / (ed + D0))[:, None]
                        en = rng_n.normal(0.0, 0.35, size=(n_tr, 200))
                        for mi, pool in enumerate(MOTOR_POOLS_20):
                            drv[:, pool] = np.maximum(0.0, ma[:, mi : mi + 1] + tonic_20[None, :] + en[:, pool])
                        ob = _v200_0(jnp.asarray(drv)) if lst_b is None else _v200_n(jnp.asarray(drv), lst_b)
                        spk = np.asarray(ob["spikes"], dtype=np.float32)
                        lst_b = ob["lif_state"]
                        r0 = spk[:, :, MOTOR_POOLS_20[0]].sum(axis=(1, 2)) / (20.0 * DT_S)
                        r1 = spk[:, :, MOTOR_POOLS_20[1]].sum(axis=(1, 2)) / (20.0 * DT_S)
                        r2 = spk[:, :, MOTOR_POOLS_20[2]].sum(axis=(1, 2)) / (20.0 * DT_S)
                        r3 = spk[:, :, MOTOR_POOLS_20[3]].sum(axis=(1, 2)) / (20.0 * DT_S)
                        raw = gain_match_200 * np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)
                    else:
                        drv = np.zeros((n_tr, 100), dtype=np.float32)
                        ed = np.hypot(p[:, 0], p[:, 1])
                        drv[:, 20:80] = (CALIBRATED_G_D * ed / (ed + D0))[:, None]
                        for mi, pool in enumerate(MOTOR_POOLS):
                            drv[:, pool] = np.maximum(0.0, ma[:, mi : mi + 1] + tonic_5[None, :])
                        ob = _v100_0(jnp.asarray(drv)) if lst_b is None else _v100_n(jnp.asarray(drv), lst_b)
                        spk = np.asarray(ob["spikes"], dtype=np.float32)
                        lst_b = ob["lif_state"]
                        r0 = spk[:, :, MOTOR_POOLS[0]].sum(axis=(1, 2)) / (5.0 * DT_S)
                        r1 = spk[:, :, MOTOR_POOLS[1]].sum(axis=(1, 2)) / (5.0 * DT_S)
                        r2 = spk[:, :, MOTOR_POOLS[2]].sum(axis=(1, 2)) / (5.0 * DT_S)
                        r3 = spk[:, :, MOTOR_POOLS[3]].sum(axis=(1, 2)) / (5.0 * DT_S)
                        raw = np.stack([F0_DECODER * (r0 - r1) / 60.0, F0_DECODER * (r2 - r3) / 60.0], axis=1)
                    act = np.clip(raw, -6.0, 6.0)
                    fe = np.zeros((n_tr, 2), dtype=np.float64)
                    if 10 <= st < 20:
                        fe[:, 0] = 0.85 * d_ev
                    fe += rng_e.normal(0.0, 0.10, size=(n_tr, 2))
                    a_acc = act + fe - 0.50 * v
                    p = p + DT_S * v + 0.5 * (DT_S ** 2) * a_acc
                    v = v + DT_S * a_acc
                    rad = np.linalg.norm(p, axis=1)
                    if st >= 10:
                        peak_r = np.maximum(peak_r, rad)
                    hold_ok &= (rad <= 0.50)
                pk_store[aname] = peak_r
                arm3_out[ctrl_name][tname][aname] = {
                    "peak_r_mean": float(np.mean(peak_r)),
                    "valid_rate_r050": float(np.mean(hold_ok)),
                }
            # Paired trial-level peak_r t-test for M5b vs key comparators
            for comp in ("M0_Reactive", "M2_Cond_1Step_Tracker", "M5_OnlineReplay_288"):
                diff = pk_store["M5b_Conjunctive_288_0ms"] - pk_store[comp]
                t_s, t_p = stats.ttest_1samp(diff, 0.0)
                arm3_out[ctrl_name][tname][f"trial_contrast__M5b_minus_{comp}"] = {
                    "mean_delta": float(np.mean(diff)),
                    "t_stat": float(t_s) if math.isfinite(float(t_s)) else None,
                    "t_p": float(t_p) if math.isfinite(float(t_p)) else None,
                }
            print(
                f"  Arm3[{ctrl_name}|{tname}] M0={arm3_out[ctrl_name][tname]['M0_Reactive']['peak_r_mean']:.4f} "
                f"1Step={arm3_out[ctrl_name][tname]['M2_Cond_1Step_Tracker']['peak_r_mean']:.4f} "
                f"M5b={arm3_out[ctrl_name][tname]['M5b_Conjunctive_288_0ms']['peak_r_mean']:.4f} "
                f"Replay={arm3_out[ctrl_name][tname]['M5_OnlineReplay_288']['peak_r_mean']:.4f}",
                flush=True,
            )

    arm3_checks = {
        "valid_r050_ge_0p98": bool(arm3_out["C4_LeadTonic"]["1st_order_80_20"]["M5b_Conjunctive_288_0ms"]["valid_rate_r050"] >= 0.98 and arm3_out["C4_LeadTonic"]["2nd_order_p1p3_xor_80_20"]["M5b_Conjunctive_288_0ms"]["valid_rate_r050"] >= 0.98),
        "d1_m5b_lt_m0_and_replay": bool(arm3_out["C4_LeadTonic"]["1st_order_80_20"]["M5b_Conjunctive_288_0ms"]["peak_r_mean"] < min(arm3_out["C4_LeadTonic"]["1st_order_80_20"]["M0_Reactive"]["peak_r_mean"], arm3_out["C4_LeadTonic"]["1st_order_80_20"]["M5_OnlineReplay_288"]["peak_r_mean"])),
        "d2_m5b_lt_1step": bool(arm3_out["C4_LeadTonic"]["2nd_order_p1p3_xor_80_20"]["M5b_Conjunctive_288_0ms"]["peak_r_mean"] < arm3_out["C4_LeadTonic"]["2nd_order_p1p3_xor_80_20"]["M2_Cond_1Step_Tracker"]["peak_r_mean"]),
    }

    receipt = {
        "schema_version": "fixation_glo_confirmatory_2026_v2_receipt",
        "protocol_id": "FIXATION-GLO-CONFIRMATORY-2026-V2",
        "spec_sha": SPEC_SHA,
        "owner_authorization": "HN explicit authorization 2026-12-20 14:37 for SPEC_FIXATION_GLO_CONFIRMATORY_2026_V2 (Arms 1-3)",
        "single_pass_no_retuning": True,
        "seed": CONF_SEED,
        "seed_2026_executed": True,
        "epistemic_scope": "single_held_out_seed_independent_computational_check_not_broad_replication",
        "zero_omissions_verified": True,
        "oglo_omission_firewall_intact": True,
        "k_v_neural_arms": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "s_est_free_readout": True,
        "v4_spont_base_frozen": V4_SPONT_BASE_FROZEN,
        "g_pred_frozen": G_PRED_FROZEN,
        "gain_match_200": gain_match_200,
        "wall_clock_s": float(time.perf_counter() - t0),
        "arm1_control_and_covariance": {
            "regimes": arm1_out,
            "block10_covariance_contrasts": arm1_cov_contrasts,
            "criteria_checks": arm1_checks,
        },
        "arm2_full288_contextual_computation": {
            "tasks": arm2_tasks,
            "criteria_checks": arm2_checks,
        },
        "arm3_exploratory_integrated_control": {
            "results": arm3_out,
            "criteria_checks": arm3_checks,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[CONF-2026 V2 DONE] Wrote {OUT_JSON} in {receipt['wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
