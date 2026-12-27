"""Continuous long-timescale multi-area laminar adaptation & habituation (SPEC_v0.1.md).

Extends the Stage 6f 7-area laminar hierarchy (V1->V2->V4->TEO->LIP->FEF->PFC,
S/M/D layers + PV) from isolated trials to continuous non-reset multi-block
streams coupling four nested timescales:
  1. Fast synaptic depression (STD): tau_std = 0.95 s (within-trial/cycle).
  2. Intermediate contextual/tempo cascade: tau_ctx = 2.4 s + Schmitt-IOI.
  3. Slow spike-frequency adaptation / block habituation (h_hab): tau_hab in [5, 60] s.
  4. Slow predictive & homeostatic plasticity (w_slow, hdp_off): tau_plast in [10, 300] s.

Zero trial resets, zero oracle flags (use_is_stim_flag = False), zero empirical
omission data accessed (empirical_omission_data_accessed = False).
Confirmatory seeds LT_HAB_CONF_SEEDS_8_LOCKED = [12327..12334] are forbidden here.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jomission.fixation_hierarchy.gain_budget import AREAS_7, compute_gain_budget_factors

LT_HAB_DEV_SEEDS_3: list[int] = [12301, 12302, 12303]
LT_HAB_CONF_SEEDS_8_LOCKED: list[int] = [12327, 12328, 12329, 12330, 12331, 12332, 12333, 12334]

_FORBIDDEN_LTHAB: tuple[tuple[int, int], ...] = (
    (1377, 1377),
    (2018, 2042),
    (2050, 2057),
    (3018, 3034),
    (4018, 4034),
    (5027, 5034),
    (6027, 6034),
    (7027, 7034),
    (8027, 8034),
    (12327, 12334),  # locked confirmatory registry
)

LAYER_NAMES: tuple[str, ...] = ("M", "S", "D")
STIM_MS: float = 531.0
DELAY_MS: float = 500.0
CYCLE_MS: float = STIM_MS + DELAY_MS  # 1031.0 ms
FIXATION_MS: float = 500.0


def validate_lthab_dev_seeds(seeds: list[int]) -> None:
    """Enforce disjoint dev-seed firewall (forbids retired and locked confirmatory seeds)."""
    if not seeds:
        raise ValueError("laminar-longterm-habituation: seeds must be non-empty")
    for s in seeds:
        sv = int(s)
        for lo, hi in _FORBIDDEN_LTHAB:
            if lo <= sv <= hi:
                raise RuntimeError(
                    f"laminar-longterm-habituation: seed {sv} forbidden "
                    f"(overlaps retired/locked range [{lo}..{hi}])"
                )


def validate_lthab_conf_seeds(seeds: list[int]) -> None:
    """Validate that seeds belong strictly to the authorized confirmatory registry [12327..12334]."""
    if not seeds:
        raise ValueError("laminar-longterm-habituation: confirmatory seeds must be non-empty")
    allowed = set(LT_HAB_CONF_SEEDS_8_LOCKED)
    for s in seeds:
        sv = int(s)
        if sv not in allowed:
            raise RuntimeError(
                f"laminar-longterm-habituation: seed {sv} outside authorized confirmatory set {LT_HAB_CONF_SEEDS_8_LOCKED}"
            )


@dataclass(frozen=True)
class LongTermHabConfig:
    """Parameters for the 4-timescale continuous 7-area laminar habituation stream."""

    areas: tuple[str, ...] = AREAS_7
    n_feat: int = 2
    dt_ms: float = 5.0
    # Fast / intermediate tiers (matching Stage 6f hierarchy_7area)
    tau_e_ms: float = 18.0
    tau_pv_ms: float = 10.0
    tau_std_ms: float = 950.0
    tau_nmda_ms: float = 480.0
    tau_ctx_ms: float = 2400.0
    noise_sd: float = 0.55
    # Slow tier 3: SFA / block habituation
    tau_hab_s: float = 25.0
    hab_gain: float = 0.42
    hab_max: float = 1.5
    hab_baseline_hz: float = 4.6
    # Slow tier 4: online predictive plasticity & homeostatic stabilizer
    tau_plast_s: float = 60.0
    eta_plast: float = 0.14
    w_max: float = 1.0
    plast_gain_hz: float = 2.4
    decouple_surprise_baseline: bool = False
    tau_surp_base_s: float = 20.0
    tau_hdp_s: float = 120.0
    hdp_gain: float = 0.18
    r_setpoint_hz: float = 5.2
    # Schmitt-IOI blind timing tracker
    schmitt_on_th: float = 0.80
    schmitt_off_th: float = 0.04
    schmitt_refr_frac: float = 0.55
    schmitt_eta_t: float = 0.35
    schmitt_t_init_s: float = 0.70
    # Hard firewall markers
    use_is_stim_flag: bool = False
    empirical_omission_data_accessed: bool = False


def generate_multiblock_stream(
    *,
    seed: int,
    n_trials: int,
    block_mode: str = "alternating",
    trials_per_block: int = 15,
    dt_ms: float = 5.0,
    perturb_every: int = 5,
    allow_confirmatory: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a continuous non-reset multi-block stimulus stream (531 ms stim / 500 ms delay).

    Args:
        seed: Dev PRNG seed for random blocks and perturbation placement.
        n_trials: Total number of consecutive 4-slot trials (zero state resets).
        block_mode: ``"alternating"`` (AAAB / RRRR / BBBA / RRRR ...) or ``"random_only"``.
        trials_per_block: Number of trials per block segment.
        dt_ms: Integration step in ms.
        perturb_every: Insert one unannounced single-slot omission every k trials (0 = none).
        allow_confirmatory: If True, validate against authorized confirmatory set [12327..12334].

    Returns:
        ``(stream, meta)`` where ``stream`` has shape ``(T, 2)`` in ``float32``.
    """
    if allow_confirmatory:
        validate_lthab_conf_seeds([seed])
    else:
        validate_lthab_dev_seeds([seed])
    if n_trials < 1 or trials_per_block < 1:
        raise ValueError("n_trials and trials_per_block must be >= 1")
    rng = np.random.default_rng(int(seed) + 77_000)

    n_fix = int(round(FIXATION_MS / dt_ms))
    n_stim = int(round(STIM_MS / dt_ms))
    n_delay = int(round(DELAY_MS / dt_ms))
    n_slot = n_stim + n_delay
    n_trial = 4 * n_slot
    total_steps = n_fix + n_trials * n_trial

    stream = np.zeros((total_steps, 2), dtype=np.float32)
    trial_records: list[dict[str, Any]] = []
    block_pattern = ("AAAB", "RRRR", "BBBA", "RRRR")

    for ti in range(n_trials):
        b_idx = ti // trials_per_block
        if block_mode == "random_only":
            b_type = "RRRR"
        elif block_mode == "alternating":
            b_type = block_pattern[b_idx % len(block_pattern)]
        else:
            raise ValueError(f"Unknown block_mode: {block_mode!r}")

        is_struct = b_type in ("AAAB", "BBBA")
        if b_type == "AAAB":
            toks = [0, 0, 0, 1]
        elif b_type == "BBBA":
            toks = [1, 1, 1, 0]
        else:
            toks = [int(x) for x in rng.integers(0, 2, size=4)]

        omit_slot: int | None = None
        if perturb_every > 0 and ((ti + 1) % perturb_every == 0):
            omit_slot = int(rng.choice([1, 2, 3]))  # p2, p3, or p4 (0-indexed 1..3)

        t0 = n_fix + ti * n_trial
        slot_spans: list[tuple[int, int]] = []
        delay_spans: list[tuple[int, int]] = []
        for s_idx in range(4):
            s0 = t0 + s_idx * n_slot
            s1 = s0 + n_stim
            d1 = s1 + n_delay
            slot_spans.append((s0, s1))
            delay_spans.append((s1, d1))
            if omit_slot is None or s_idx != omit_slot:
                stream[s0:s1, toks[s_idx]] = 1.0

        trial_records.append(
            {
                "trial_idx": ti,
                "block_idx": b_idx,
                "block_pos": ti % trials_per_block,
                "block_type": b_type,
                "is_structured": is_struct,
                "tokens": toks,
                "omit_slot": omit_slot,
                "t_start": t0,
                "t_end": t0 + n_trial,
                "slot_spans": slot_spans,
                "delay_spans": delay_spans,
            }
        )

    meta: dict[str, Any] = {
        "seed": int(seed),
        "n_trials": int(n_trials),
        "block_mode": block_mode,
        "trials_per_block": int(trials_per_block),
        "dt_ms": float(dt_ms),
        "n_fix": n_fix,
        "n_stim": n_stim,
        "n_delay": n_delay,
        "n_trial": n_trial,
        "total_steps": total_steps,
        "duration_s": float(total_steps * dt_ms * 1e-3),
        "trials": trial_records,
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
    }
    return stream, meta


def _make_init_state(seed: int, cfg: LongTermHabConfig) -> tuple[Any, ...]:
    n_k = len(cfg.areas)
    n_f = int(cfg.n_feat)
    return (
        jnp.full((n_k, 3), 4.5, dtype=jnp.float32),          # r_e
        jnp.full((n_k,), 6.0, dtype=jnp.float32),             # r_pv
        jnp.ones((n_f,), dtype=jnp.float32),                  # x_std
        jnp.full((n_f,), 1.0 / n_f, dtype=jnp.float32),       # ctx_p
        jnp.float32(0.0),                                     # env_v0
        jnp.float32(0.0),                                     # hi
        jnp.float32(0.0),                                     # el_s
        jnp.float32(cfg.schmitt_t_init_s),                    # t_hat
        jnp.float32(0.0),                                     # prev_ev
        jnp.float32(0.0),                                     # ph_s
        jnp.float32(0.0),                                     # n_valid
        # Slow tier 3: SFA / block habituation state per (area, layer)
        jnp.zeros((n_k, 3), dtype=jnp.float32),               # h_hab
        # Slow tier 4: online predictive transition weights & homeostatic offset
        jnp.full((n_f,), 1.0 / n_f, dtype=jnp.float32),       # h_prev
        jnp.full((n_f, n_f), 0.5 / n_f, dtype=jnp.float32),   # w_slow in [0, w_max]
        jnp.float32(0.0),                                     # surprise_tr
        jnp.float32(0.0),                                     # surp_ema
        jnp.zeros((n_k,), dtype=jnp.float32),                 # hdp_off
        jax.random.PRNGKey(int(seed)),                        # rng
    )


def run_continuous_lthab_stream(
    seed: int,
    stim_stream: np.ndarray,
    cfg: LongTermHabConfig,
    *,
    arm: str = "Full",
    init_state: tuple[Any, ...] | None = None,
    return_state: bool = False,
    allow_confirmatory: bool = False,
) -> dict[str, Any]:
    """Run one continuous non-reset 4-timescale laminar stream on CPU/JAX.

    Arms:
      - ``"Full"``: all 4 timescales active (STD + ctx + slow h_hab + slow w_slow/hdp).
      - ``"C0_FastOnly"``: freezes slow habituation (hab_gain=0) and plasticity (eta_plast=0, hdp_gain=0).
      - ``"C1_NoPlasticity"``: keeps slow habituation active, freezes w_slow (eta_plast=0).
      - ``"C2_RandomOnly"``: identical dynamics to ``"Full"`` (paired with random_only stream).
    """
    if allow_confirmatory:
        validate_lthab_conf_seeds([seed])
    else:
        validate_lthab_dev_seeds([seed])
    if arm not in ("Full", "C0_FastOnly", "C1_NoPlasticity", "C2_RandomOnly"):
        raise ValueError(f"Unknown arm: {arm!r}")

    hab_active = 0.0 if arm == "C0_FastOnly" else 1.0
    plast_active = 0.0 if arm in ("C0_FastOnly", "C1_NoPlasticity") else 1.0
    hdp_active = 0.0 if arm == "C0_FastOnly" else 1.0

    n_k = len(cfg.areas)
    n_f = int(cfg.n_feat)
    dt_ms = float(cfg.dt_ms)
    dt_s = float(dt_ms * 1e-3)

    gb = compute_gain_budget_factors(
        n_k, base_ff_gain=0.62, v1_ms_scale=1.0, v1_ss_scale=1.0, target_total_ff_gain=1.0, r_ceiling_hz=17.5
    )
    ff_gains = jnp.asarray(gb["ff_gains"], dtype=jnp.float32)

    dec_e = jnp.float32(math.exp(-dt_ms / cfg.tau_e_ms))
    dec_pv = jnp.float32(math.exp(-dt_ms / cfg.tau_pv_ms))
    dec_std = jnp.float32(math.exp(-dt_ms / cfg.tau_std_ms))
    dec_env = jnp.float32(math.exp(-dt_ms / 850.0))
    dec_ctx = jnp.float32(math.exp(-dt_ms / cfg.tau_ctx_ms))
    dec_hab = jnp.float32(math.exp(-dt_s / cfg.tau_hab_s))
    dec_surp = jnp.float32(math.exp(-dt_ms / 420.0))
    dec_surp_base = jnp.float32(math.exp(-dt_s / cfg.tau_surp_base_s))
    dec_hdp = jnp.float32(math.exp(-dt_s / cfg.tau_hdp_s))
    decouple_surp = jnp.float32(1.0 if cfg.decouple_surprise_baseline else 0.0)
    alpha_plast = jnp.float32(plast_active * cfg.eta_plast * (1.0 - math.exp(-1.031 / cfg.tau_plast_s)) * 60.0)
    h_gain = jnp.float32(hab_active * cfg.hab_gain)
    h_max = jnp.float32(cfg.hab_max)
    h_base = jnp.float32(cfg.hab_baseline_hz)
    w_max = jnp.float32(cfg.w_max)
    plast_g = jnp.float32(plast_active * cfg.plast_gain_hz)
    hdp_g = jnp.float32(hdp_active * cfg.hdp_gain)
    r_set = jnp.float32(cfg.r_setpoint_hz)
    noise_sd = jnp.float32(cfg.noise_sd)
    h_weights = jnp.asarray([(kk / max(1, n_k - 1)) ** 2 for kk in range(n_k)], dtype=jnp.float32)

    on_th = jnp.float32(cfg.schmitt_on_th)
    off_th = jnp.float32(cfg.schmitt_off_th)
    refr_frac = jnp.float32(cfg.schmitt_refr_frac)
    eta_t = jnp.float32(cfg.schmitt_eta_t)

    state0 = _make_init_state(seed, cfg) if init_state is None else init_state
    stim_j = jnp.asarray(stim_stream, dtype=jnp.float32)

    @jax.jit
    def _run(carry0: tuple[Any, ...], st: jax.Array):
        def _step(carry: tuple[Any, ...], u_t: jax.Array):
            (
                r_e, r_pv, x_std, ctx_p, env_v0,
                hi, el_s, t_hat, prev_ev, ph_s, n_valid,
                h_hab, h_prev, w_slow, surp_tr, surp_ema, hdp_off,
                rng,
            ) = carry
            rng, k_e, k_pv = jax.random.split(rng, 3)

            u_sum = jnp.sum(u_t)
            d_feat = u_t * (0.45 + 0.55 * x_std)
            d_total = jnp.sum(d_feat)

            # Blind causal Schmitt-IOI timing tracker (zero oracle flags)
            ev0 = jnp.clip(u_sum, 0.0, 1.5)
            env_v0_n = jnp.maximum(ev0, env_v0 * dec_env)
            refr_eff = jnp.maximum(0.35, refr_frac * t_hat)
            rising = (hi < 0.5) & (ev0 >= on_th) & (prev_ev < on_th) & (el_s >= refr_eff)
            falling = (hi > 0.5) & (ev0 <= off_th)
            hi_n = jnp.where(rising, 1.0, jnp.where(falling, 0.0, hi))
            unlocked = n_valid < 0.5
            max_valid_ioi = jnp.where(unlocked, jnp.float32(1.65), jnp.minimum(2.40, 1.45 * t_hat))
            valid_ioi = rising & (el_s >= 0.45) & (el_s <= max_valid_ioi)
            t_hat_n = jnp.where(valid_ioi, jnp.where(unlocked, el_s, (1.0 - eta_t) * t_hat + eta_t * el_s), t_hat)
            n_valid_n = jnp.where(valid_ioi, n_valid + 1.0, n_valid)
            el_s_n = jnp.where(rising, 0.0, el_s + dt_s)
            ph_s_n = jnp.where(rising, 0.0, ph_s + dt_s)

            phase_frac = (ph_s_n % jnp.maximum(0.4, t_hat_n)) / jnp.maximum(0.4, t_hat_n)
            in_post_onset = (phase_frac >= 0.04) & (phase_frac <= 0.48)
            win_causal = jnp.where(
                in_post_onset, jnp.exp(-0.5 * ((phase_frac - 0.24) / 0.11) ** 2), 0.0
            ) * jnp.where(ph_s_n >= 0.85 * jnp.maximum(0.4, t_hat_n), 1.0, 0.0)
            rel_env = env_v0_n / jnp.maximum(0.05, jnp.maximum(env_v0_n, 0.25))
            silent_factor = jnp.clip(1.0 - 2.0 * ev0, 0.0, 1.0)
            gate_omit = jnp.clip(win_causal * silent_factor * jnp.where(env_v0_n > 0.12, rel_env, 0.0), 0.0, 1.0)

            # Intermediate contextual predictor (tau_ctx = 2.4 s)
            ctx_n = ctx_p * dec_ctx + (1.0 - dec_ctx) * (u_t / jnp.maximum(1.0, u_sum)) * jnp.where(u_sum > 0.1, 1.0, 0.0)
            ctx_n = jnp.where(u_sum > 0.1, ctx_n / jnp.maximum(1e-6, jnp.sum(ctx_n)), ctx_p)
            pe_feat = jnp.maximum(0.0, d_feat - 0.65 * ctx_p * jnp.where(u_sum > 0.1, 1.0, 0.0))
            pe_total = jnp.sum(pe_feat)

            # Slow tier 4: online causal predictive plasticity w_slow in [0, w_max]
            onset_ev = (u_sum >= 0.5) & (prev_ev < 0.5)
            u_norm = u_t / jnp.maximum(1e-6, u_sum)
            pred_raw = jnp.clip(h_prev @ w_slow, 0.01, 1.0)
            pred_p = pred_raw / jnp.maximum(1e-6, jnp.sum(pred_raw))
            surp_onset = jnp.clip(1.0 - jnp.sum(u_norm * pred_p), 0.0, 1.0)
            w_cand = jnp.clip(w_slow + alpha_plast * jnp.outer(h_prev, u_norm - pred_p), 0.0, w_max)
            do_tr = onset_ev & (plast_active > 0.5)
            h_prev_n = jnp.where(onset_ev, u_norm, h_prev)
            w_slow_n = jnp.where(do_tr, w_cand, w_slow)
            surp_tr_n = jnp.where(onset_ev, surp_onset, surp_tr * dec_surp)
            surp_ema_n = surp_ema * dec_surp_base + (1.0 - dec_surp_base) * surp_tr_n
            surp_eff = jnp.where(
                decouple_surp > 0.5, jnp.maximum(0.0, surp_tr_n - surp_ema_n), surp_tr_n
            )

            n_e_noise = jax.random.normal(k_e, (n_k, 3), dtype=jnp.float32) * noise_sd
            n_pv_noise = jax.random.normal(k_pv, (n_k,), dtype=jnp.float32) * (0.6 * noise_sd)
            fb_pfc = 0.08 * jnp.maximum(0.0, r_e[n_k - 1, 2] - 4.5)

            r_e_new = []
            r_pv_new = []
            for kk in range(n_k):
                hk = h_weights[kk]
                hab_atten = 1.0 / (1.0 + h_gain * h_hab[kk])
                if kk == 0:
                    ff_m = (9.0 * d_total + 3.2 * pe_total) * hab_atten[0]
                    ms_gain = 0.58
                    ss_gain = 0.22
                    lo_scale = 1.0
                else:
                    g_hop = ff_gains[kk - 1]
                    ff_m = (0.72 * g_hop * r_e[kk - 1, 1]) * hab_atten[0]
                    ms_gain = 0.55
                    ss_gain = 0.16
                    lo_scale = 1.0 + 0.35 * (kk / max(1, n_k - 1))

                omit_boost = gate_omit * (2.6 if kk == n_k - 1 else (1.1 if kk == n_k - 2 else 0.0))
                tr_surp_boost = plast_g * hk * surp_eff
                inh_k = 0.28 * (r_pv[kk] - 5.0)
                hdp_k = hdp_g * hdp_off[kk]

                t_m = jnp.clip(4.2 + ff_m - inh_k + 0.45 * omit_boost + hdp_k + n_e_noise[kk, 0], 0.5, 28.0)
                pe_s = pe_total if kk == 0 else jnp.float32(0.0)
                t_s = jnp.clip(
                    (4.0 + ms_gain * (r_e[kk, 0] - 4.0) + ss_gain * (r_e[kk, 1] - 4.0)
                     + lo_scale * 1.1 * pe_s + tr_surp_boost + omit_boost - inh_k + hdp_k)
                    * hab_atten[1]
                    + n_e_noise[kk, 1],
                    0.5,
                    28.0,
                )
                t_d = jnp.clip(
                    (3.8 + 0.42 * (r_e[kk, 1] - 4.0) + fb_pfc + 0.65 * tr_surp_boost
                     + 0.55 * omit_boost - 0.65 * inh_k + hdp_k)
                    * hab_atten[2]
                    + n_e_noise[kk, 2],
                    0.5,
                    28.0,
                )
                re_k = jnp.clip(
                    jnp.stack([
                        t_m + (r_e[kk, 0] - t_m) * dec_e,
                        t_s + (r_e[kk, 1] - t_s) * dec_e,
                        t_d + (r_e[kk, 2] - t_d) * dec_e,
                    ]),
                    0.5,
                    28.0,
                )
                tpv_k = jnp.clip(5.2 + 0.48 * (jnp.mean(re_k) - 4.5) + n_pv_noise[kk], 1.0, 40.0)
                rpv_k = tpv_k + (r_pv[kk] - tpv_k) * dec_pv
                r_e_new.append(re_k)
                r_pv_new.append(rpv_k)

            r_e_arr = jnp.stack(r_e_new, axis=0)
            r_pv_arr = jnp.stack(r_pv_new, axis=0)
            x_std_n = jnp.clip(1.0 - (1.0 - x_std) * dec_std - 0.18 * (u_t * dt_s * 12.0), 0.25, 1.0)
            # Slow tier 3 update: area/layer habituation state
            drive_hab = jnp.maximum(0.0, (r_e_arr - h_base) / 6.0)
            h_hab_n = jnp.where(
                hab_active > 0.5,
                jnp.clip(h_hab * dec_hab + (1.0 - dec_hab) * drive_hab, 0.0, h_max),
                jnp.zeros_like(h_hab),
            )
            # Slow tier 4 homeostatic rate stabilizer
            mean_area_r = jnp.mean(r_e_arr, axis=1)
            hdp_off_n = jnp.where(
                hdp_active > 0.5,
                jnp.clip(hdp_off * dec_hdp + (1.0 - dec_hdp) * (r_set - mean_area_r), -2.5, 2.5),
                jnp.zeros_like(hdp_off),
            )

            next_carry = (
                r_e_arr, r_pv_arr, x_std_n, ctx_n, env_v0_n,
                hi_n, el_s_n, t_hat_n, ev0, ph_s_n, n_valid_n,
                h_hab_n, h_prev_n, w_slow_n, surp_tr_n, surp_ema_n, hdp_off_n,
                rng,
            )
            return next_carry, (r_e_arr, r_pv_arr, gate_omit, t_hat_n, h_hab_n, w_slow_n, surp_tr_n)

        return jax.lax.scan(_step, carry0, st)

    t0 = time.perf_counter()
    final_carry, outs = _run(state0, stim_j)
    r_e, r_pv, gate_t, t_hat_t, h_hab, w_slow, surp_t = outs
    out: dict[str, Any] = {
        "arm": arm,
        "seed": int(seed),
        "r_e": np.asarray(r_e, dtype=np.float64),
        "r_pv": np.asarray(r_pv, dtype=np.float64),
        "gate_t": np.asarray(gate_t, dtype=np.float64),
        "t_hat_t": np.asarray(t_hat_t, dtype=np.float64),
        "h_hab": np.asarray(h_hab, dtype=np.float64),
        "w_slow": np.asarray(w_slow, dtype=np.float64),
        "surp_t": np.asarray(surp_t, dtype=np.float64),
        "elapsed_s": float(time.perf_counter() - t0),
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
    }
    if return_state:
        out["final_state"] = final_carry
    return out


def compute_t8b_gain_decomposition(vec_a: np.ndarray, vec_b: np.ndarray) -> dict[str, Any]:
    """LANSA T8B constant-gain null decomposition for vector change ``delta = vec_b - vec_a``.

    Projects ``delta`` onto the baseline template direction ``vec_a``.
    Flags ``gain_share > 0.90`` as amplitude modulation per SPEC_v0.1.md §4 falsifier.
    """
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    delta = b - a
    denom_d = float(np.dot(delta, delta))
    denom_a = float(np.dot(a, a))
    if denom_d <= 1e-18 or denom_a <= 1e-18:
        return {
            "gain_share": 0.0,
            "compositional_share": 0.0,
            "gain_factor": 1.0,
            "delta_norm": float(math.sqrt(max(0.0, denom_d))),
            "amplitude_modulation_flag": False,
        }
    c = float(np.dot(delta, a) / denom_a)
    proj = c * a
    gain_share = float(np.clip(np.dot(proj, proj) / denom_d, 0.0, 1.0))
    return {
        "gain_share": gain_share,
        "compositional_share": float(1.0 - gain_share),
        "gain_factor": float(1.0 + c),
        "delta_norm": float(math.sqrt(denom_d)),
        "amplitude_modulation_flag": bool(gain_share > 0.90),
    }


def _linear_slope(x: np.ndarray, y: np.ndarray) -> float:
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    denom = float(np.sum((x - xm) ** 2))
    if denom <= 1e-18:
        return 0.0
    return float(np.sum((x - xm) * (y - ym)) / denom)


def run_lthab_arm_metrics(
    res: dict[str, Any],
    meta: dict[str, Any],
    cfg: LongTermHabConfig,
) -> dict[str, Any]:
    """Compute all 6 SPEC_v0.1.md §3 session-comparable metrics and §4 falsifiers."""
    r_e = res["r_e"]          # (T, 7, 3)
    h_hab = res["h_hab"]      # (T, 7, 3)
    w_slow = res["w_slow"]    # (T, 2, 2)
    gate_t = res["gate_t"]    # (T,)
    trials = meta["trials"]
    n_tr = len(trials)

    # Per-trial mean rates per (area, layer) and per-trial global baseline
    tr_rates = np.stack([np.mean(r_e[tr["t_start"] : tr["t_end"]], axis=0) for tr in trials], axis=0)  # (n_tr, 7, 3)
    tr_global = np.mean(tr_rates, axis=(1, 2))  # (n_tr,)
    tr_pos = np.array([tr["block_pos"] for tr in trials], dtype=np.float64)
    tr_struct = np.array([tr["is_structured"] for tr in trials], dtype=bool)
    tr_hab_mean = np.array([np.mean(h_hab[tr["t_start"] : tr["t_end"]]) for tr in trials], dtype=np.float64)

    # 1. Early- vs late-block habituation slopes (per area and overall)
    early_mask = tr_pos < (meta["trials_per_block"] / 2.0)
    late_mask = ~early_mask
    early_vec = np.mean(tr_rates[early_mask], axis=0) if np.any(early_mask) else tr_rates[0]
    late_vec = np.mean(tr_rates[late_mask], axis=0) if np.any(late_mask) else tr_rates[-1]
    area_slopes = {
        area: _linear_slope(tr_pos, np.mean(tr_rates[:, ai, :], axis=1))
        for ai, area in enumerate(cfg.areas)
    }
    layer_slopes = {
        ln: _linear_slope(tr_pos, np.mean(tr_rates[:, :, li], axis=1))
        for li, ln in enumerate(LAYER_NAMES)
    }
    overall_hab_slope_hz_per_trial = _linear_slope(tr_pos, tr_global)

    # 2. Structured vs random block divergence
    if np.any(tr_struct) and np.any(~tr_struct):
        struct_vec = np.mean(tr_rates[tr_struct], axis=0)
        rand_vec = np.mean(tr_rates[~tr_struct], axis=0)
        struct_minus_rand_hz = float(np.mean(struct_vec - rand_vec))
        t8b_struct_vs_rand = compute_t8b_gain_decomposition(rand_vec, struct_vec)
    else:
        struct_minus_rand_hz = 0.0
        t8b_struct_vs_rand = compute_t8b_gain_decomposition(np.zeros((21,)), np.zeros((21,)))

    # 3. Continuous slot-position readout stability across session thirds (early/mid/late)
    thirds = np.array_split(np.arange(n_tr), 3)
    slot_stability = {}
    for label, idxs in zip(("early", "mid", "late"), thirds):
        if idxs.size == 0:
            slot_stability[label] = {"p1_p4_diff_hz": 0.0, "slot_spread_hz": 0.0}
            continue
        per_slot = np.zeros((4,), dtype=np.float64)
        for s_idx in range(4):
            vals = [float(np.mean(r_e[trials[ti]["slot_spans"][s_idx][0] : trials[ti]["slot_spans"][s_idx][1]])) for ti in idxs]
            per_slot[s_idx] = float(np.mean(vals))
        slot_stability[label] = {
            "p1_p4_diff_hz": float(per_slot[3] - per_slot[0]),
            "slot_spread_hz": float(np.max(per_slot) - np.min(per_slot)),
        }

    # 4. Post-perturbation recovery vs intact trials
    omit_rates = []
    intact_rates = []
    omit_gates = []
    delay_gates = []
    for tr in trials:
        d_all = np.concatenate([gate_t[a:b] for a, b in tr["delay_spans"]])
        delay_gates.append(float(np.mean(d_all)))
        if tr["omit_slot"] is not None:
            a, b = tr["slot_spans"][tr["omit_slot"]]
            omit_rates.append(float(np.mean(r_e[a:b, -1, 1])))
            omit_gates.append(float(np.mean(gate_t[a:b])))
        else:
            intact_rates.append(float(np.mean(r_e[tr["t_start"] : tr["t_end"], -1, 1])))
    omit_gate_sel = float(np.mean(omit_gates) - np.mean(delay_gates)) if omit_gates else 0.0
    pfc_omit_vs_intact_hz = (
        float(np.mean(omit_rates) - np.mean(intact_rates)) if (omit_rates and intact_rates) else 0.0
    )

    # 5. T8B constant-gain decomposition for early- vs late-block habituation
    t8b_hab = compute_t8b_gain_decomposition(early_vec, late_vec)

    # 6. Stationarity & drift guards
    all_finite = bool(
        np.all(np.isfinite(r_e)) and np.all(np.isfinite(h_hab)) and np.all(np.isfinite(w_slow))
    )
    w_min_obs = float(np.min(w_slow))
    w_max_obs = float(np.max(w_slow))
    w_in_bounds = bool(w_min_obs >= -1e-6 and w_max_obs <= cfg.w_max + 1e-6)
    init_mean = float(np.mean(tr_global[: max(1, min(3, n_tr))]))
    late_mean = float(np.mean(tr_global[-max(1, min(3, n_tr)) :]))
    rate_ratio = float(late_mean / max(1e-9, init_mean))
    stationarity_ok = bool(all_finite and w_in_bounds and (0.2 <= rate_ratio <= 2.0))
    baseline_cv = float(np.std(tr_global, ddof=1) / max(1e-9, np.mean(tr_global))) if n_tr >= 2 else 0.0

    return {
        "arm": res["arm"],
        "seed": res["seed"],
        "n_trials": n_tr,
        "duration_s": meta["duration_s"],
        "habituation": {
            "overall_slope_hz_per_trial": overall_hab_slope_hz_per_trial,
            "area_slopes_hz_per_trial": area_slopes,
            "layer_slopes_hz_per_trial": layer_slopes,
            "mean_h_hab_final": float(tr_hab_mean[-1]),
            "early_mean_hz": float(np.mean(early_vec)),
            "late_mean_hz": float(np.mean(late_vec)),
        },
        "block_divergence": {
            "struct_minus_rand_hz": struct_minus_rand_hz,
            "t8b": t8b_struct_vs_rand,
        },
        "slot_stability": slot_stability,
        "perturbation": {
            "n_perturbed_trials": len(omit_rates),
            "omit_gate_selectivity": omit_gate_sel,
            "pfc_s_omit_minus_intact_hz": pfc_omit_vs_intact_hz,
        },
        "t8b_habituation": t8b_hab,
        "stationarity": {
            "all_finite": all_finite,
            "w_in_bounds": w_in_bounds,
            "w_min": w_min_obs,
            "w_max": w_max_obs,
            "init_mean_hz": init_mean,
            "late_mean_hz": late_mean,
            "rate_ratio_late_over_early": rate_ratio,
            "baseline_cv": baseline_cv,
            "stationarity_pass": stationarity_ok,
        },
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
    }
