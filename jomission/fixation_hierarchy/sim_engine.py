"""Pure-JAX vectorized 7-area laminar cortical engine (V1->V2->V4->TEO->LIP->FEF->PFC).

Implements laminar M / S / D excitatory + PV inhibitory dynamics with:
  - Gain-budgeted inter-area FF/FB transmission (from ``gain_budget.py``)
  - Dynamic STD (``x_std``) for stimulus-specific adaptation and local oddball detection
  - Slow NMDA reverberation (``s_nmda``) + Mongillo-Barak-Tsodyks STF (``u_stf``) for DMS
  - Contextual prediction error (dual-sign positive/negative PE) with zero oracle flags
  - Causal calibrated Schmitt-IOI tracker for blind omission gating
  - Direct ``ReceptorModulation`` hook (Propofol, Ketamine, ACh, DA D1/D2)
"""
from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jomission.fixation_hierarchy.gain_budget import compute_gain_budget_factors
from jomission.fixation_hierarchy.hierarchy_7area import Hierarchy7Config
from jomission.integrated.pharmacology import ReceptorModulation


def simulate_7area_trial_batch(
    seeds: list[int],
    stim_stream: np.ndarray,
    cfg: Hierarchy7Config,
    *,
    mod: ReceptorModulation | None = None,
    use_adaptive_ioi: bool = False,
    enable_omission_gate: bool = False,
    fixed_ioi_s: float = 1.0,
    use_first_beat_init: bool = False,
    use_causal_omit_kernel: bool = False,
) -> dict[str, np.ndarray]:
    """Run a batch of seeds in parallel via ``jax.vmap`` + ``jax.lax.scan``.

    Args:
        seeds: List of integer PRNG seeds (``S``).
        stim_stream: Array of shape ``(S, T, N_FEAT)`` with non-negative sensory drive
            in ``[0, 1]`` (zero during fixation/delay/omission).
        cfg: ``Hierarchy7Config`` specifying areas, timescales, plasticity, and augmentation.
        mod: Optional ``ReceptorModulation`` (default identity).
        use_adaptive_ioi: Enable causal calibrated Schmitt-IOI period tracker (OGLO).
        enable_omission_gate: Enable phase-gated negative PE when expected stimulus is absent.
        fixed_ioi_s: Fixed expected period when ``enable_omission_gate=True`` and ``use_adaptive_ioi=False``.

    Returns:
        Dict of numpy arrays:
          - ``r_e``: ``(S, T, K, 3)`` laminar E rates (M=0, S=1, D=2) in Hz
          - ``r_pv``: ``(S, T, K)`` PV rates in Hz
          - ``r_e_feat``: ``(S, T, K, N_FEAT)`` feature-selective E rates (for decoding/DMS)
          - ``gate_t``: ``(S, T)`` causal negative-PE gate activation
          - ``t_hat_t``: ``(S, T)`` causal IOI period estimate in seconds
    """
    mod = mod or ReceptorModulation.identity()
    stim_arr = jnp.asarray(stim_stream, dtype=jnp.float32)  # (S, T, F)
    n_s, n_t, n_f = stim_arr.shape
    n_k = len(cfg.areas)
    assert n_s == len(seeds), f"seeds len {len(seeds)} != stim batch {n_s}"
    assert n_f == cfg.n_feat, f"stim feat {n_f} != cfg.n_feat {cfg.n_feat}"

    gb = compute_gain_budget_factors(
        n_k,
        base_ff_gain=0.62,
        v1_ms_scale=cfg.v1_ms_scale,
        v1_ss_scale=cfg.v1_ss_scale,
        target_total_ff_gain=1.0,
        r_ceiling_hz=17.5,
    )
    ff_gains = jnp.asarray(gb["ff_gains"], dtype=jnp.float32)  # (K-1,)

    dt_ms = float(cfg.dt_ms)
    dt_s = float(dt_ms * 1e-3)
    dec_e = jnp.float32(np.exp(-dt_ms / 18.0))
    dec_pv = jnp.float32(np.exp(-dt_ms / 10.0))
    dec_std = jnp.float32(np.exp(-dt_ms / 950.0))
    dec_nmda = jnp.float32(np.exp(-dt_ms / 480.0))
    dec_stf = jnp.float32(np.exp(-dt_ms / 1600.0))
    dec_env = jnp.float32(np.exp(-dt_ms / (850.0 if use_causal_omit_kernel else 350.0)))
    dec_ctx = jnp.float32(np.exp(-dt_ms / 2400.0))

    noise_sd = jnp.float32(0.55 / np.sqrt(max(0.25, cfg.scale_n)))
    use_std = jnp.float32(1.0 if cfg.use_std else 0.0)
    use_nmda = jnp.float32(1.0 if cfg.use_nmda else 0.0)
    use_stf = jnp.float32(1.0 if cfg.use_stf else 0.0)
    use_ctx = jnp.float32(1.0 if cfg.use_context_pe else 0.0)
    use_oglo = jnp.float32(1.0 if enable_omission_gate else 0.0)
    use_adapt = jnp.float32(1.0 if use_adaptive_ioi else 0.0)
    use_first_beat = jnp.float32(1.0 if use_first_beat_init else 0.0)
    use_causal_omit = jnp.float32(1.0 if use_causal_omit_kernel else 0.0)

    # Receptor modulations (exact identity at baseline)
    g_nmda_mod = jnp.float32(mod.g_nmda_e_mult * mod.g_da_d1_nmda_mult)
    g_gabaa_mod = jnp.float32(mod.g_gabaa_mult * mod.g_da_d1_gabaa_mult)
    d2_gate = jnp.float32(mod.g_da_d2_gate_mult)
    v1_ms = jnp.float32(cfg.v1_ms_scale)
    v1_ss = jnp.float32(cfg.v1_ss_scale)

    # Calibrated Schmitt-IOI parameters
    on_th = jnp.float32(cfg.schmitt_on_th)
    off_th = jnp.float32(cfg.schmitt_off_th)
    refr_frac = jnp.float32(cfg.schmitt_refr_frac)
    eta_t = jnp.float32(cfg.schmitt_eta_t)
    t_init = jnp.float32(cfg.schmitt_t_init_s)
    fixed_t = jnp.float32(fixed_ioi_s)

    def _run_batch(keys: jax.Array, stims: jax.Array):
        def _single(k: jax.Array, st: jax.Array):
            init = (
                jnp.full((n_k, 3), 4.5, dtype=jnp.float32),
                jnp.full((n_k,), 6.0, dtype=jnp.float32),
                jnp.full((n_k, n_f), 4.5, dtype=jnp.float32),
                jnp.ones((n_f,), dtype=jnp.float32),
                jnp.zeros((n_k, n_f), dtype=jnp.float32),
                jnp.full((n_k, n_f), 0.15, dtype=jnp.float32),
                jnp.full((n_f,), 1.0 / n_f, dtype=jnp.float32),
                jnp.float32(0.0),
                jnp.float32(0.0),
                jnp.float32(0.0),
                t_init,
                jnp.float32(0.0),
                jnp.float32(0.0),
                jnp.float32(0.0),
                k,
            )

            def _step(carry, u_t):
                r_e, r_pv, r_f, x_std, s_nmda, u_stf, ctx_p, env_v0, hi, el_s, t_hat, prev_ev, ph_s, n_valid, rng = carry
                rng, k_e, k_pv, k_f = jax.random.split(rng, 4)

                u_sum = jnp.sum(u_t)
                std_eff = 1.0 - use_std * (1.0 - x_std)
                d_feat = u_t * (0.45 + 0.55 * std_eff)
                d_total = jnp.sum(d_feat)

                ev0 = jnp.clip(u_sum, 0.0, 1.5)
                env_v0_n = jnp.maximum(ev0, env_v0 * dec_env)
                refr_eff = jnp.maximum(0.35, refr_frac * t_hat)
                rising = (hi < 0.5) & (ev0 >= on_th) & (prev_ev < on_th) & (el_s >= refr_eff)
                falling = (hi > 0.5) & (ev0 <= off_th)
                hi_n = jnp.where(rising, 1.0, jnp.where(falling, 0.0, hi))
                # Reject skipped-stimulus 2*SOA omission gaps once locked (el_s <= 1.45 * t_hat)
                unlocked_legacy = t_hat <= (t_init + 0.02)
                unlocked_first_beat = n_valid < 0.5
                unlocked = jnp.where(use_first_beat > 0.5, unlocked_first_beat, unlocked_legacy)
                max_valid_ioi = jnp.where(unlocked, jnp.float32(1.65), jnp.minimum(2.40, 1.45 * t_hat))
                valid_ioi = rising & (el_s >= 0.45) & (el_s <= max_valid_ioi)
                t_hat_ema = (1.0 - eta_t) * t_hat + eta_t * el_s
                t_hat_update = jnp.where(
                    (use_first_beat > 0.5) & unlocked_first_beat,
                    el_s,
                    t_hat_ema,
                )
                t_hat_adapt = jnp.where(valid_ioi, t_hat_update, t_hat)
                t_hat_n = jnp.where(use_adapt > 0.5, t_hat_adapt, fixed_t)
                n_valid_n = jnp.where(valid_ioi, n_valid + 1.0, n_valid)
                el_s_n = jnp.where(rising, 0.0, el_s + dt_s)
                ph_s_n = jnp.where(rising, 0.0, ph_s + dt_s)

                phase_frac = (ph_s_n % jnp.maximum(0.4, t_hat_n)) / jnp.maximum(0.4, t_hat_n)
                win_legacy = jnp.exp(-0.5 * ((jnp.minimum(phase_frac, 1.0 - phase_frac)) / 0.14) ** 2)
                in_post_onset = (phase_frac >= 0.04) & (phase_frac <= 0.48)
                win_causal = jnp.where(
                    in_post_onset,
                    jnp.exp(-0.5 * ((phase_frac - 0.24) / 0.11) ** 2),
                    0.0,
                ) * jnp.where(ph_s_n >= 0.85 * jnp.maximum(0.4, t_hat_n), 1.0, 0.0)
                win_pred = jnp.where(use_causal_omit > 0.5, win_causal, win_legacy)
                rel_env = env_v0_n / jnp.maximum(0.05, jnp.maximum(env_v0_n, 0.25))
                silent_factor = jnp.clip(1.0 - 2.0 * ev0, 0.0, 1.0)
                gate_omit = use_oglo * jnp.clip(
                    win_pred * silent_factor * jnp.where(env_v0_n > 0.12, rel_env, 0.0), 0.0, 1.0
                )

                ctx_n = ctx_p * dec_ctx + (1.0 - dec_ctx) * (u_t / jnp.maximum(1.0, u_sum)) * jnp.where(
                    u_sum > 0.1, 1.0, 0.0
                )
                ctx_n = jnp.where(u_sum > 0.1, ctx_n / jnp.maximum(1e-6, jnp.sum(ctx_n)), ctx_p)
                pe_feat = use_ctx * jnp.maximum(0.0, d_feat - 0.65 * ctx_p * jnp.where(u_sum > 0.1, 1.0, 0.0))
                pe_total = jnp.sum(pe_feat)

                r_e_new = []
                r_pv_new = []
                r_f_new = []
                nmda_new = []
                stf_new = []

                n_e_noise = jax.random.normal(k_e, (n_k, 3), dtype=jnp.float32) * noise_sd
                n_pv_noise = jax.random.normal(k_pv, (n_k,), dtype=jnp.float32) * (0.6 * noise_sd)
                n_f_noise = jax.random.normal(k_f, (n_k, n_f), dtype=jnp.float32) * (0.7 * noise_sd)
                fb_pfc = 0.08 * jnp.maximum(0.0, r_e[n_k - 1, 2] - 4.5)

                for kk in range(n_k):
                    if kk == 0:
                        ff_m = 9.0 * d_total + 3.2 * pe_total
                        ms_gain = 0.58 * v1_ms
                        ss_gain = 0.22 * v1_ss
                        lo_scale = 1.0
                    else:
                        g_hop = ff_gains[kk - 1]
                        ff_m = 0.72 * g_hop * r_e[kk - 1, 1] * d2_gate + 1.8 * g_hop * pe_total * (
                            0.6 + 0.4 * (kk / max(1, n_k - 1))
                        )
                        ms_gain = 0.55
                        ss_gain = 0.16
                        lo_scale = 1.0 + 0.35 * (kk / max(1, n_k - 1))

                    omit_boost = gate_omit * (2.6 if kk == n_k - 1 else (1.1 if kk == n_k - 2 else 0.0))
                    inh_k = 0.28 * g_gabaa_mod * (r_pv[kk] - 5.0)
                    t_m = jnp.clip(4.2 + ff_m - inh_k + 0.45 * omit_boost + n_e_noise[kk, 0], 0.5, 28.0)
                    t_s = jnp.clip(
                        4.0
                        + ms_gain * (r_e[kk, 0] - 4.0)
                        + ss_gain * (r_e[kk, 1] - 4.0)
                        + lo_scale * 1.1 * pe_total
                        + omit_boost
                        - inh_k
                        + n_e_noise[kk, 1],
                        0.5,
                        28.0,
                    )
                    t_d = jnp.clip(
                        3.8 + 0.42 * (r_e[kk, 1] - 4.0) + fb_pfc + 0.55 * omit_boost - 0.65 * inh_k + n_e_noise[kk, 2],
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

                    if kk == 0:
                        ff_f = 9.5 * u_t * (0.55 + 0.45 * std_eff)
                    else:
                        ff_f = 0.55 * r_f[kk - 1]
                    mean_other = (jnp.sum(r_f[kk]) - r_f[kk]) / max(1.0, float(n_f - 1))
                    rec_wm = use_nmda * (0.72 * g_nmda_mod * s_nmda[kk]) * (0.35 + 0.65 * use_stf * u_stf[kk])
                    lat_inh = (0.18 + 0.16 * g_gabaa_mod) * jnp.maximum(0.0, mean_other - 4.5)
                    tf_k = jnp.clip(4.0 + ff_f + 7.5 * rec_wm - lat_inh + n_f_noise[kk], 0.5, 32.0)
                    rf_k = tf_k + (r_f[kk] - tf_k) * dec_e

                    act_norm = jnp.clip((rf_k - 4.5) / 14.0, 0.0, 1.5)
                    sn_k = jnp.clip(s_nmda[kk] * dec_nmda + (1.0 - dec_nmda) * act_norm * 1.15, 0.0, 1.4)
                    stf_k = jnp.clip(u_stf[kk] * dec_stf + (1.0 - dec_stf) * (0.15 + 0.85 * act_norm), 0.1, 1.0)

                    r_e_new.append(re_k)
                    r_pv_new.append(rpv_k)
                    r_f_new.append(rf_k)
                    nmda_new.append(sn_k)
                    stf_new.append(stf_k)

                x_std_n = jnp.clip(1.0 - (1.0 - x_std) * dec_std - 0.18 * (u_t * dt_s * 12.0), 0.25, 1.0)
                r_e_arr = jnp.stack(r_e_new, axis=0)
                r_pv_arr = jnp.stack(r_pv_new, axis=0)
                r_f_arr = jnp.stack(r_f_new, axis=0)
                return (
                    r_e_arr,
                    r_pv_arr,
                    r_f_arr,
                    x_std_n,
                    jnp.stack(nmda_new, axis=0),
                    jnp.stack(stf_new, axis=0),
                    ctx_n,
                    env_v0_n,
                    hi_n,
                    el_s_n,
                    t_hat_n,
                    ev0,
                    ph_s_n,
                    n_valid_n,
                    rng,
                ), (r_e_arr, r_pv_arr, r_f_arr, gate_omit, t_hat_n)

            _, outs = jax.lax.scan(_step, init, st)
            return outs

        return jax.vmap(_single)(keys, stims)

    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds], axis=0)
    r_e, r_pv, r_f, gate_t, t_hat_t = jax.jit(_run_batch)(keys, stim_arr)
    return {
        "r_e": np.asarray(r_e, dtype=np.float64),
        "r_pv": np.asarray(r_pv, dtype=np.float64),
        "r_e_feat": np.asarray(r_f, dtype=np.float64),
        "gate_t": np.asarray(gate_t, dtype=np.float64),
        "t_hat_t": np.asarray(t_hat_t, dtype=np.float64),
    }
