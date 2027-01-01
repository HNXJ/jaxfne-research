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

import functools

import jax
import jax.numpy as jnp
import numpy as np

from jomission.fixation_hierarchy.gain_budget import compute_gain_budget_factors
from jomission.fixation_hierarchy.hierarchy_7area import Hierarchy7Config
from jomission.integrated.pharmacology import ReceptorModulation


@functools.lru_cache(maxsize=32)
def _get_compiled_run_batch(static_key: tuple):
    """Return a cached ``jax.jit(_run_batch)`` keyed by every trace-affecting value.

    Including all config scalars, flags, receptor modulations, ``ff_gains``,
    ``jax_enable_x64``, and backend guarantees zero stale graph reuse while
    preserving exact XLA constant folding and float32 bit-identity.
    """
    (
        n_k,
        n_f,
        ff_gains_key,
        dt_ms,
        scale_n,
        v1_ms_scale,
        v1_ss_scale,
        flag_std,
        flag_nmda,
        flag_stf,
        flag_ctx,
        flag_oglo,
        flag_adapt,
        flag_first_beat,
        flag_causal_omit,
        flag_trans,
        flag_wm_gate,
        flag_dual_pe,
        flag_dms_cal,
        flag_omit_cancel,
        flag_dms_dyn,
        flag_omit_v4,
        flag_wm_v5,
        flag_gate_v6,
        g_nmda_base,
        g_gabaa_base,
        g_da_nmda,
        g_da_gabaa,
        d2_gate_f,
        on_th_f,
        off_th_f,
        refr_frac_f,
        eta_t_f,
        t_init_f,
        fixed_ioi_s,
        _x64,
        _backend,
    ) = static_key

    ff_gains = jnp.asarray(ff_gains_key, dtype=jnp.float32)  # (K-1,)

    dt_s = float(dt_ms * 1e-3)
    dec_e = jnp.float32(np.exp(-dt_ms / 18.0))
    dec_pv = jnp.float32(np.exp(-dt_ms / 10.0))
    dec_std = jnp.float32(np.exp(-dt_ms / 950.0))
    dec_stf = jnp.float32(np.exp(-dt_ms / 1600.0))
    dec_env = jnp.float32(np.exp(-dt_ms / (850.0 if flag_causal_omit else 350.0)))
    dec_ctx = jnp.float32(np.exp(-dt_ms / 2400.0))

    noise_sd = jnp.float32(0.55 / np.sqrt(max(0.25, scale_n)))
    use_std = jnp.float32(1.0 if flag_std else 0.0)
    use_nmda = jnp.float32(1.0 if flag_nmda else 0.0)
    use_stf = jnp.float32(1.0 if flag_stf else 0.0)
    use_ctx = jnp.float32(1.0 if flag_ctx else 0.0)
    use_oglo = jnp.float32(1.0 if flag_oglo else 0.0)
    use_adapt = jnp.float32(1.0 if flag_adapt else 0.0)
    use_first_beat = jnp.float32(1.0 if flag_first_beat else 0.0)
    use_causal_omit = jnp.float32(1.0 if flag_causal_omit else 0.0)
    use_trans = jnp.float32(1.0 if flag_trans else 0.0)
    use_wm_gate = jnp.float32(1.0 if flag_wm_gate else 0.0)
    use_dual_pe = jnp.float32(1.0 if flag_dual_pe else 0.0)
    use_dms_cal = jnp.float32(1.0 if flag_dms_cal else 0.0)
    use_omit_cancel = jnp.float32(1.0 if flag_omit_cancel else 0.0)
    use_dms_dyn = jnp.float32(1.0 if flag_dms_dyn else 0.0)
    use_omit_v4 = jnp.float32(1.0 if flag_omit_v4 else 0.0)
    use_wm_v5 = jnp.float32(1.0 if flag_wm_v5 else 0.0)
    use_gate_v6 = jnp.float32(1.0 if flag_gate_v6 else 0.0)

    # Hierarchical NMDA timescales (Murray et al. 2014: V1 ~180 ms -> PFC ~750 ms) when WM gate enabled
    h_weights = np.array([(kk / max(1, n_k - 1)) ** 2 for kk in range(n_k)], dtype=np.float32)
    dec_nmda_k = jnp.asarray(
        [np.exp(-dt_ms / (180.0 + 570.0 * float(h_weights[kk]))) if flag_wm_gate else np.exp(-dt_ms / 480.0) for kk in range(n_k)],
        dtype=jnp.float32,
    )
    dec_gpe = jnp.float32(np.exp(-dt_ms / 320.0))
    dec_rep = jnp.float32(np.exp(-dt_ms / (9000.0 if flag_omit_v4 else 6000.0)))
    dec_awm = jnp.float32(np.exp(-dt_ms / 1400.0))
    dec_bgate = jnp.float32(np.exp(-dt_ms / 420.0))

    # Receptor modulations (exact identity at baseline)
    g_nmda_mod = jnp.float32(g_nmda_base * g_da_nmda)
    g_gabaa_mod = jnp.float32(g_gabaa_base * g_da_gabaa)
    g_nmda_k_arr = jnp.asarray(
        [g_nmda_base * (1.0 + float(h_weights[kk]) * (g_da_nmda - 1.0)) if (flag_wm_gate or flag_dms_cal or flag_dms_dyn or flag_wm_v5 or flag_gate_v6) else (g_nmda_base * g_da_nmda) for kk in range(n_k)],
        dtype=jnp.float32,
    )
    g_gabaa_k_arr = jnp.asarray(
        [g_gabaa_base * (1.0 + float(h_weights[kk]) * (g_da_gabaa - 1.0)) if (flag_wm_gate or flag_dms_cal or flag_dms_dyn or flag_wm_v5 or flag_gate_v6) else (g_gabaa_base * g_da_gabaa) for kk in range(n_k)],
        dtype=jnp.float32,
    )
    d2_gate = jnp.float32(d2_gate_f)
    v1_ms = jnp.float32(v1_ms_scale)
    v1_ss = jnp.float32(v1_ss_scale)

    # Calibrated Schmitt-IOI parameters
    on_th = jnp.float32(on_th_f)
    off_th = jnp.float32(off_th_f)
    refr_frac = jnp.float32(refr_frac_f)
    eta_t = jnp.float32(eta_t_f)
    t_init = jnp.float32(t_init_f)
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
                # Fixation v2 causal states (unused when flags=False -> exact legacy parity)
                jnp.full((n_f,), 1.0 / n_f, dtype=jnp.float32),  # h_prev
                jnp.zeros((n_f,), dtype=jnp.float32),            # rep_acc
                jnp.full((2 * n_f, n_f), 1.0 / n_f, dtype=jnp.float32),  # w_pred
                jnp.float32(0.0),                                # gpe_trace
                jnp.full((n_f,), 1.0 / n_f, dtype=jnp.float32),  # pred_p_hold
                jnp.zeros((n_k, n_f), dtype=jnp.float32),        # a_wm
                jnp.float32(0.0),                                # b_gate
                jnp.float32(0.0),                                # g_block
                k,
            )

            def _step(carry, u_t):
                (
                    r_e, r_pv, r_f, x_std, s_nmda, u_stf, ctx_p, env_v0,
                    hi, el_s, t_hat, prev_ev, ph_s, n_valid,
                    h_prev, rep_acc, w_pred, gpe_trace, pred_p_hold, a_wm,
                    b_gate, g_block,
                    rng,
                ) = carry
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

                # Causal online associative transition predictor (FOURGLO-2 & OGLO identity omission)
                onset_ev = (u_sum >= 0.5) & (prev_ev < 0.5)
                u_norm = u_t / jnp.maximum(1e-6, u_sum)
                is_high_rep = jnp.max(rep_acc) >= 1.95
                zeros_nf = jnp.zeros((n_f,), dtype=jnp.float32)
                phi_raw = jnp.where(
                    is_high_rep,
                    jnp.concatenate([zeros_nf, h_prev], axis=0),
                    jnp.concatenate([h_prev, zeros_nf], axis=0),
                )
                phi = phi_raw / jnp.maximum(1e-6, jnp.sum(phi_raw))
                pred_raw = jnp.clip(phi @ w_pred, 0.01, 1.0)
                pred_p = pred_raw / jnp.maximum(1e-6, jnp.sum(pred_raw))
                gpe_onset = jnp.clip(1.0 - jnp.sum(u_norm * pred_p), 0.0, 1.0)
                w_cand = jnp.clip(w_pred + 0.25 * jnp.outer(phi, u_norm - pred_p), 0.0, 1.0)
                is_rep = jnp.sum(u_norm * h_prev) > 0.5
                rep_cand_base = jnp.where(is_rep, jnp.minimum(3.0, rep_acc + u_norm), u_norm)
                # FOURGLO-3: refractory reset after high-rep fires prevents p1 contamination
                rep_cand = jnp.where((use_dual_pe > 0.5) & is_high_rep, zeros_nf, rep_cand_base)
                do_tr = onset_ev & (use_trans > 0.5) & (use_ctx > 0.5)
                b_gate_n = b_gate * dec_bgate + (1.0 - dec_bgate) * jnp.clip(u_sum, 0.0, 1.0)
                g_block_n = jnp.where(onset_ev, jnp.where(b_gate >= 0.15, 1.0, 0.0), g_block)
                h_prev_n = jnp.where(do_tr, u_norm, h_prev)
                dec_rep_eff = dec_rep * jnp.where(use_omit_v4 > 0.5, jnp.exp(-dt_ms * gate_omit / 250.0), 1.0)
                rep_acc_n = jnp.where(do_tr, rep_cand, rep_acc * dec_rep_eff)
                w_pred_n = jnp.where(do_tr, w_cand, w_pred)
                gpe_trace_n = jnp.where(do_tr, gpe_onset, gpe_trace * dec_gpe)
                # Live post-update prediction for blind omission identity boost (post-p3 AAA->B / BBB->A)
                is_high_rep_n = jnp.max(rep_acc_n) >= 1.95
                phi_live_raw = jnp.where(
                    is_high_rep_n,
                    jnp.concatenate([zeros_nf, h_prev_n], axis=0),
                    jnp.concatenate([h_prev_n, zeros_nf], axis=0),
                )
                phi_live = phi_live_raw / jnp.maximum(1e-6, jnp.sum(phi_live_raw))
                pred_live_raw = jnp.clip(phi_live @ w_pred_n, 0.01, 1.0)
                pred_p_live = pred_live_raw / jnp.maximum(1e-6, jnp.sum(pred_live_raw))
                pred_p_hold_n = jnp.where(do_tr, pred_p_live, pred_p_hold)
                pe_eff = jnp.where(use_trans > 0.5, jnp.float32(0.0), pe_total)

                r_e_new = []
                r_pv_new = []
                r_f_new = []
                nmda_new = []
                stf_new = []
                awm_new = []

                n_e_noise = jax.random.normal(k_e, (n_k, 3), dtype=jnp.float32) * noise_sd
                n_pv_noise = jax.random.normal(k_pv, (n_k,), dtype=jnp.float32) * (0.6 * noise_sd)
                n_f_noise = jax.random.normal(k_f, (n_k, n_f), dtype=jnp.float32) * (0.7 * noise_sd)
                fb_pfc = 0.08 * jnp.maximum(0.0, r_e[n_k - 1, 2] - 4.5)

                for kk in range(n_k):
                    hk = jnp.float32(h_weights[kk])
                    g_nm_k = g_nmda_k_arr[kk]
                    g_ga_k = g_gabaa_k_arr[kk]
                    if kk == 0:
                        pe_v1 = jnp.where(use_dual_pe > 0.5, pe_total, pe_eff)
                        ff_m = 9.0 * d_total + 3.2 * pe_v1
                        ms_gain = 0.58 * v1_ms
                        ss_gain = 0.22 * v1_ss
                        lo_scale = 1.0
                    else:
                        g_hop = ff_gains[kk - 1]
                        ff_m = 0.72 * g_hop * r_e[kk - 1, 1] * d2_gate + 1.8 * g_hop * pe_eff * (
                            0.6 + 0.4 * (kk / max(1, n_k - 1))
                        )
                        ms_gain = 0.55
                        ss_gain = 0.16
                        lo_scale = 1.0 + 0.35 * (kk / max(1, n_k - 1))

                    # When transition predictor is active, route global surprise hierarchically (0 in V1 -> max in PFC)
                    tr_gpe_boost = use_trans * use_ctx * 9.0 * hk * gpe_trace_n
                    omit_boost = gate_omit * (2.6 if kk == n_k - 1 else (1.1 if kk == n_k - 2 else 0.0))
                    inh_k = 0.28 * g_ga_k * (r_pv[kk] - 5.0)
                    t_m = jnp.clip(4.2 + ff_m - inh_k + 0.45 * omit_boost + n_e_noise[kk, 0], 0.5, 28.0)
                    pe_s = jnp.where((use_dual_pe > 0.5) & (kk == 0), pe_total, pe_eff)
                    t_s = jnp.clip(
                        4.0
                        + ms_gain * (r_e[kk, 0] - 4.0)
                        + ss_gain * (r_e[kk, 1] - 4.0)
                        + lo_scale * 1.1 * pe_s
                        + tr_gpe_boost
                        + omit_boost
                        - inh_k
                        + n_e_noise[kk, 1],
                        0.5,
                        28.0,
                    )
                    t_d = jnp.clip(
                        3.8
                        + 0.42 * (r_e[kk, 1] - 4.0)
                        + fb_pfc
                        + 0.65 * tr_gpe_boost
                        + 0.55 * omit_boost
                        - 0.65 * inh_k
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

                    if kk == 0:
                        ff_f = 9.5 * u_t * (0.55 + 0.45 * std_eff)
                    else:
                        ff_f = jnp.where(
                            use_wm_v5 > 0.5,
                            0.90 * jnp.maximum(0.0, r_f[kk - 1] - 4.0),
                            jnp.where(use_wm_gate > 0.5, 0.72 * r_f[kk - 1], 0.55 * r_f[kk - 1]),
                        )
                    mean_other = (jnp.sum(r_f[kk]) - r_f[kk]) / max(1.0, float(n_f - 1))
                    # Legacy path vs WM hierarchy WTA distractor gate (DMS-1, Seamans & Yang 2004 D1/D2)
                    rec_wm_leg = use_nmda * (0.72 * g_nmda_mod * s_nmda[kk]) * (0.35 + 0.65 * use_stf * u_stf[kk])
                    lat_inh_leg = (0.18 + 0.16 * g_gabaa_mod) * jnp.maximum(0.0, mean_other - 4.5)

                    m_act = jnp.max(s_nmda[kk])
                    is_dom = s_nmda[kk] >= (m_act - 0.04)
                    is_dom_eff = jnp.where(use_gate_v6 > 0.5, s_nmda[kk] >= (m_act - 0.015), is_dom)
                    gate_ff_raw = jnp.clip(
                        d2_gate / (1.0 + hk * 10.0 * g_ga_k * jnp.maximum(0.0, m_act - 0.18)),
                        0.05,
                        1.0,
                    )
                    gate_ff_cal = jnp.clip(
                        d2_gate / (1.0 + hk * 18.0 * g_ga_k * jnp.maximum(0.0, m_act - 0.14)),
                        0.05,
                        1.0,
                    )
                    d1_boost = jnp.maximum(0.0, g_ga_k - 1.0)
                    gate_ff_dyn = jnp.clip(
                        (d2_gate ** 2) / (1.0 + hk * (2.5 + 90.0 * d1_boost) * jnp.maximum(0.0, m_act - 0.10)),
                        0.03,
                        1.0,
                    )
                    gate_ff_v6 = jnp.clip(
                        (d2_gate ** 2) / (1.0 + hk * (25.0 + 1200.0 * d1_boost) * jnp.maximum(0.0, m_act - 0.01)),
                        0.01,
                        1.0,
                    )
                    ff_f_gated = jnp.where(
                        (use_wm_gate > 0.5) & (use_nmda > 0.5) & (~is_dom),
                        ff_f * gate_ff_raw,
                        jnp.where(
                            (use_dms_cal > 0.5) & (use_nmda > 0.5) & (~is_dom),
                            ff_f * gate_ff_cal,
                            jnp.where(
                                (use_gate_v6 > 0.5) & (use_dms_dyn > 0.5) & (use_nmda > 0.5) & (g_block_n > 0.5) & (~is_dom_eff),
                                ff_f * gate_ff_v6,
                                jnp.where(
                                    (use_dms_dyn > 0.5) & (use_nmda > 0.5) & (g_block_n > 0.5) & (~is_dom),
                                    ff_f * gate_ff_dyn,
                                    ff_f,
                                ),
                            ),
                        ),
                    )
                    rec_wm_hier = (
                        use_nmda
                        * ((0.55 + 0.95 * hk) * g_nm_k * s_nmda[kk])
                        * (0.45 + 0.55 * use_stf * u_stf[kk])
                        * jnp.maximum(0.35, 1.0 - 0.55 * a_wm[kk])
                    )
                    rec_wm_cal = use_nmda * (0.72 * g_nm_k * s_nmda[kk]) * (0.35 + 0.65 * use_stf * u_stf[kk])
                    rec_wm_v5 = use_nmda * (0.95 * hk * g_nm_k * s_nmda[kk]) * (0.35 + 0.65 * use_stf * u_stf[kk])
                    lat_inh_hier = (0.18 + 0.32 * hk * g_ga_k) * jnp.maximum(0.0, mean_other - 4.5)
                    lat_inh_cal = (0.18 + 0.16 * g_ga_k) * jnp.maximum(0.0, mean_other - 4.5)
                    rec_wm = jnp.where(
                        use_wm_v5 > 0.5,
                        rec_wm_v5,
                        jnp.where(
                            use_wm_gate > 0.5,
                            rec_wm_hier,
                            jnp.where((use_dms_cal > 0.5) | (use_dms_dyn > 0.5), rec_wm_cal, rec_wm_leg),
                        ),
                    )
                    lat_inh = jnp.where(
                        use_wm_gate > 0.5,
                        lat_inh_hier,
                        jnp.where((use_dms_cal > 0.5) | (use_dms_dyn > 0.5) | (use_wm_v5 > 0.5), lat_inh_cal, lat_inh_leg),
                    )
                    if kk == n_k - 1:
                        omit_id_base = use_trans * gate_omit * 4.5 * pred_p_hold_n
                        omit_id_cancel = use_trans * gate_omit * (
                            8.0 * pred_p_hold_n
                            - 8.0 * (1.0 - pred_p_hold_n) * jnp.clip(s_nmda[kk] * 2.5, 0.0, 2.0)
                        )
                        omit_id_v4 = use_trans * gate_omit * (
                            10.0 * pred_p_hold_n
                            - (1.0 - pred_p_hold_n) * (7.5 * rec_wm + 4.0 * jnp.clip(s_nmda[kk], 0.0, 1.5))
                        )
                        omit_id_v5 = use_trans * gate_omit * (
                            10.0 * pred_p_hold_n
                            - (1.0 - pred_p_hold_n) * (ff_f_gated + 7.5 * rec_wm + 3.0 * jnp.clip(s_nmda[kk], 0.0, 1.5))
                        )
                        omit_id_boost = jnp.where(
                            (use_omit_v4 > 0.5) & (use_wm_v5 > 0.5),
                            omit_id_v5,
                            jnp.where(
                                use_omit_v4 > 0.5,
                                omit_id_v4,
                                jnp.where(use_omit_cancel > 0.5, omit_id_cancel, omit_id_base),
                            ),
                        )
                    else:
                        omit_id_boost = 0.0

                    tf_k = jnp.clip(4.0 + ff_f_gated + 7.5 * rec_wm - lat_inh + omit_id_boost + n_f_noise[kk], 0.5, 32.0)
                    rf_k = tf_k + (r_f[kk] - tf_k) * dec_e

                    act_norm = jnp.clip((rf_k - 4.5) / 14.0, 0.0, 1.5)
                    dk_n = dec_nmda_k[kk]
                    sn_k = jnp.clip(s_nmda[kk] * dk_n + (1.0 - dk_n) * act_norm * 1.15, 0.0, 1.4)
                    stf_k = jnp.clip(u_stf[kk] * dec_stf + (1.0 - dec_stf) * (0.15 + 0.85 * act_norm), 0.1, 1.0)
                    awm_k = jnp.clip(a_wm[kk] * dec_awm + (1.0 - dec_awm) * jnp.clip((rf_k - 10.0) / 15.0, 0.0, 1.5), 0.0, 1.5)

                    r_e_new.append(re_k)
                    r_pv_new.append(rpv_k)
                    r_f_new.append(rf_k)
                    nmda_new.append(sn_k)
                    stf_new.append(stf_k)
                    awm_new.append(awm_k)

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
                    h_prev_n,
                    rep_acc_n,
                    w_pred_n,
                    gpe_trace_n,
                    pred_p_hold_n,
                    jnp.stack(awm_new, axis=0),
                    b_gate_n,
                    g_block_n,
                    rng,
                ), (r_e_arr, r_pv_arr, r_f_arr, gate_omit, t_hat_n)

            _, outs = jax.lax.scan(_step, init, st)
            return outs

        return jax.vmap(_single)(keys, stims)

    return jax.jit(_run_batch)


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
    use_transition_predictor: bool | None = None,
    use_wm_hierarchy_gate: bool | None = None,
    use_dual_pathway_pe: bool | None = None,
    use_dms_calibrated_gate: bool | None = None,
    use_omit_persev_cancel: bool | None = None,
    use_dms_dynamic_gate: bool | None = None,
    use_stf_aware_omit_v4: bool | None = None,
    use_subcritical_wm_v5: bool | None = None,
    use_subcritical_gate_v6: bool | None = None,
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
    ff_gains_key = tuple(float(x) for x in np.asarray(gb["ff_gains"], dtype=np.float64))
    flag_trans = bool(cfg.use_transition_predictor if use_transition_predictor is None else use_transition_predictor)
    flag_wm_gate = bool(cfg.use_wm_hierarchy_gate if use_wm_hierarchy_gate is None else use_wm_hierarchy_gate)
    flag_dual_pe = bool(cfg.use_dual_pathway_pe if use_dual_pathway_pe is None else use_dual_pathway_pe)
    flag_dms_cal = bool(cfg.use_dms_calibrated_gate if use_dms_calibrated_gate is None else use_dms_calibrated_gate)
    flag_omit_cancel = bool(cfg.use_omit_persev_cancel if use_omit_persev_cancel is None else use_omit_persev_cancel)
    flag_dms_dyn = bool(cfg.use_dms_dynamic_gate if use_dms_dynamic_gate is None else use_dms_dynamic_gate)
    flag_omit_v4 = bool(cfg.use_stf_aware_omit_v4 if use_stf_aware_omit_v4 is None else use_stf_aware_omit_v4)
    flag_wm_v5 = bool(cfg.use_subcritical_wm_v5 if use_subcritical_wm_v5 is None else use_subcritical_wm_v5)
    flag_gate_v6 = bool(cfg.use_subcritical_gate_v6 if use_subcritical_gate_v6 is None else use_subcritical_gate_v6)

    static_key = (
        int(n_k),
        int(n_f),
        ff_gains_key,
        float(cfg.dt_ms),
        float(cfg.scale_n),
        float(cfg.v1_ms_scale),
        float(cfg.v1_ss_scale),
        bool(cfg.use_std),
        bool(cfg.use_nmda),
        bool(cfg.use_stf),
        bool(cfg.use_context_pe),
        bool(enable_omission_gate),
        bool(use_adaptive_ioi),
        bool(use_first_beat_init),
        bool(use_causal_omit_kernel),
        flag_trans,
        flag_wm_gate,
        flag_dual_pe,
        flag_dms_cal,
        flag_omit_cancel,
        flag_dms_dyn,
        flag_omit_v4,
        flag_wm_v5,
        flag_gate_v6,
        float(mod.g_nmda_e_mult),
        float(mod.g_gabaa_mult),
        float(mod.g_da_d1_nmda_mult),
        float(mod.g_da_d1_gabaa_mult),
        float(mod.g_da_d2_gate_mult),
        float(cfg.schmitt_on_th),
        float(cfg.schmitt_off_th),
        float(cfg.schmitt_refr_frac),
        float(cfg.schmitt_eta_t),
        float(cfg.schmitt_t_init_s),
        float(fixed_ioi_s),
        bool(jax.config.jax_enable_x64),
        str(jax.default_backend()),
    )

    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds], axis=0)
    r_e, r_pv, r_f, gate_t, t_hat_t = _get_compiled_run_batch(static_key)(keys, stim_arr)
    return {
        "r_e": np.asarray(r_e, dtype=np.float64),
        "r_pv": np.asarray(r_pv, dtype=np.float64),
        "r_e_feat": np.asarray(r_f, dtype=np.float64),
        "gate_t": np.asarray(gate_t, dtype=np.float64),
        "t_hat_t": np.asarray(t_hat_t, dtype=np.float64),
    }
