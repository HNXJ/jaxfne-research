"""Dual-component AMPA + voltage-dependent Mg2+-blocked NMDA AdEx simulator for SCZ-M2b.

Extends the canonical 8-receptor AdEx+EPH1 scanner (`_simulate_cached_p1`, jaxfne==0.5.17)
with receptor slot 8 (`NMDA_on_PV`, E_exc = 0.0 mV, tau_N = 80.0 ms) modulated by the
Jahr-Stevens voltage-dependent magnesium block:

    B(V) = 1 / (1 + ([Mg2+] / 3.57) * exp(-0.062 * V)),   [Mg2+] = 1.0 mM.

When no edges target slot 8 (`N0a_AMPA_Only`), the forward pass is bit-for-bit identical
to `_simulate_cached_p1` (`max |diff| == 0.0`).
"""

from __future__ import annotations

import copy
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxfne import emitters_adex as ea

_JIT_SCAN_NMDA_CACHE: dict[tuple[Any, ...], Any] = {}

TAU_AMPA_MS = 2.0
TAU_NMDA_MS = 80.0
MG_MM = 1.0
V_REF_MV = -60.0
Q_EFF_TARGET_NS_MS = 6.0  # q_{E->I}=3.0 nS * tau_AMPA=2.0 ms


def jahr_stevens_block(v_mV: np.ndarray | jax.Array | float, mg_mM: float = MG_MM):
    """Jahr-Stevens (1990) voltage-dependent Mg2+ block B(V)."""
    if isinstance(v_mV, jax.Array):
        return 1.0 / (1.0 + (mg_mM / 3.57) * jnp.exp(-0.062 * v_mV))
    return 1.0 / (1.0 + (mg_mM / 3.57) * np.exp(-0.062 * np.asarray(v_mV, dtype=np.float64)))


def calibrate_dual_ampa_nmda_weights(
    f_nmda_eff: float = 0.50,
    *,
    v_ref_mV: float = V_REF_MV,
    q_eff_target: float = Q_EFF_TARGET_NS_MS,
    tau_ampa: float = TAU_AMPA_MS,
    tau_nmda: float = TAU_NMDA_MS,
    mg_mM: float = MG_MM,
) -> dict[str, float]:
    """Compute charge-matched (g_A, g_N) such that g_A*tau_A + g_N*tau_N*B(V_ref) = q_eff_target."""
    b_ref = float(jahr_stevens_block(v_ref_mV, mg_mM=mg_mM))
    q_a = (1.0 - float(f_nmda_eff)) * float(q_eff_target)
    q_n_eff = float(f_nmda_eff) * float(q_eff_target)
    g_a = q_a / float(tau_ampa)
    g_n = q_n_eff / (float(tau_nmda) * b_ref)
    return {
        "f_nmda_eff": float(f_nmda_eff),
        "v_ref_mV": float(v_ref_mV),
        "B_Vref": b_ref,
        "g_A_nS": float(g_a),
        "g_N_nS": float(g_n),
        "Q_eff_check_nS_ms": float(g_a * tau_ampa + g_n * tau_nmda * b_ref),
    }


def build_scz_m2b_arm_spec(
    sp_base: dict[str, Any],
    arm: str,
    *,
    f_nmda_eff: float = 0.50,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct a 9-receptor SCZ-M2b arm spec from the 8-receptor baseline column spec."""
    sp = copy.deepcopy(sp_base)
    cal = calibrate_dual_ampa_nmda_weights(f_nmda_eff=f_nmda_eff)
    g_a_base = cal["g_A_nS"]
    g_n_base = cal["g_N_nS"]
    g_a_only = Q_EFF_TARGET_NS_MS / TAU_AMPA_MS  # 3.0 nS

    pre = np.asarray(sp["edge_pre"], dtype=np.int32)
    post = np.asarray(sp["edge_post"], dtype=np.int32)
    w = np.asarray(sp["edge_weight_nS"], dtype=np.float64).copy()
    rec = np.asarray(sp["edge_receptor"], dtype=np.int32).copy()
    dly = np.asarray(sp["edge_delay_steps"], dtype=np.int32).copy()

    s_e = sp["pop_slices"]["S_E"]
    m_e = sp["pop_slices"]["M_E"]
    d_e = sp["pop_slices"]["D_E"]
    s_pv = sp["pop_slices"]["S_PV"]

    in_any_e_pre = (
        ((pre >= s_e.start) & (pre < s_e.stop))
        | ((pre >= m_e.start) & (pre < m_e.stop))
        | ((pre >= d_e.start) & (pre < d_e.stop))
    )
    in_s_pv_post = (post >= s_pv.start) & (post < s_pv.stop)
    in_s_pv_pre = (pre >= s_pv.start) & (pre < s_pv.stop)
    in_s_e_post = (post >= s_e.start) & (post < s_e.stop)

    e_to_spv_mask = in_any_e_pre & in_s_pv_post
    n_e_to_spv = int(np.sum(e_to_spv_mask))

    # Append slot 8 (NMDA, E=0 mV, tau=80 ms)
    sp["receptor_reversal_mV"] = tuple(list(sp["receptor_reversal_mV"]) + [0.0])
    sp["receptor_tau_ms"] = tuple(list(sp["receptor_tau_ms"]) + [TAU_NMDA_MS])

    if arm == "N0a_AMPA_Only":
        ampa_scale, nmda_scale, pv_out_scale = g_a_only / 3.0, 0.0, 1.0
    elif arm in ("N0b_Dual_AMPA_NMDA", "N0b_75_25"):
        ampa_scale, nmda_scale, pv_out_scale = g_a_base / 3.0, 1.0, 1.0
    elif arm in ("N1_NMDA_50pct", "N1_75_25_NMDA_50pct"):
        ampa_scale, nmda_scale, pv_out_scale = g_a_base / 3.0, 0.50, 1.0
    elif arm in ("N2_AMPA_50pct", "N2_75_25_AMPA_50pct"):
        ampa_scale, nmda_scale, pv_out_scale = 0.50 * (g_a_base / 3.0), 1.0, 1.0
    elif arm == "N3_Nonspecific_Gain_75pct":
        ampa_scale, nmda_scale, pv_out_scale = 0.75 * (g_a_base / 3.0), 0.75, 1.0
    elif arm == "N4_PV_Output_50pct":
        ampa_scale, nmda_scale, pv_out_scale = g_a_base / 3.0, 1.0, 0.50
    else:
        raise ValueError(f"Unknown SCZ-M2b arm: {arm!r}")

    # Scale existing AMPA E->S_PV edges
    w[e_to_spv_mask] *= ampa_scale

    # Scale S_PV -> {S_E, S_PV} output if N4
    if pv_out_scale != 1.0:
        pv_mask = in_s_pv_pre & (in_s_e_post | in_s_pv_post)
        w[pv_mask] *= pv_out_scale

    # Duplicate E->S_PV edges onto slot 8 (NMDA) with calibrated g_N * nmda_scale
    if nmda_scale > 0.0 and n_e_to_spv > 0:
        # Preserve any per-edge weight ratio relative to baseline 3.0 nS
        w_nmda = (np.asarray(sp_base["edge_weight_nS"], dtype=np.float64)[e_to_spv_mask] / 3.0) * (g_n_base * nmda_scale)
        sp["edge_pre"] = np.concatenate([pre, pre[e_to_spv_mask]])
        sp["edge_post"] = np.concatenate([post, post[e_to_spv_mask]])
        sp["edge_weight_nS"] = np.concatenate([w, w_nmda])
        sp["edge_receptor"] = np.concatenate([rec, np.full(n_e_to_spv, 8, dtype=np.int32)])
        sp["edge_delay_steps"] = np.concatenate([dly, dly[e_to_spv_mask]])
    else:
        sp["edge_weight_nS"] = w

    meta = {
        "arm": arm,
        "f_nmda_eff": float(f_nmda_eff),
        "g_A_nS": float(3.0 * ampa_scale),
        "g_N_nS": float(g_n_base * nmda_scale),
        "pv_out_scale": float(pv_out_scale),
        "n_e_to_spv_edges": n_e_to_spv,
        "Q_eff_at_Vref_nS_ms": float(3.0 * ampa_scale * TAU_AMPA_MS + g_n_base * nmda_scale * TAU_NMDA_MS * cal["B_Vref"]),
    }
    return sp, meta


def simulate_adex_with_nmda(
    params: Any,
    *,
    n_steps: int,
    dt_ms: float,
    edge_pre: np.ndarray,
    edge_post: np.ndarray,
    edge_weight_nS: np.ndarray,
    edge_receptor: np.ndarray,
    edge_delay_steps: np.ndarray,
    receptor_reversal_mV: tuple[float, ...],
    receptor_tau_ms: tuple[float, ...],
    I_ext_pA: np.ndarray,
    ext_targets: np.ndarray,
    ext_lambda: np.ndarray,
    ext_weight_nS: float,
    ext_delay_steps: int,
    key: Any,
    sample_e_idx: np.ndarray,
    R_eph: np.ndarray,
    C_eph: np.ndarray,
    e_op: np.ndarray,
    alpha_eph: float,
    e_layer_masks: np.ndarray,
    I_stim_1ms_pA: np.ndarray,
    nmda_slot: int = 8,
    mg_mM: float = MG_MM,
) -> dict[str, Any]:
    """Cached JIT 9-receptor AdEx+EPH1 scanner with Jahr-Stevens Mg2+-blocked NMDA on slot 8."""
    bin_steps = int(round(1.0 / dt_ms))
    n_ms = n_steps // bin_steps
    N = int(jnp.shape(params.C_pF)[0])
    R = len(receptor_tau_ms)
    assert R == 9, f"Expected 9 receptor slots (8 base + slot 8 NMDA), got {R}"
    dtype = params.EL_mV.dtype
    L = int(max(int(np.max(edge_delay_steps)), int(ext_delay_steps)))
    n_eph_ch = int(R_eph.shape[0])
    M = int(ext_targets.shape[0])
    use_eph = float(alpha_eph) != 0.0

    cache_key = (N, int(edge_pre.size), n_ms, float(dt_ms), R, L, bool(use_eph), int(sample_e_idx.size), int(nmda_slot), float(mg_mM))
    if cache_key not in _JIT_SCAN_NMDA_CACHE:
        rev_j = jnp.asarray(receptor_reversal_mV, dtype)
        d_ext = int(ext_delay_steps)
        w_ext_j = jnp.asarray(ext_weight_nS, dtype)

        def _run_jit(
            pre_j, seg_j, wmag_j, lag_j, decay_j, targets_j, lam_vec_j, I_const, sample_j,
            R_eph_j, C_eph_j, e_op_j, e_w_j, stim_1ms_j, rkey0,
        ):
            p_params = params

            def _one_step(c_in, stim_step):
                V, w, ref, g, ring, ering, q_prev, t, rkey = c_in
                rkey, ks = jax.random.split(rkey)

                arrived = ring[(t - lag_j) % L, pre_j].astype(dtype)
                added = jax.ops.segment_sum(wmag_j * arrived, seg_j, num_segments=N * R).reshape(N, R)
                g = g * decay_j[None, :] + added

                earr = ering[(t - d_ext) % L]
                g = g.at[targets_j, 4].add(w_ext_j * earr.astype(dtype))

                I_tot_all = g * (rev_j[None, :] - V[:, None])
                # Apply Jahr-Stevens Mg2+ block strictly on NMDA receptor slot
                b_v = 1.0 / (1.0 + (jnp.asarray(mg_mM, dtype) / jnp.asarray(3.57, dtype)) * jnp.exp(jnp.asarray(-0.062, dtype) * V))
                I_tot_all = I_tot_all.at[:, nmda_slot].multiply(b_v)

                # 5 raw compartment channels for E cells (slot 8 only targets S_PV, so E cells unaffected)
                I_5comp_sample = jnp.stack(
                    [
                        I_tot_all[sample_j, 0] + I_tot_all[sample_j, 7],
                        I_tot_all[sample_j, 5],
                        I_tot_all[sample_j, 4],
                        I_tot_all[sample_j, 1] + I_tot_all[sample_j, 6],
                        I_tot_all[sample_j, 2] + I_tot_all[sample_j, 3],
                    ],
                    axis=1,
                )
                I_tot_3rec_all = jnp.stack(
                    [
                        I_tot_all[:, 0] + I_tot_all[:, 4] + I_tot_all[:, 5] + I_tot_all[:, 7] + I_tot_all[:, nmda_slot],
                        I_tot_all[:, 1] + I_tot_all[:, 6],
                        I_tot_all[:, 2] + I_tot_all[:, 3],
                    ],
                    axis=1,
                )

                I_eph = jnp.matmul(C_eph_j, q_prev) if use_eph else jnp.zeros((N,), dtype)
                E_step = jnp.matmul(e_op_j, q_prev) if use_eph else jnp.zeros((3,), dtype)
                I_syn_net_all = jnp.sum(I_tot_all, axis=1)
                I_step = I_syn_net_all + I_const + I_eph + stim_step
                (V, w, ref), spk = ea.adex_step((V, w, ref), I_step, p_params, dt_ms, "default")
                q_new = jnp.einsum("mnr,nr->m", R_eph_j, I_tot_3rec_all)
                dV_eph_all = I_eph / p_params.gL_nS
                ring = ring.at[t % L].set(spk)
                extc = jax.random.poisson(ks, lam_vec_j).astype(jnp.int32)
                ering = ering.at[t % L].set(extc)

                st_vec = jnp.stack([jnp.matmul(e_w_j, dV_eph_all ** 2), E_step ** 2], axis=0)
                return (V, w, ref, g, ring, ering, q_new, t + 1, rkey), (spk, I_5comp_sample, st_vec)

            def _ms_block(carry, stim_ms):
                step_xs = jnp.broadcast_to(stim_ms, (bin_steps, stim_ms.shape[0]))
                carry, out_step = jax.lax.scan(_one_step, carry, step_xs, length=bin_steps)
                spks_b, i5_b, st_b = out_step
                return carry, (spks_b, jnp.mean(i5_b, axis=0), jnp.mean(st_b, axis=0))

            carry0 = (
                p_params.EL_mV,
                jnp.zeros((N,), dtype),
                jnp.zeros((N,), jnp.int32),
                jnp.zeros((N, R), dtype),
                jnp.zeros((L, N), jnp.bool_),
                jnp.zeros((L, M), jnp.int32),
                jnp.zeros((n_eph_ch,), dtype),
                jnp.int32(0),
                rkey0,
            )
            _, (spks_ms, i5_ms, st_ms) = jax.lax.scan(_ms_block, carry0, stim_1ms_j)
            return spks_ms.reshape((n_ms * bin_steps, N)), i5_ms, st_ms

        _JIT_SCAN_NMDA_CACHE[cache_key] = jax.jit(_run_jit)

    pre_j = jnp.asarray(edge_pre, jnp.int32)
    post_j = jnp.asarray(edge_post, jnp.int32)
    seg_j = post_j * R + jnp.asarray(edge_receptor, jnp.int32)
    wmag_j = jnp.abs(jnp.asarray(edge_weight_nS, dtype))
    lag_j = jnp.asarray(edge_delay_steps, jnp.int32)
    decay_j = jnp.asarray(np.exp(-dt_ms / np.asarray(receptor_tau_ms, dtype=np.float64)), dtype)
    targets_j = jnp.asarray(ext_targets, jnp.int32)
    lam_vec_j = jnp.asarray(ext_lambda, dtype)
    I_const = jnp.asarray(I_ext_pA, dtype)
    sample_j = jnp.asarray(sample_e_idx, jnp.int32)
    R_eph_j = jnp.asarray(R_eph, dtype)
    C_eph_j = jnp.asarray(C_eph, dtype)
    e_op_j = jnp.asarray(e_op, dtype)
    e_w_j = jnp.asarray(e_layer_masks / np.maximum(np.sum(e_layer_masks, axis=1, keepdims=True), 1.0), dtype)
    stim_1ms_j = jnp.asarray(I_stim_1ms_pA, dtype)

    spks, i5, st = _JIT_SCAN_NMDA_CACHE[cache_key](
        pre_j, seg_j, wmag_j, lag_j, decay_j, targets_j, lam_vec_j, I_const, sample_j,
        R_eph_j, C_eph_j, e_op_j, e_w_j, stim_1ms_j, key,
    )
    return {"spikes": spks, "I_5comp_1ms": i5, "eph_stats_1ms": st}
