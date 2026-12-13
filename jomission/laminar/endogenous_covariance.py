"""Endogenous cross-cell source covariance, EPH-1 ephaptic coupling, and multi-cell forward LFP."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal

from jomission.laminar import eph1


def build_eph1_operators_for_emergence_spec(spec: dict[str, Any], alpha: float) -> dict[str, Any]:
    """Construct Kirchhoff-closed EPH-1 source (R), field (e), and coupling (C) operators."""
    layers = spec["neuron_layer"]
    ctypes = spec["neuron_ctype"]
    ct_map = {"E": "E", "PV": "PV", "SST": "SOM", "VIP": "SOM"}
    rows = [{"layer": lay, "cell_type": ct_map[ct]} for lay, ct in zip(layers, ctypes)]
    sizes: dict[str, dict[str, int]] = {
        m: {"E": 0, "PV": 0, "SOM": 0} for m in eph1.MODULES
    }
    for r in rows:
        sizes[r["layer"]][r["cell_type"]] += 1

    e_op = eph1.field_operator(sizes)
    R_eph = eph1.source_matrix(rows, ["ampa", "gaba", "gaba_sst"], eph1.MODULES)
    gL_nS = np.asarray(spec["params"].gL_nS, dtype=np.float64)
    C_eph = eph1.coupling_matrix(rows, gL_nS, e_op, eph1.MODULES, float(alpha))
    max_abs_colsum = float(np.max(np.abs(R_eph.sum(axis=0))))
    if max_abs_colsum >= 1e-6:
        raise RuntimeError(f"EPH-1 R_eph failed Kirchhoff conservation: {max_abs_colsum}")
    return {
        "sizes": sizes,
        "e_op": e_op,
        "R_eph": R_eph,
        "C_eph": C_eph,
        "max_abs_colsum": max_abs_colsum,
    }


def simulate_adex_with_ephaptic_and_currents(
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
    ext_lambda: float | np.ndarray,
    ext_weight_nS: float,
    ext_delay_steps: int,
    key: Any,
    sample_e_idx: np.ndarray,
    shared_ext_frac: float = 0.0,
    layer_idx_targets: np.ndarray | None = None,
    R_eph: np.ndarray | None = None,
    C_eph: np.ndarray | None = None,
    e_op: np.ndarray | None = None,
    alpha_eph: float = 0.0,
    q_replay: np.ndarray | None = None,
    record_q: bool = False,
    e_layer_masks: np.ndarray | None = None,
    generic_noise_rms_pA: np.ndarray | None = None,
    generic_noise_tau_ms: float = 15.0,
    generic_noise_seed: int = 777,
    I_stim_1ms_pA: np.ndarray | None = None,
) -> dict[str, Any]:
    """Simulate AdEx network with optional EPH-1 feedback and 1 ms binned per-cell currents."""
    import jax
    import jax.numpy as jnp
    from jaxfne import emitters_adex as ea

    bin_steps = int(round(1.0 / dt_ms))
    if n_steps % bin_steps != 0:
        raise ValueError(f"n_steps={n_steps} must be divisible by bin_steps={bin_steps}")
    n_ms = n_steps // bin_steps

    N = int(jnp.shape(params.C_pF)[0])
    R = len(receptor_tau_ms)
    dtype = params.EL_mV.dtype

    pre_j = jnp.asarray(edge_pre, jnp.int32)
    post_j = jnp.asarray(edge_post, jnp.int32)
    seg_j = post_j * R + jnp.asarray(edge_receptor, jnp.int32)
    wmag_j = jnp.abs(jnp.asarray(edge_weight_nS, dtype))
    lag_j = jnp.asarray(edge_delay_steps, jnp.int32)
    d_ext = int(ext_delay_steps)
    L = int(max(int(np.max(np.asarray(edge_delay_steps))), d_ext))

    tau = np.asarray(receptor_tau_ms, dtype=np.float64)
    decay_j = jnp.asarray(np.exp(-dt_ms / tau), dtype)
    rev_j = jnp.asarray(receptor_reversal_mV, dtype)

    targets_j = jnp.asarray(ext_targets, jnp.int32)
    M = int(targets_j.shape[0])
    w_ext_j = jnp.asarray(ext_weight_nS, dtype)
    lam_arr = np.asarray(ext_lambda, dtype=np.float64)
    lam_is_vec = lam_arr.ndim == 1
    if lam_is_vec:
        if lam_arr.shape != (M,):
            raise ValueError(f"ext_lambda vector shape {lam_arr.shape} != ({M},)")
        lam_vec_j = jnp.asarray(lam_arr, dtype)
        lam_f = 0.0
    else:
        lam_vec_j = None
        lam_f = float(ext_lambda)
    shared_frac = float(shared_ext_frac)
    if shared_frac > 0.0 and layer_idx_targets is None:
        raise ValueError("layer_idx_targets required when shared_ext_frac > 0")
    layer_t_j = jnp.asarray(layer_idx_targets, jnp.int32) if layer_idx_targets is not None else None

    use_noise = generic_noise_rms_pA is not None
    if use_noise:
        if e_layer_masks is None:
            raise ValueError("e_layer_masks required when generic_noise_rms_pA is provided")
        sigma_per_cell = np.asarray(generic_noise_rms_pA, dtype=np.float64) @ np.asarray(e_layer_masks, dtype=np.float64)
        sigma_noise_j = jnp.asarray(sigma_per_cell, dtype)
        ou_a = float(np.exp(-dt_ms / float(generic_noise_tau_ms)))
        ou_b = float(np.sqrt(max(0.0, 1.0 - ou_a * ou_a)))
        nkey0 = jax.random.PRNGKey(int(generic_noise_seed))
        eta0 = sigma_noise_j * jax.random.normal(nkey0, shape=(N,), dtype=dtype)
        nkey0, _ = jax.random.split(nkey0)
    else:
        sigma_noise_j = jnp.zeros((N,), dtype)
        ou_a = 0.0
        ou_b = 0.0
        nkey0 = jax.random.PRNGKey(0)
        eta0 = jnp.zeros((N,), dtype)

    I_const = jnp.asarray(I_ext_pA, dtype)
    sample_j = jnp.asarray(sample_e_idx, jnp.int32)

    use_eph = (alpha_eph > 0.0) and (R_eph is not None) and (C_eph is not None) and (e_op is not None)
    record_field = (R_eph is not None) and (e_op is not None)
    R_eph_j = jnp.asarray(R_eph, dtype) if R_eph is not None else None
    C_eph_j = jnp.asarray(C_eph, dtype) if C_eph is not None else None
    e_op_j = jnp.asarray(e_op, dtype) if e_op is not None else None
    n_eph_ch = int(R_eph.shape[0]) if R_eph is not None else 12
    q_rep_b = (
        jnp.asarray(q_replay, dtype).reshape(n_ms, bin_steps, n_eph_ch)
        if q_replay is not None
        else None
    )
    use_stim_1ms = I_stim_1ms_pA is not None
    stim_1ms_j = jnp.asarray(I_stim_1ms_pA, dtype) if use_stim_1ms else jnp.zeros((n_ms, 1), dtype)
    if e_layer_masks is not None:
        ew = np.asarray(e_layer_masks, dtype=np.float64)
        ew = ew / np.maximum(ew.sum(axis=1, keepdims=True), 1.0)
        e_w_j = jnp.asarray(ew, dtype)
    else:
        e_w_j = jnp.full((3, N), 1.0 / float(N), dtype=dtype)

    def _one_step(carry, step_in):
        q_rep_step, stim_step = step_in
        V, w, ref, g, g_rec, ring, ering, q_prev, eta_prev, t, rkey, nkey = carry
        rkey, ks = jax.random.split(rkey)

        arrived = ring[(t - lag_j) % L, pre_j].astype(dtype)
        added = jax.ops.segment_sum(wmag_j * arrived, seg_j, num_segments=N * R).reshape(N, R)
        g_rec = g_rec * decay_j[None, :] + added
        g = g * decay_j[None, :] + added

        earr = ering[(t - d_ext) % L]
        g = g.at[targets_j, 0].add(w_ext_j * earr.astype(dtype))

        I_rec_sample = g_rec[sample_j, :] * (rev_j[None, :] - V[sample_j, None])
        I_tot_all = g * (rev_j[None, :] - V[:, None])
        if R == 4:
            I_tot_sample = jnp.stack(
                [I_tot_all[sample_j, 0] + I_tot_all[sample_j, 3], I_tot_all[sample_j, 1], I_tot_all[sample_j, 2]],
                axis=1,
            )
            I_rec_e_sample = I_rec_sample[:, 0] + I_rec_sample[:, 3]
            I_nmda_sample = I_rec_sample[:, 3]
            I_tot_3rec_all = jnp.stack(
                [I_tot_all[:, 0] + I_tot_all[:, 3], I_tot_all[:, 1], I_tot_all[:, 2]],
                axis=1,
            )
        else:
            I_tot_sample = I_tot_all[sample_j, :]
            I_rec_e_sample = I_rec_sample[:, 0]
            I_nmda_sample = jnp.zeros((sample_j.shape[0],), dtype)
            I_tot_3rec_all = I_tot_all
        I_ext_ampa_sample = (g[sample_j, 0] - g_rec[sample_j, 0]) * (rev_j[0] - V[sample_j])
        I_4comp_sample = jnp.stack(
            [I_ext_ampa_sample, I_rec_e_sample, I_rec_sample[:, 1], I_rec_sample[:, 2]],
            axis=1,
        )

        q_used = q_rep_step if q_rep_step is not None else q_prev

        if use_eph:
            I_eph = jnp.matmul(C_eph_j, q_used)
        else:
            I_eph = jnp.zeros((N,), dtype)

        if record_field:
            E_step = jnp.matmul(e_op_j, q_used)
        else:
            E_step = jnp.zeros((3,), dtype)

        if use_noise:
            nkey, kn = jax.random.split(nkey)
            eta_now = ou_a * eta_prev + ou_b * sigma_noise_j * jax.random.normal(kn, shape=(N,), dtype=dtype)
        else:
            eta_now = eta_prev

        I_syn_net_all = jnp.sum(I_tot_all, axis=1)
        I_step = I_syn_net_all + I_const + I_eph + eta_now + (stim_step if use_stim_1ms else jnp.float32(0.0))
        (V, w, ref), spk = ea.adex_step((V, w, ref), I_step, params, dt_ms, "default")

        if record_field:
            q_new = jnp.einsum("mnr,nr->m", R_eph_j, I_tot_3rec_all)
        else:
            q_new = q_prev

        dV_eph_all = I_eph / params.gL_nS
        g_tot_all = jnp.sum(g, axis=1)

        ring = ring.at[t % L].set(spk)
        if shared_frac <= 0.0:
            if lam_is_vec:
                extc = jax.random.poisson(ks, lam_vec_j).astype(jnp.int32)
            else:
                extc = jax.random.poisson(ks, lam_f, shape=(M,)).astype(jnp.int32)
        else:
            ks_ind, ks_sh = jax.random.split(ks)
            base_lam = lam_vec_j if lam_is_vec else lam_f
            sh_shape = (M,) if lam_is_vec else (M,)
            extc_ind = jax.random.poisson(ks_ind, (1.0 - shared_frac) * base_lam, shape=sh_shape).astype(jnp.int32)
            sh_lam = (shared_frac * lam_f) if not lam_is_vec else (shared_frac * jnp.mean(lam_vec_j))
            extc_sh_lay = jax.random.poisson(ks_sh, sh_lam, shape=(3,)).astype(jnp.int32)
            extc = extc_ind + extc_sh_lay[layer_t_j]
        ering = ering.at[t % L].set(extc)

        outs = (
            spk,
            I_rec_sample,
            I_tot_sample,
            I_4comp_sample,
            I_nmda_sample,
            E_step ** 2,
            jnp.matmul(e_w_j, I_eph ** 2),
            jnp.matmul(e_w_j, dV_eph_all ** 2),
            jnp.matmul(e_w_j, I_syn_net_all ** 2),
            jnp.matmul(e_w_j, jnp.abs(I_syn_net_all)),
            jnp.matmul(e_w_j, g_tot_all),
            jnp.matmul(e_w_j, eta_now ** 2),
            jnp.max(jnp.abs(q_new)),
            q_used if record_q else jnp.zeros((1,), dtype),
        )
        return (V, w, ref, g, g_rec, ring, ering, q_new, eta_now, t + 1, rkey, nkey), outs

    def _ms_block(carry, ms_in):
        q_rep_ms, stim_ms = ms_in
        if q_rep_ms is None:
            step_xs = (None, jnp.broadcast_to(stim_ms, (bin_steps, stim_ms.shape[0])))
        else:
            step_xs = (q_rep_ms, jnp.broadcast_to(stim_ms, (bin_steps, stim_ms.shape[0])))
        carry, (
            spks,
            irec,
            itot,
            i4comp,
            inmda,
            esq,
            iephsq,
            dvsq,
            isynsq,
            isynabs,
            gtot,
            inoisesq,
            qmax,
            qused,
        ) = jax.lax.scan(_one_step, carry, step_xs, length=bin_steps)
        return carry, (
            spks,
            jnp.mean(irec, axis=0),
            jnp.mean(itot, axis=0),
            jnp.mean(i4comp, axis=0),
            jnp.mean(inmda, axis=0),
            jnp.mean(esq, axis=0),
            jnp.mean(iephsq, axis=0),
            jnp.mean(dvsq, axis=0),
            jnp.mean(isynsq, axis=0),
            jnp.mean(isynabs, axis=0),
            jnp.mean(gtot, axis=0),
            jnp.mean(inoisesq, axis=0),
            jnp.max(qmax),
            qused,
        )

    V0 = jnp.asarray(params.EL_mV, dtype)
    w0 = jnp.zeros((N,), dtype)
    ref0 = jnp.zeros((N,), jnp.int32)
    g0 = jnp.zeros((N, R), dtype)
    g_rec0 = jnp.zeros((N, R), dtype)
    ring0 = jnp.zeros((L, N), jnp.bool_)
    ering0 = jnp.zeros((L, M), jnp.int32)
    q0 = jnp.zeros((n_eph_ch,), dtype)

    carry0 = (V0, w0, ref0, g0, g_rec0, ring0, ering0, q0, eta0, jnp.int32(0), key, nkey0)
    ms_xs = (q_rep_b, stim_1ms_j)
    _, (
        spks_b,
        irec_1ms,
        itot_1ms,
        i4comp_1ms,
        inmda_1ms,
        esq_1ms,
        iephsq_1ms,
        dvsq_1ms,
        isynsq_1ms,
        isynabs_1ms,
        gtot_1ms,
        inoisesq_1ms,
        qmax_1ms,
        qused_b,
    ) = jax.lax.scan(_ms_block, carry0, ms_xs, length=n_ms)

    spikes = np.asarray(spks_b).reshape(n_steps, N)
    itot_np = np.asarray(itot_1ms, dtype=np.float32)
    i4_np = np.asarray(i4comp_1ms, dtype=np.float32)
    esq_np = np.asarray(esq_1ms, dtype=np.float64)
    E_axis_rms = np.sqrt(np.mean(esq_np, axis=0))
    all_finite = bool(np.all(np.isfinite(itot_np)) and np.all(np.isfinite(i4_np)) and np.all(np.isfinite(esq_np)))
    out_dict: dict[str, Any] = {
        "spikes": spikes,
        "I_rec_1ms": np.asarray(irec_1ms, dtype=np.float32),
        "I_tot_1ms": itot_np,
        "I_4comp_1ms": i4_np,
        "I_nmda_1ms": np.asarray(inmda_1ms, dtype=np.float32),
        "E_axis_sq_1ms": esq_np,
        "I_eph_sq_1ms": np.asarray(iephsq_1ms, dtype=np.float64),
        "dV_eph_sq_1ms": np.asarray(dvsq_1ms, dtype=np.float64),
        "I_syn_sq_1ms": np.asarray(isynsq_1ms, dtype=np.float64),
        "I_syn_abs_1ms": np.asarray(isynabs_1ms, dtype=np.float64),
        "g_tot_1ms": np.asarray(gtot_1ms, dtype=np.float64),
        "I_noise_sq_1ms": np.asarray(inoisesq_1ms, dtype=np.float64),
        "E_axis_rms_mV_mm": E_axis_rms,
        "q_max_abs_pA": float(np.max(np.asarray(qmax_1ms, dtype=np.float64))),
        "all_finite": all_finite,
    }
    if record_q:
        out_dict["q_used_trace"] = np.asarray(qused_b, dtype=np.float32).reshape(n_steps, n_eph_ch)
    return out_dict


def verify_adex_eph0_parity(
    spec: dict[str, Any],
    w_trained: np.ndarray,
    *,
    ext_rate_hz: float,
    ext_weight_nS: float,
    I_ext_pA: np.ndarray,
    sample_e_idx: np.ndarray,
    seed: int = 1,
    duration_s: float = 1.0,
    dt_ms: float = 0.2,
) -> int:
    """Verify bitwise spike parity between simulate_adex_with_ephaptic_and_currents(alpha=0) and ea.simulate_adex."""
    import jax
    from jaxfne import emitters_adex as ea

    n_steps = int(round((duration_s * 1000.0) / dt_ms))
    delays = np.full(spec["edge_pre"].size, int(round(2.0 / dt_ms)), dtype=np.int32)
    ext_d = int(round(2.0 / dt_ms))
    ext_lam = float(ext_rate_hz * (dt_ms / 1000.0))

    ref = ea.simulate_adex(
        spec["params"],
        n_steps=n_steps,
        dt_ms=dt_ms,
        edge_pre=spec["edge_pre"],
        edge_post=spec["edge_post"],
        edge_weight_nS=w_trained,
        edge_receptor=spec["edge_receptor"],
        edge_delay_steps=delays,
        receptor_reversal_mV=spec["receptor_reversal_mV"],
        receptor_tau_ms=spec["receptor_tau_ms"],
        decay="exp",
        I_ext_pA=I_ext_pA,
        ext_targets=spec["ext_targets"],
        ext_lambda=ext_lam,
        ext_weight_nS=float(ext_weight_nS),
        ext_receptor=0,
        ext_delay_steps=ext_d,
        key=jax.random.PRNGKey(seed),
    )
    cand = simulate_adex_with_ephaptic_and_currents(
        spec["params"],
        n_steps=n_steps,
        dt_ms=dt_ms,
        edge_pre=spec["edge_pre"],
        edge_post=spec["edge_post"],
        edge_weight_nS=w_trained,
        edge_receptor=spec["edge_receptor"],
        edge_delay_steps=delays,
        receptor_reversal_mV=spec["receptor_reversal_mV"],
        receptor_tau_ms=spec["receptor_tau_ms"],
        I_ext_pA=I_ext_pA,
        ext_targets=spec["ext_targets"],
        ext_lambda=ext_lam,
        ext_weight_nS=float(ext_weight_nS),
        ext_delay_steps=ext_d,
        key=jax.random.PRNGKey(seed),
        sample_e_idx=sample_e_idx,
        shared_ext_frac=0.0,
        alpha_eph=0.0,
    )
    return int(np.max(np.abs(np.asarray(ref["spikes"], dtype=np.int32) - cand["spikes"].astype(np.int32))))


def _dpss_spectra_net(I_net_1ms: np.ndarray, discard_ms: int) -> np.ndarray:
    """Compute [K_tapers, 150, N_cells] DPSS rfft spectra on 1 s windows."""
    X = np.asarray(I_net_1ms[discard_ms:], dtype=np.float64)
    n_win = X.shape[0] // 1000
    X_w = X[: n_win * 1000].reshape(n_win, 1000, X.shape[1])
    tapers = signal.windows.dpss(1000, NW=2.0, Kmax=3)  # [3, 1000]
    xw = X_w[:, None, :, :] * tapers[None, :, :, None]
    F = np.fft.rfft(xw, axis=2)[:, :, 1:151, :]
    return F.reshape(n_win * 3, 150, X.shape[1])


def compute_endogenous_covariance_metrics(
    I_1ms: np.ndarray,
    n_per_layer: int,
    freqs_hz: np.ndarray,
    *,
    discard_ms: int = 2000,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Compute endogenous normalized cross-covariance rho_endog, MSC, and window-shift null."""
    M = int(n_per_layer)
    F_cell = _dpss_spectra_net(I_1ms.sum(axis=2), discard_ms)  # [K, 150, 3*M]
    K_tap = float(F_cell.shape[0])

    b_ab = (freqs_hz >= 10.0) & (freqs_hz <= 30.0)
    b_gm = (freqs_hz >= 40.0) & (freqs_hz <= 100.0)

    def _eval_from_spectra(F_mat: np.ndarray) -> tuple[dict[str, Any], float]:
        slices = {"S": slice(0, M), "M": slice(M, 2 * M), "D": slice(2 * M, 3 * M)}
        S_auto_by_lay: dict[str, np.ndarray] = {}
        C_diag_by_lay: dict[str, np.ndarray] = {}
        within_out: dict[str, dict[str, float]] = {}
        max_pop_err = 0.0

        for lay, sl in slices.items():
            X = F_mat[:, :, sl]  # [K, F, M]
            C = np.einsum("kfm,kfn->fmn", X, X.conj()) / K_tap  # [F, M, M]
            diag_c = np.diagonal(C, axis1=1, axis2=2).real  # [F, M]
            S_auto = np.mean(diag_c, axis=1)  # [F]
            S_auto_by_lay[lay] = S_auto
            C_diag_by_lay[lay] = diag_c

            off_mask = ~np.eye(M, dtype=bool)
            S_cross = np.mean(C[:, off_mask].real, axis=1)
            rho_f = S_cross / np.maximum(S_auto, 1e-30)

            # Exact algebraic population-sum identity check
            P_pop_direct = np.mean(np.abs(np.mean(X, axis=2)) ** 2, axis=0)
            P_pop_id = (S_auto / float(M)) * (1.0 + float(M - 1) * rho_f)
            rel_err = float(
                np.max(np.abs(P_pop_direct - P_pop_id)) / max(float(np.max(np.abs(P_pop_direct))), 1e-30)
            )
            max_pop_err = max(max_pop_err, rel_err)

            den_msc = np.maximum(diag_c[:, :, None] * diag_c[:, None, :], 1e-30)
            msc_mat = (np.abs(C) ** 2) / den_msc
            msc_f = np.mean(msc_mat[:, off_mask], axis=1)

            within_out[lay] = {
                "rho_ab": float(np.mean(rho_f[b_ab])),
                "rho_gm40": float(np.mean(rho_f[b_gm])),
                "msc_ab": float(np.mean(msc_f[b_ab])),
                "msc_gm40": float(np.mean(msc_f[b_gm])),
                "s_auto_ab": float(np.mean(S_auto[b_ab])),
                "s_auto_gm40": float(np.mean(S_auto[b_gm])),
            }

        between_out: dict[str, dict[str, float]] = {}
        for l1, l2 in (("S", "M"), ("M", "D"), ("S", "D")):
            X1 = F_mat[:, :, slices[l1]]
            X2 = F_mat[:, :, slices[l2]]
            C12 = np.einsum("kfm,kfn->fmn", X1, X2.conj()) / K_tap
            S_cross12 = np.mean(C12.real, axis=(1, 2))
            denom = np.sqrt(np.maximum(S_auto_by_lay[l1] * S_auto_by_lay[l2], 1e-30))
            rho12 = S_cross12 / denom
            den_msc12 = np.maximum(C_diag_by_lay[l1][:, :, None] * C_diag_by_lay[l2][:, None, :], 1e-30)
            msc12 = np.mean((np.abs(C12) ** 2) / den_msc12, axis=(1, 2))
            between_out[f"{l1}_{l2}"] = {
                "rho_ab": float(np.mean(rho12[b_ab])),
                "rho_gm40": float(np.mean(rho12[b_gm])),
                "msc_ab": float(np.mean(msc12[b_ab])),
                "msc_gm40": float(np.mean(msc12[b_gm])),
            }

        return {"within": within_out, "between": between_out}, max_pop_err

    obs, max_pop_err = _eval_from_spectra(F_cell)

    # Window-permutation null control per neuron (destroys cross-cell synchrony, preserves single-cell PSD)
    X_net = np.asarray(I_1ms[discard_ms:].sum(axis=2), dtype=np.float64)
    n_win = X_net.shape[0] // 1000
    X_w = X_net[: n_win * 1000].reshape(n_win, 1000, X_net.shape[1]).copy()
    rng = np.random.default_rng(rng_seed)
    for ni in range(X_w.shape[2]):
        perm = rng.permutation(n_win)
        X_w[:, :, ni] = X_w[perm, :, ni]
    tapers = signal.windows.dpss(1000, NW=2.0, Kmax=3)
    xw = X_w[:, None, :, :] * tapers[None, :, :, None]
    F_null = np.fft.rfft(xw, axis=2)[:, :, 1:151, :].reshape(n_win * 3, 150, X_net.shape[1])
    null_res, _ = _eval_from_spectra(F_null)

    return {
        "within": obs["within"],
        "between": obs["between"],
        "null_within": null_res["within"],
        "null_between": null_res["between"],
        "max_pop_sum_rel_err": max_pop_err,
    }


def evaluate_endogenous_lfp_forward(
    I_1ms: np.ndarray,
    K_pop: np.ndarray,
    channel_order: tuple[tuple[str, str], ...],
    n_per_layer: int,
    freqs_hz: np.ndarray,
    *,
    discard_ms: int = 2000,
    m_eff_extrap: int = 500,
) -> dict[str, Any]:
    """Compute exact multi-cell heterogeneous forward LFP power and 3-way decomposition."""
    M = int(n_per_layer)
    X = np.asarray(I_1ms[discard_ms:], dtype=np.float64)
    n_win = X.shape[0] // 1000
    X_w = X[: n_win * 1000].reshape(n_win, 1000, 3, M, 3)  # [W, T, L, M, R]
    tapers = signal.windows.dpss(1000, NW=2.0, Kmax=3)
    xw = X_w[:, None, :, :, :, :] * tapers[None, :, :, None, None, None]
    I_f = np.fft.rfft(xw, axis=2)[:, :, 1:151, :, :, :].reshape(n_win * 3, 150, 3, M, 3)
    K_tap = float(I_f.shape[0])

    # Map K_pop [M, C, F, 9] into [3, M, C, F, 3] aligned with (S,M,D) x (AMPA, PV, SST)
    rec_names = ("AMPA", "PV", "SST")
    lay_names = ("S", "M", "D")
    ch_map = {}
    for ci, (lm, rm) in enumerate(channel_order):
        r_clean = rm.replace("GABA_", "")
        ch_map[(lm, r_clean)] = ci

    n_c, n_f = K_pop.shape[1], K_pop.shape[2]
    K_lmr = np.zeros((3, M, n_c, n_f, 3), dtype=np.complex128)
    for li, lm in enumerate(lay_names):
        for ri, rm in enumerate(rec_names):
            K_lmr[li, :, :, :, ri] = K_pop[:, :, :, ch_map[(lm, rm)]]

    # Phi_cell [K_tap, 3, M, C, F]
    Phi_cell = np.einsum("lmcfr,kflmr->klmcf", K_lmr, I_f)
    Phi_layer = np.mean(Phi_cell, axis=2)  # [K_tap, 3, C, F]
    Phi_endog = np.sum(Phi_layer, axis=1)  # [K_tap, C, F]

    P_endog = np.mean(np.abs(Phi_endog) ** 2, axis=0)
    P_auto_layer = np.sum(np.mean(np.abs(Phi_cell) ** 2, axis=0), axis=1) / float(M ** 2)  # [3, C, F]
    P_auto = np.sum(P_auto_layer, axis=0)
    P_layer_tot = np.mean(np.abs(Phi_layer) ** 2, axis=0)  # [3, C, F]
    P_cross_within = np.sum(P_layer_tot - P_auto_layer, axis=0)
    P_cross_between = P_endog - np.sum(P_layer_tot, axis=0)

    closure_err = float(np.max(np.abs(P_endog - (P_auto + P_cross_within + P_cross_between))))
    rel_closure_err = float(closure_err / max(float(np.max(np.abs(P_endog))), 1e-30))

    # Mean transfer operator K_coh applied to population-mean current
    K_coh_lmr = np.mean(K_lmr, axis=1)  # [3, C, F, 3]
    I_mean_lr = np.mean(I_f, axis=3)  # [K_tap, F, 3, 3]
    Phi_mean_K = np.einsum("lcfr,kflr->kcf", K_coh_lmr, I_mean_lr)
    P_mean_K = np.mean(np.abs(Phi_mean_K) ** 2, axis=0)

    # Extrapolation to column size M_eff
    m_e = float(m_eff_extrap)
    P_m500 = (
        (float(M) / m_e) * P_auto
        + ((m_e - 1.0) / m_e) * (float(M) / float(M - 1)) * P_cross_within
        + P_cross_between
    )

    b_ab = (freqs_hz >= 10.0) & (freqs_hz <= 30.0)
    b_gm = (freqs_hz >= 40.0) & (freqs_hz <= 100.0)
    P_cross_tot = P_cross_within + P_cross_between
    cross_frac_ab = float(np.sum(P_cross_tot[:, b_ab]) / max(float(np.sum(P_endog[:, b_ab])), 1e-30))
    cross_frac_gm40 = float(np.sum(P_cross_tot[:, b_gm]) / max(float(np.sum(P_endog[:, b_gm])), 1e-30))

    return {
        "P_endog": P_endog,
        "P_mean_K": P_mean_K,
        "P_m500": P_m500,
        "P_auto": P_auto,
        "P_cross_within": P_cross_within,
        "P_cross_between": P_cross_between,
        "max_endog_decomp_rel_err": rel_closure_err,
        "cross_power_frac_ab": cross_frac_ab,
        "cross_power_frac_gm40": cross_frac_gm40,
    }


COMP_NAMES = ("AMPA_ext", "AMPA_rec", "GABA_PV", "GABA_SST")


def decompose_current_components_auto_cross(
    I_4comp_1ms: np.ndarray,
    n_per_layer: int,
    freqs_hz: np.ndarray,
    *,
    discard_ms: int = 2000,
) -> dict[str, Any]:
    """Exact 4-component (AMPA_ext, AMPA_rec, GABA_PV, GABA_SST) auto/cross-power decomposition."""
    M = int(n_per_layer)
    X = np.asarray(I_4comp_1ms[discard_ms:], dtype=np.float64)
    n_win = X.shape[0] // 1000
    X_w = X[: n_win * 1000].reshape(n_win, 1000, 3, M, 4)
    tapers = signal.windows.dpss(1000, NW=2.0, Kmax=3)
    xw = X_w[:, None, :, :, :, :] * tapers[None, :, :, None, None, None]
    F_comp = np.fft.rfft(xw, axis=2)[:, :, 1:151, :, :, :].reshape(n_win * 3, 150, 3, M, 4)
    K_tap = float(F_comp.shape[0])

    b_ab = (freqs_hz >= 10.0) & (freqs_hz <= 30.0)
    b_gm = (freqs_hz >= 40.0) & (freqs_hz <= 100.0)

    lay_names = ("S", "M", "D")
    max_closure_err = 0.0
    layers_out: dict[str, Any] = {}

    for li, lay in enumerate(lay_names):
        Xc = F_comp[:, :, li, :, :]  # [K, F, M, 4]
        X_sum_cells = np.sum(Xc, axis=2)  # [K, F, 4]
        T_mat = np.einsum("kfc,kfd->fcd", X_sum_cells, X_sum_cells.conj()).real / (K_tap * float(M ** 2))
        A_mat = np.einsum("kfmc,kfmd->fcd", Xc, Xc.conj()).real / (K_tap * float(M ** 2))
        B_mat = T_mat - A_mat

        P_pop = np.mean(np.abs(np.mean(np.sum(Xc, axis=3), axis=2)) ** 2, axis=0)  # [F]
        P_rec = np.sum(A_mat + B_mat, axis=(1, 2))
        rel_err = float(np.max(np.abs(P_pop - P_rec)) / max(float(np.max(np.abs(P_pop))), 1e-30))
        max_closure_err = max(max_closure_err, rel_err)

        diag_A = np.diagonal(A_mat, axis1=1, axis2=2)  # [F, 4]
        diag_B = np.diagonal(B_mat, axis1=1, axis2=2)  # [F, 4]
        rho_comp = diag_B / np.maximum(float(M - 1) * diag_A, 1e-30)  # [F, 4]

        bands_out: dict[str, Any] = {}
        for bname, bmask in (("ab", b_ab), ("gm40", b_gm)):
            A_b = np.mean(A_mat[bmask], axis=0)
            B_b = np.mean(B_mat[bmask], axis=0)
            auto_sum = float(np.sum(A_b))
            cross_sum = float(np.sum(B_b))
            tot = auto_sum + cross_sum
            bands_out[bname] = {
                "auto_sum": auto_sum,
                "cross_sum": cross_sum,
                "total_power": tot,
                "cross_frac": float(cross_sum / max(tot, 1e-30)),
                "auto_4x4": A_b.tolist(),
                "cross_4x4": B_b.tolist(),
                "comp_auto_diag": {cname: float(A_b[ci, ci]) for ci, cname in enumerate(COMP_NAMES)},
                "comp_cross_diag": {cname: float(B_b[ci, ci]) for ci, cname in enumerate(COMP_NAMES)},
                "comp_rho": {cname: float(np.mean(rho_comp[bmask, ci])) for ci, cname in enumerate(COMP_NAMES)},
            }
        layers_out[lay] = bands_out

    return {
        "component_names": list(COMP_NAMES),
        "layers": layers_out,
        "max_comp_decomp_rel_err": max_closure_err,
    }


def compute_eph1_physiological_scale_analysis(base_sizes: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Justify EPH-1 alpha=1 units and compute finite-disc macrocolumn scaling."""
    base_total = sum(sum(v.values()) for v in base_sizes.values())
    n_grid = (1200, 5000, 12000, 50000, 200000)
    rows_out: list[dict[str, Any]] = []
    idx_d_ap = eph1.MODULES.index("D") * eph1.N_PLANES + eph1.PLANE_NAMES.index("apical")
    idx_d_so = eph1.MODULES.index("D") * eph1.N_PLANES + eph1.PLANE_NAMES.index("soma")
    idx_d = eph1.MODULES.index("D")

    for n_tot in n_grid:
        scale = float(n_tot) / float(base_total)
        scaled = {
            m: {ct: max(1, int(round(cnt * scale))) for ct, cnt in cts.items()}
            for m, cts in base_sizes.items()
        }
        e_op = eph1.field_operator(scaled)
        radii = {m: float(eph1.radius_um(sum(scaled[m].values()), m)) for m in eph1.MODULES}
        n_d_e = float(scaled["D"]["E"])
        e_per_cell_dipole = float(abs(e_op[idx_d, idx_d_ap] - e_op[idx_d, idx_d_so]))
        eff_col_dipole_field = n_d_e * e_per_cell_dipole
        rows_out.append({
            "n_total": int(n_tot),
            "n_D_E": int(scaled["D"]["E"]),
            "radius_um": radii,
            "deep_dipole_e_per_cell_mV_per_mm_per_pA": e_per_cell_dipole,
            "deep_dipole_col_field_mV_per_mm_per_pA_per_cell": eff_col_dipole_field,
        })

    ref_macro = next(r["deep_dipole_col_field_mV_per_mm_per_pA_per_cell"] for r in rows_out if r["n_total"] == 50000)
    for r in rows_out:
        r["attenuation_vs_N50k_macrocolumn"] = float(
            r["deep_dipole_col_field_mV_per_mm_per_pA_per_cell"] / max(ref_macro, 1e-30)
        )

    return {
        "unit_closure": {
            "E_axis_units": "mV/mm = V/m",
            "K_eph_mm": eph1.K_EPH_MM,
            "delta_V_eph_formula": "Delta_V_eph [mV] = alpha [1] * K_eph [mm] * E_axis [mV/mm]",
            "I_eph_formula": "I_eph [pA] = g_L [nS] * Delta_V_eph [mV]",
            "K_eph_E_mV_per_V_m": 0.12,
        },
        "column_size_scaling": rows_out,
    }


def decompose_lfp_signed_4comp_power(
    I_4comp_1ms: np.ndarray,
    K_pop: np.ndarray,
    channel_order: tuple[tuple[str, str], ...],
    n_per_layer: int,
    freqs_hz: np.ndarray,
    channels_mm: np.ndarray,
    *,
    discard_ms: int = 2000,
) -> dict[str, Any]:
    """Exact signed 4-component extracellular LFP power decomposition."""
    M = int(n_per_layer)
    X = np.asarray(I_4comp_1ms[discard_ms:], dtype=np.float64)
    n_win = X.shape[0] // 1000
    X_w = X[: n_win * 1000].reshape(n_win, 1000, 3, M, 4)
    tapers = signal.windows.dpss(1000, NW=2.0, Kmax=3)
    xw = X_w[:, None, :, :, :, :] * tapers[None, :, :, None, None, None]
    I_f = np.fft.rfft(xw, axis=2)[:, :, 1:151, :, :, :].reshape(n_win * 3, 150, 3, M, 4)
    K_tap = float(I_f.shape[0])

    # Map K_pop [M, C, F, 9] to [3, M, C, F, 4] aligned with COMP_NAMES
    ch_map = {}
    for ci, (lm, rm) in enumerate(channel_order):
        ch_map[(lm, rm.replace("GABA_", ""))] = ci

    n_c, n_f = K_pop.shape[1], K_pop.shape[2]
    K_lmc = np.zeros((3, M, n_c, n_f, 4), dtype=np.complex128)
    src_rec = ("AMPA", "AMPA", "PV", "SST")
    for li, lm in enumerate(("S", "M", "D")):
        for ci, rm in enumerate(src_rec):
            K_lmc[li, :, :, :, ci] = K_pop[:, :, :, ch_map[(lm, rm)]]

    # K_lmc: [3, M, C, F, 4] -> [1, 3, M, C, F, 4]; I_f: [K, F, 3, M, 4] -> [K, 3, M, 1, F, 4]
    Phi_lmc = K_lmc[None, :, :, :, :, :] * np.transpose(I_f, (0, 2, 3, 1, 4))[:, :, :, None, :, :] / float(M)

    Phi_tot = np.sum(Phi_lmc, axis=(1, 2, 5))  # [K, C, F]
    P_LFP = np.mean(np.abs(Phi_tot) ** 2, axis=0)  # [C, F]

    # 1. Within-cell same-component
    P_same_comp = np.sum(np.mean(np.abs(Phi_lmc) ** 2, axis=0), axis=(0, 1, 4))  # [C, F]

    # 2. Within-cell cross-component
    Phi_cell_tot = np.sum(Phi_lmc, axis=5)  # [K, 3, M, C, F]
    P_within_cell_tot = np.sum(np.mean(np.abs(Phi_cell_tot) ** 2, axis=0), axis=(0, 1))  # [C, F]
    P_within_cell_cross_comp = P_within_cell_tot - P_same_comp

    # 3. Within-population 4x4 (m != n)
    Phi_lay_comp = np.sum(Phi_lmc, axis=2)  # [K, 3, C, F, 4]
    T_within_4x4 = np.einsum("klcfi,klcfj->cfij", Phi_lay_comp, Phi_lay_comp.conj()).real / K_tap
    A_within_4x4 = np.einsum("klmcfi,klmcfj->cfij", Phi_lmc, Phi_lmc.conj()).real / K_tap
    P_within_pop_4x4 = T_within_4x4 - A_within_4x4  # [C, F, 4, 4]
    P_within_pop = np.sum(P_within_pop_4x4, axis=(2, 3))

    # 4. Cross-population 4x4 (l != l')
    Phi_tot_comp = np.sum(Phi_lay_comp, axis=1)  # [K, C, F, 4]
    T_all_4x4 = np.einsum("kcfi,kcfj->cfij", Phi_tot_comp, Phi_tot_comp.conj()).real / K_tap
    P_cross_pop_4x4 = T_all_4x4 - T_within_4x4  # [C, F, 4, 4]
    P_cross_pop = np.sum(P_cross_pop_4x4, axis=(2, 3))

    P_recon = P_same_comp + P_within_cell_cross_comp + P_within_pop + P_cross_pop
    closure_err = float(np.max(np.abs(P_LFP - P_recon)))
    rel_closure_err = float(closure_err / max(float(np.max(np.abs(P_LFP))), 1e-30))

    idx_s = int(np.argmin(np.abs(channels_mm - (-0.40))))
    idx_d = int(np.argmin(np.abs(channels_mm - 0.30)))
    b_ab = (freqs_hz >= 10.0) & (freqs_hz <= 30.0)
    b_gm = (freqs_hz >= 40.0) & (freqs_hz <= 100.0)

    depths_out: dict[str, Any] = {}
    for dname, di in (("S_z_neg0p40", idx_s), ("D_z_pos0p30", idx_d)):
        depths_out[dname] = {}
        for bname, bm in (("ab", b_ab), ("gm40", b_gm)):
            p_tot = float(np.mean(P_LFP[di, bm]))
            p_sc = float(np.mean(P_same_comp[di, bm]))
            p_wc = float(np.mean(P_within_cell_cross_comp[di, bm]))
            p_wp = float(np.mean(P_within_pop[di, bm]))
            p_cp = float(np.mean(P_cross_pop[di, bm]))
            denom = max(p_tot, 1e-30)
            depths_out[dname][bname] = {
                "P_LFP": p_tot,
                "P_within_cell_same_comp": p_sc,
                "P_within_cell_cross_comp": p_wc,
                "P_within_pop_coherence": p_wp,
                "P_cross_pop_coherence": p_cp,
                "frac_same_comp": float(p_sc / denom),
                "frac_within_cell_cross": float(p_wc / denom),
                "frac_within_pop": float(p_wp / denom),
                "frac_cross_pop": float(p_cp / denom),
                "within_pop_4x4": np.mean(P_within_pop_4x4[di, bm], axis=0).tolist(),
                "cross_pop_4x4": np.mean(P_cross_pop_4x4[di, bm], axis=0).tolist(),
            }

    return {
        "component_names": list(COMP_NAMES),
        "depths": depths_out,
        "max_signed_lfp_closure_err": rel_closure_err,
    }


def extract_separated_band_observables(
    spikes_eval: np.ndarray,
    P_endog: np.ndarray,
    pop_slices: dict[str, slice],
    neuron_layer: list[str],
    freqs_hz: np.ndarray,
    channels_mm: np.ndarray,
    *,
    dt_ms: float = 0.2,
) -> dict[str, Any]:
    """Separate neuronal amplitude, peak frequency, 1/f excess, and laminar distribution."""
    step_2ms = int(round(2.0 / dt_ms))
    n_2ms = (spikes_eval.shape[0] // step_2ms) * step_2ms
    sp2 = spikes_eval[:n_2ms].reshape(n_2ms // step_2ms, step_2ms, spikes_eval.shape[1]).sum(axis=1)

    b_fit = (freqs_hz >= 4.0) & (freqs_hz <= 150.0)
    b_ab = (freqs_hz >= 10.0) & (freqs_hz <= 30.0)
    b_gm = (freqs_hz >= 40.0) & (freqs_hz <= 100.0)

    lay_out: dict[str, Any] = {}
    for lay in ("S", "M", "D"):
        lmask = np.asarray([ln == lay for ln in neuron_layer], dtype=bool)
        rate_ts = sp2[:, lmask].sum(axis=1) / 0.002 / float(np.sum(lmask))
        fw, pw = signal.welch(rate_ts - np.mean(rate_ts), fs=500.0, nperseg=min(500, rate_ts.size))
        pw_150 = np.interp(freqs_hz, fw, pw)
        lf = np.log10(freqs_hz[b_fit])
        lp = 10.0 * np.log10(np.maximum(pw_150[b_fit], 1e-30))
        slope, intercept = np.polyfit(lf, lp, 1)

        def _band_pk(mask: np.ndarray) -> tuple[float, float]:
            obs = 10.0 * np.log10(np.maximum(pw_150[mask], 1e-30))
            bg = slope * np.log10(freqs_hz[mask]) + intercept
            ex = obs - bg
            idx = int(np.argmax(ex))
            return float(freqs_hz[mask][idx]), float(ex[idx])

        fpk_ab, db_ab = _band_pk(b_ab)
        fpk_gm, db_gm = _band_pk(b_gm)
        lay_out[lay] = {
            "neuronal_psd_ab_mean": float(np.mean(pw_150[b_ab])),
            "neuronal_psd_gm40_mean": float(np.mean(pw_150[b_gm])),
            "f_peak_ab_hz": fpk_ab,
            "peak_db_over_1f_ab": db_ab,
            "f_peak_gm40_hz": fpk_gm,
            "peak_db_over_1f_gm40": db_gm,
        }

    idx_s = int(np.argmin(np.abs(channels_mm - (-0.40))))
    idx_m = int(np.argmin(np.abs(channels_mm - 0.00)))
    idx_d = int(np.argmin(np.abs(channels_mm - 0.30)))
    lfp_ab = [float(np.mean(P_endog[i, b_ab])) for i in (idx_s, idx_m, idx_d)]
    lfp_gm = [float(np.mean(P_endog[i, b_gm])) for i in (idx_s, idx_m, idx_d)]
    sum_ab = max(sum(lfp_ab), 1e-30)
    sum_gm = max(sum(lfp_gm), 1e-30)

    return {
        "layers": lay_out,
        "lfp_laminar_ab": {
            "S": lfp_ab[0], "M": lfp_ab[1], "D": lfp_ab[2],
            "rel_S": lfp_ab[0] / sum_ab, "rel_M": lfp_ab[1] / sum_ab, "rel_D": lfp_ab[2] / sum_ab,
            "D_over_S": lfp_ab[2] / max(lfp_ab[0], 1e-30),
        },
        "lfp_laminar_gm40": {
            "S": lfp_gm[0], "M": lfp_gm[1], "D": lfp_gm[2],
            "rel_S": lfp_gm[0] / sum_gm, "rel_M": lfp_gm[1] / sum_gm, "rel_D": lfp_gm[2] / sum_gm,
            "S_over_D": lfp_gm[0] / max(lfp_gm[2], 1e-30),
        },
    }


def train_hdp_with_ephaptic(
    spec: dict[str, Any],
    w_init: np.ndarray,
    *,
    ext_lambda_per_target: np.ndarray | float,
    ext_weight_nS: float,
    I_ext_pA: np.ndarray,
    R_eph: np.ndarray,
    C_eph: np.ndarray,
    alpha_eph: float = 0.0,
    n_blocks: int = 5,
    block_s: float = 3.0,
    dt_ms: float = 0.2,
    train_seed: int = 1,
    e_layer_masks: np.ndarray | None = None,
    generic_noise_rms_pA: np.ndarray | None = None,
    generic_noise_tau_ms: float = 15.0,
    generic_noise_seed: int = 777,
) -> np.ndarray:
    """Strictly spectrum-blind HDP training with optional per-layer drive, EPH-1, or matched OU noise."""
    import jax
    import jax.numpy as jnp
    from jaxfne import emitters_adex as ea

    n_steps = int(round((block_s * 1000.0) / dt_ms))
    N = int(jnp.shape(spec["params"].C_pF)[0])
    R = len(spec["receptor_tau_ms"])
    dtype = spec["params"].EL_mV.dtype

    pre_j = jnp.asarray(spec["edge_pre"], jnp.int32)
    post_j = jnp.asarray(spec["edge_post"], jnp.int32)
    seg_j = post_j * R + jnp.asarray(spec["edge_receptor"], jnp.int32)
    lag_j = jnp.full(spec["edge_pre"].size, int(round(2.0 / dt_ms)), dtype=jnp.int32)
    d_ext = int(round(2.0 / dt_ms))
    L = int(max(int(np.max(np.asarray(lag_j))), d_ext))

    tau = np.asarray(receptor_tau_ms := spec["receptor_tau_ms"], dtype=np.float64)
    decay_j = jnp.asarray(np.exp(-dt_ms / tau), dtype)
    rev_j = jnp.asarray(spec["receptor_reversal_mV"], dtype)

    targets_j = jnp.asarray(spec["ext_targets"], jnp.int32)
    M_ext = int(targets_j.shape[0])
    w_ext_j = jnp.asarray(ext_weight_nS, dtype)
    lam_arr = np.asarray(ext_lambda_per_target, dtype=np.float64)
    lam_j = jnp.asarray(np.broadcast_to(lam_arr, (M_ext,)), dtype)

    I_const = jnp.asarray(I_ext_pA, dtype)
    is_inh_j = jnp.asarray(spec["block_is_inh"][spec["edge_block"]].astype(np.float32), dtype)
    r_tgt_j = jnp.asarray(spec["target_rates_hz"], dtype)
    tau_r = jnp.asarray(300.0, dtype)
    eta_hdp = jnp.asarray(5e-4, dtype)
    sign_edge = jnp.where(is_inh_j > 0.5, jnp.asarray(1.0, dtype), jnp.asarray(-1.0, dtype))

    use_eph = float(alpha_eph) > 0.0
    R_eph_j = jnp.asarray(R_eph, dtype)
    C_eph_j = jnp.asarray(C_eph, dtype)
    n_eph_ch = int(R_eph.shape[0])

    use_noise = generic_noise_rms_pA is not None
    if use_noise:
        if e_layer_masks is None:
            raise ValueError("e_layer_masks required when generic_noise_rms_pA is provided")
        sigma_per_cell = np.asarray(generic_noise_rms_pA, dtype=np.float64) @ np.asarray(e_layer_masks, dtype=np.float64)
        sigma_noise_j = jnp.asarray(sigma_per_cell, dtype)
        ou_a = float(np.exp(-dt_ms / float(generic_noise_tau_ms)))
        ou_b = float(np.sqrt(max(0.0, 1.0 - ou_a * ou_a)))
    else:
        sigma_noise_j = jnp.zeros((N,), dtype)
        ou_a = 0.0
        ou_b = 0.0

    def _block_step(carry, _):
        V, w_adex, ref, g, ring, ering, q_prev, w_edge, r_aux, eta_prev, t, rkey, nkey = carry
        rkey, ks = jax.random.split(rkey)

        arrived = ring[(t - lag_j) % L, pre_j].astype(dtype)
        added = jax.ops.segment_sum(jnp.abs(w_edge) * arrived, seg_j, num_segments=N * R).reshape(N, R)
        g = g * decay_j[None, :] + added

        earr = ering[(t - d_ext) % L]
        g = g.at[targets_j, 0].add(w_ext_j * earr.astype(dtype))

        I_tot_all = g * (rev_j[None, :] - V[:, None])
        I_eph = jnp.matmul(C_eph_j, q_prev) if use_eph else jnp.zeros((N,), dtype)
        if use_noise:
            nkey, kn = jax.random.split(nkey)
            eta_now = ou_a * eta_prev + ou_b * sigma_noise_j * jax.random.normal(kn, shape=(N,), dtype=dtype)
        else:
            eta_now = eta_prev

        I_step = jnp.sum(I_tot_all, axis=1) + I_const + I_eph + (eta_now if use_noise else jnp.zeros((N,), dtype))
        (V, w_adex, ref), spk = ea.adex_step((V, w_adex, ref), I_step, spec["params"], dt_ms, "default")

        if use_eph:
            I_tot_3rec = (
                jnp.stack([I_tot_all[:, 0] + I_tot_all[:, 3], I_tot_all[:, 1], I_tot_all[:, 2]], axis=1)
                if R == 4
                else I_tot_all
            )
            q_new = jnp.einsum("mnr,nr->m", R_eph_j, I_tot_3rec)
        else:
            q_new = q_prev

        # Exact _homeostatic_ei_step update
        r_inst = spk.astype(dtype) * jnp.asarray(1000.0 / dt_ms, dtype)
        r_aux_new = r_aux + (r_inst - r_aux) / tau_r * jnp.asarray(dt_ms, dtype)
        err_post = jnp.clip((r_aux[post_j] - r_tgt_j[post_j]) / jnp.maximum(r_tgt_j[post_j], 1.0), -2.0, 2.0)
        dw = eta_hdp * sign_edge * err_post * jnp.abs(w_edge)
        w_edge_new = jnp.clip(jnp.abs(w_edge) + dw, 0.05, 50.0)

        ring = ring.at[t % L].set(spk)
        extc = jax.random.poisson(ks, lam_j).astype(jnp.int32)
        ering = ering.at[t % L].set(extc)
        return (V, w_adex, ref, g, ring, ering, q_new, w_edge_new, r_aux_new, eta_now, t + 1, rkey, nkey), None

    w_curr = jnp.asarray(w_init, dtype)
    for bi in range(n_blocks):
        if use_noise:
            nk = jax.random.PRNGKey(int(generic_noise_seed) + 1000 * int(train_seed) + bi)
            nk, kn0 = jax.random.split(nk)
            eta0 = sigma_noise_j * jax.random.normal(kn0, shape=(N,), dtype=dtype)
        else:
            nk = jax.random.PRNGKey(0)
            eta0 = jnp.zeros((N,), dtype)
        carry0 = (
            jnp.asarray(spec["params"].EL_mV, dtype),
            jnp.zeros((N,), dtype),
            jnp.zeros((N,), jnp.int32),
            jnp.zeros((N, R), dtype),
            jnp.zeros((L, N), jnp.bool_),
            jnp.zeros((L, M_ext), jnp.int32),
            jnp.zeros((n_eph_ch,), dtype),
            w_curr,
            jnp.zeros((N,), dtype),
            eta0,
            jnp.int32(0),
            jax.random.PRNGKey(3000 * int(train_seed) + bi),
            nk,
        )
        carry_end, _ = jax.lax.scan(_block_step, carry0, None, length=n_steps)
        w_curr = carry_end[7]

    return np.asarray(w_curr, dtype=np.float32)


POP12_NAMES = tuple(f"{lay}_{comp}" for lay in ("S", "M", "D") for comp in COMP_NAMES)
COMP_POLARITY = (1.0, 1.0, -1.0, -1.0)
POP12_POLARITY = COMP_POLARITY * 3


def decompose_lfp_population_pair_cross_spectra(
    I_4comp_1ms: np.ndarray,
    K_pop: np.ndarray,
    channel_order: tuple[tuple[str, str], ...],
    n_per_layer: int,
    freqs_hz: np.ndarray,
    channels_mm: np.ndarray,
    *,
    discard_ms: int = 2000,
) -> dict[str, Any]:
    """Exact 12x12 population-pair signed cross-spectral LFP decomposition and ablations."""
    M = int(n_per_layer)
    X = np.asarray(I_4comp_1ms[discard_ms:], dtype=np.float64)
    n_win = X.shape[0] // 1000
    X_w = X[: n_win * 1000].reshape(n_win, 1000, 3, M, 4)
    tapers = signal.windows.dpss(1000, NW=2.0, Kmax=3)
    xw = X_w[:, None, :, :, :, :] * tapers[None, :, :, None, None, None]
    I_f = np.fft.rfft(xw, axis=2)[:, :, 1:151, :, :, :].reshape(n_win * 3, 150, 3, M, 4)
    K_tap = float(I_f.shape[0])

    ch_map = {}
    for ci, (lm, rm) in enumerate(channel_order):
        ch_map[(lm, rm.replace("GABA_", ""))] = ci

    n_c, n_f = K_pop.shape[1], K_pop.shape[2]
    K_lmc = np.zeros((3, M, n_c, n_f, 4), dtype=np.complex128)
    src_rec = ("AMPA", "AMPA", "PV", "SST")
    for li, lm in enumerate(("S", "M", "D")):
        for ci, rm in enumerate(src_rec):
            K_lmc[li, :, :, :, ci] = K_pop[:, :, :, ch_map[(lm, rm)]]

    Phi_lmc = K_lmc[None, :, :, :, :, :] * np.transpose(I_f, (0, 2, 3, 1, 4))[:, :, :, None, :, :] / float(M)
    Phi_tot = np.sum(Phi_lmc, axis=(1, 2, 5))
    P_LFP = np.mean(np.abs(Phi_tot) ** 2, axis=0)

    Phi_pop = np.sum(Phi_lmc, axis=2).transpose(0, 1, 4, 2, 3).reshape(int(K_tap), 12, n_c, n_f)
    P_12x12 = np.einsum("kpcf,kqcf->cfpq", Phi_pop, Phi_pop.conj()).real / K_tap
    pair_closure_err = float(
        np.max(np.abs(P_LFP - np.sum(P_12x12, axis=(2, 3)))) / max(float(np.max(np.abs(P_LFP))), 1e-30)
    )

    K_bar = np.mean(K_lmc, axis=1).transpose(0, 3, 1, 2).reshape(12, n_c, n_f)
    I_bar = np.mean(I_f, axis=3).transpose(0, 2, 3, 1).reshape(int(K_tap), 12, n_f)
    H_pq = (K_bar[:, None, :, :] * K_bar[None, :, :, :].conj()).transpose(2, 3, 0, 1)  # [C, F, 12, 12]
    S_pq = np.einsum("kpf,kqf->fpq", I_bar, I_bar.conj()) / K_tap  # [F, 12, 12]
    T_real = H_pq.real * S_pq[None, :, :, :].real
    T_quad = -H_pq.imag * S_pq[None, :, :, :].imag
    P_coh = T_real + T_quad
    P_disp = P_12x12 - P_coh
    coh_disp_closure_err = float(
        np.max(np.abs(P_12x12 - (P_coh + P_disp))) / max(float(np.max(np.abs(P_LFP))), 1e-30)
    )

    P_layer_3x3 = np.sum(P_12x12.reshape(n_c, n_f, 3, 4, 3, 4), axis=(3, 5))  # [C, F, 3, 3]
    b_ab = (freqs_hz >= 10.0) & (freqs_hz <= 30.0)
    b_gm = (freqs_hz >= 40.0) & (freqs_hz <= 100.0)

    layer_pair_profiles: dict[str, Any] = {}
    for bname, bm in (("ab", b_ab), ("gm40", b_gm)):
        pm = np.mean(P_layer_3x3[:, bm, :, :], axis=1)  # [C, 3, 3]
        layer_pair_profiles[bname] = {
            "S_S": pm[:, 0, 0].tolist(),
            "M_M": pm[:, 1, 1].tolist(),
            "D_D": pm[:, 2, 2].tolist(),
            "two_S_M": (2.0 * pm[:, 0, 1]).tolist(),
            "two_S_D": (2.0 * pm[:, 0, 2]).tolist(),
            "two_M_D": (2.0 * pm[:, 1, 2]).tolist(),
        }

    idx_s = int(np.argmin(np.abs(channels_mm - (-0.40))))
    idx_m = int(np.argmin(np.abs(channels_mm - 0.00)))
    idx_d = int(np.argmin(np.abs(channels_mm - 0.30)))

    depths_out: dict[str, Any] = {}
    for dname, di in (("S_z_neg0p40", idx_s), ("M_z_0p00", idx_m), ("D_z_pos0p30", idx_d)):
        depths_out[dname] = {}
        for bname, bm in (("ab", b_ab), ("gm40", b_gm)):
            pm = np.mean(P_layer_3x3[di, bm, :, :], axis=0)
            pairs_list: list[dict[str, Any]] = []
            for p in range(12):
                for q in range(p + 1, 12):
                    p_tot = 2.0 * float(np.mean(P_12x12[di, bm, p, q]))
                    p_coh = 2.0 * float(np.mean(P_coh[di, bm, p, q]))
                    p_disp = 2.0 * float(np.mean(P_disp[di, bm, p, q]))
                    t_r = 2.0 * float(np.mean(T_real[di, bm, p, q]))
                    t_q = 2.0 * float(np.mean(T_quad[di, bm, p, q]))
                    H_avg = complex(np.mean(H_pq[di, bm, p, q]))
                    S_avg = complex(np.mean(S_pq[bm, p, q]))
                    S_pp = float(np.mean(S_pq[bm, p, p].real))
                    S_qq = float(np.mean(S_pq[bm, q, q].real))
                    proj_cos = float(H_avg.real / max(abs(H_avg), 1e-30))
                    proj_deg = float(np.degrees(np.angle(H_avg)))
                    src_cos = float(S_avg.real / max(abs(S_avg), 1e-30))
                    src_cond = float(POP12_POLARITY[p] * POP12_POLARITY[q] * src_cos)
                    coherency = float(abs(S_avg) / max(np.sqrt(max(S_pp * S_qq, 0.0)), 1e-30))
                    if p_tot >= 0.0:
                        mech = "positive"
                    elif abs(t_q) > abs(t_r) and t_q < 0.0:
                        mech = "quadrature_phase_interaction"
                    elif proj_cos < 0.0 and src_cos >= 0.0:
                        mech = "opposite_projection_inphase_current"
                    elif proj_cos >= 0.0 and src_cos < 0.0:
                        mech = "same_projection_antiphase_current"
                    else:
                        mech = "quadrature_phase_interaction"
                    pairs_list.append({
                        "pair": f"{POP12_NAMES[p]}__{POP12_NAMES[q]}",
                        "P_pair_total": p_tot,
                        "P_pair_coh": p_coh,
                        "P_pair_disp": p_disp,
                        "T_real": t_r,
                        "T_quad": t_q,
                        "proj_cos_psi": proj_cos,
                        "proj_phase_deg": proj_deg,
                        "src_cos_phi_current": src_cos,
                        "src_cos_phi_cond_aligned": src_cond,
                        "src_coherency": coherency,
                        "negative_mechanism": mech,
                    })
            pairs_list.sort(key=lambda r: abs(r["P_pair_total"]), reverse=True)
            depths_out[dname][bname] = {
                "P_LFP": float(np.mean(P_LFP[di, bm])),
                "layer_pair_3x3": {
                    "S_S": float(pm[0, 0]),
                    "M_M": float(pm[1, 1]),
                    "D_D": float(pm[2, 2]),
                    "two_S_M": float(2.0 * pm[0, 1]),
                    "two_S_D": float(2.0 * pm[0, 2]),
                    "two_M_D": float(2.0 * pm[1, 2]),
                },
                "top8_offdiag_pairs": pairs_list[:8],
            }

    ablations = {
        "P_full": P_LFP,
        "P_diag_layers_only": P_layer_3x3[:, :, 0, 0] + P_layer_3x3[:, :, 1, 1] + P_layer_3x3[:, :, 2, 2],
        "P_no_D_layer": np.sum(P_layer_3x3[:, :, :2, :2], axis=(2, 3)),
        "P_no_S_layer": np.sum(P_layer_3x3[:, :, 1:, 1:], axis=(2, 3)),
        "P_no_S_D_cross": P_LFP - (P_layer_3x3[:, :, 0, 2] + P_layer_3x3[:, :, 2, 0]),
    }

    return {
        "pop12_names": list(POP12_NAMES),
        "max_pair_closure_err": pair_closure_err,
        "max_coh_disp_closure_err": coh_disp_closure_err,
        "layer_pair_profiles": layer_pair_profiles,
        "depths": depths_out,
        "ablation_maps": ablations,
    }


def compute_isi_cv_by_layer(
    spikes_eval: np.ndarray,
    neuron_layer: list[str],
    dt_ms: float,
) -> dict[str, Any]:
    """Compute per-layer ISI CV across neurons with at least 3 spikes."""
    sp = np.asarray(spikes_eval)
    out: dict[str, Any] = {}
    for lay in ("S", "M", "D"):
        idxs = [j for j, ln in enumerate(neuron_layer) if ln == lay]
        cvs: list[float] = []
        for j in idxs:
            st = np.flatnonzero(sp[:, j])
            if st.size >= 3:
                isis = np.diff(st) * float(dt_ms)
                mu = float(np.mean(isis))
                if mu > 1e-12:
                    cvs.append(float(np.std(isis) / mu))
        out[lay] = {
            "mean_cv": float(np.mean(cvs)) if cvs else 0.0,
            "median_cv": float(np.median(cvs)) if cvs else 0.0,
            "n_valid": int(len(cvs)),
        }
    return out


def compute_block_weight_divergence(
    w_a: np.ndarray,
    w_b: np.ndarray,
    edge_block: np.ndarray,
    block_names: list[str],
) -> dict[str, Any]:
    """Compare two weight vectors at both edge-level and block-mean level."""
    wa = np.asarray(w_a, dtype=np.float64)
    wb = np.asarray(w_b, dtype=np.float64)
    eb = np.asarray(edge_block, dtype=np.int32)
    edge_rel = float(np.linalg.norm(wa - wb) / max(float(np.linalg.norm(wa)), 1e-12))

    n_blk = len(block_names)
    cnt = np.bincount(eb, minlength=n_blk).astype(np.float64)
    sum_a = np.bincount(eb, weights=wa, minlength=n_blk)
    sum_b = np.bincount(eb, weights=wb, minlength=n_blk)
    valid = cnt > 0
    ma = sum_a[valid] / cnt[valid]
    mb = sum_b[valid] / cnt[valid]
    blk_rel = float(np.linalg.norm(ma - mb) / max(float(np.linalg.norm(ma)), 1e-12))
    ma_c = ma - np.mean(ma)
    mb_c = mb - np.mean(mb)
    den = float(np.sqrt(np.sum(ma_c ** 2) * np.sum(mb_c ** 2)))
    blk_corr = 1.0 if den < 1e-30 else float(np.sum(ma_c * mb_c) / den)

    valid_idx = np.flatnonzero(valid)
    rel_changes = []
    for k, bi in enumerate(valid_idx):
        rc = float(abs(mb[k] - ma[k]) / max(abs(ma[k]), 1e-12))
        rel_changes.append({
            "block": block_names[int(bi)],
            "mean_a_nS": float(ma[k]),
            "mean_b_nS": float(mb[k]),
            "rel_change": rc,
        })
    rel_changes.sort(key=lambda r: r["rel_change"], reverse=True)
    return {
        "edge_rel_l2_diff": edge_rel,
        "block_mean_rel_l2_diff": blk_rel,
        "block_mean_corr": blk_corr,
        "top5_changed_blocks": rel_changes[:5],
    }


def build_scaled_column_spec(
    n_total: int,
    *,
    scaling_mode: str,
    seed: int = 1,
) -> dict[str, Any]:
    """Build an N-neuron column under fixed_K or fixed_p scaling without mutating emergence_adex."""
    import json
    from jaxfne import emitters_adex as ea
    from jomission.laminar import emergence_adex as em

    if scaling_mode not in ("fixed_K", "fixed_p"):
        raise ValueError(f"Unknown scaling_mode={scaling_mode!r}")

    rng = np.random.default_rng(int(seed))
    tensor = json.loads(em.MACAQUE_TENSOR_PATH.read_text(encoding="utf-8"))
    v1 = tensor["areas"]["V1"]["layers_6"]

    ctypes = ("E", "PV", "SST")
    layer_groups = {"S": ("L2", "L3"), "M": ("L4",), "D": ("L5", "L6")}
    pop_weights: dict[tuple[str, str], float] = {}
    for lay, sublays in layer_groups.items():
        for sl in sublays:
            sh = float(v1[sl]["derived_neuronal_share_of_area"])
            simp = v1[sl]["derived_neuronal_simplex"]
            for ct in ctypes:
                pop_weights[(lay, ct)] = pop_weights.get((lay, ct), 0.0) + sh * float(simp[ct])

    tot_w = sum(pop_weights.values())
    counts = {k: max(4, int(round(n_total * (w / tot_w)))) for k, w in pop_weights.items()}
    counts[("S", "E")] = max(4, counts[("S", "E")] + (int(n_total) - sum(counts.values())))

    labels_adex: list[str] = []
    pop_names: list[str] = []
    pop_slices: dict[str, slice] = {}
    neuron_layer: list[str] = []
    neuron_ctype: list[str] = []
    target_rates = np.zeros(n_total, dtype=np.float32)

    idx = 0
    for lay in em.LAYERS:
        for ct in ctypes:
            cnt = counts[(lay, ct)]
            pname = f"{lay}_{ct}"
            pop_names.append(pname)
            pop_slices[pname] = slice(idx, idx + cnt)
            labels_adex.extend([em._adex_label(ct)] * cnt)
            neuron_layer.extend([lay] * cnt)
            neuron_ctype.extend([ct] * cnt)
            target_rates[idx : idx + cnt] = em.INDEPENDENT_RATE_TARGETS_HZ[(lay, ct)]
            idx += cnt

    params = ea.make_adex_params(labels_adex)
    em_probs = em._allen_collapse_probs(include_vip=False)
    scale_boost_1200 = 2500.0 / 1200.0
    p_scale = (1200.0 / float(n_total)) if scaling_mode == "fixed_K" else 1.0
    w_scale = 1.0 if scaling_mode == "fixed_K" else (1200.0 / float(n_total))

    pre_list: list[np.ndarray] = []
    post_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    rec_list: list[np.ndarray] = []
    blk_list: list[np.ndarray] = []
    block_names: list[str] = []
    block_is_inh: list[bool] = []
    block_w0: list[float] = []

    for b_pre in pop_names:
        l_pre, ct_pre = b_pre.split("_")
        s_pre = pop_slices[b_pre]
        idx_pre = np.arange(s_pre.start, s_pre.stop, dtype=np.int32)
        rec = em._receptor_for_ctype(ct_pre)
        is_inh = ct_pre != "E"
        w0 = (0.8 if not is_inh else 2.2) * w_scale
        for b_post in pop_names:
            l_post, ct_post = b_post.split("_")
            s_post = pop_slices[b_post]
            idx_post = np.arange(s_post.start, s_post.stop, dtype=np.int32)
            p_raw = em_probs[(l_pre, ct_pre, l_post, ct_post)]
            p_1200 = min(0.85, max(0.0, p_raw * scale_boost_1200))
            p_eff = min(0.85, max(0.0, p_1200 * p_scale))
            if p_eff <= 0.0:
                continue
            mat = rng.random((idx_pre.size, idx_post.size)) < p_eff
            if b_pre == b_post:
                np.fill_diagonal(mat, False)
            ii, jj = np.nonzero(mat)
            if ii.size == 0:
                continue
            bid = len(block_names)
            block_names.append(f"{b_pre}->{b_post}")
            block_is_inh.append(is_inh)
            block_w0.append(w0)
            pre_list.append(idx_pre[ii])
            post_list.append(idx_post[jj])
            wj = w0 * np.exp(0.25 * rng.standard_normal(ii.size))
            w_list.append(wj.astype(np.float32))
            rec_list.append(np.full(ii.size, rec, dtype=np.int32))
            blk_list.append(np.full(ii.size, bid, dtype=np.int32))

    rec_names = ("AMPA", "GABA_PV", "GABA_SST")
    return {
        "include_vip": False,
        "n_total": int(n_total),
        "scaling_mode": scaling_mode,
        "seed": int(seed),
        "pop_names": pop_names,
        "pop_slices": pop_slices,
        "neuron_layer": neuron_layer,
        "neuron_ctype": neuron_ctype,
        "target_rates_hz": target_rates,
        "params": params,
        "edge_pre": np.concatenate(pre_list),
        "edge_post": np.concatenate(post_list),
        "edge_weight_nS": np.concatenate(w_list),
        "edge_receptor": np.concatenate(rec_list),
        "edge_block": np.concatenate(blk_list),
        "block_names": block_names,
        "block_is_inh": np.asarray(block_is_inh, dtype=bool),
        "block_w0": np.asarray(block_w0, dtype=np.float32),
        "receptor_names": rec_names,
        "receptor_tau_ms": tuple(em.SYNAPTIC_TAU_MS[r] for r in rec_names),
        "receptor_reversal_mV": tuple(em.SYNAPTIC_REV_MV[r] for r in rec_names),
        "ext_targets": np.arange(n_total, dtype=np.int32),
        "ext_weight_nS": 2.0,
        "ext_rate_hz_base": 1200.0,
    }


def build_nmda_split_column_spec(
    base_spec: dict[str, Any],
    *,
    nmda_edge_mask: np.ndarray,
    nmda_frac: float = 0.80,
    tau_nmda_ms: float = 50.0,
) -> dict[str, Any]:
    """Split selected excitatory edges into fast AMPA + charge-matched slow NMDA (receptor 3)."""
    if len(base_spec["receptor_tau_ms"]) != 3:
        raise ValueError("build_nmda_split_column_spec expects a 3-receptor base_spec")
    mask = np.asarray(nmda_edge_mask, dtype=bool)
    w_old = np.asarray(base_spec["edge_weight_nS"], dtype=np.float64)
    rec_old = np.asarray(base_spec["edge_receptor"], dtype=np.int32)
    pre_old = np.asarray(base_spec["edge_pre"], dtype=np.int32)
    post_old = np.asarray(base_spec["edge_post"], dtype=np.int32)
    blk_old = np.asarray(base_spec["edge_block"], dtype=np.int32)
    if mask.shape != w_old.shape:
        raise ValueError(f"nmda_edge_mask shape {mask.shape} != {w_old.shape}")
    if np.any(mask & (rec_old != 0)):
        raise ValueError("nmda_edge_mask may only select excitatory (receptor==0) edges")

    tau_ampa = float(base_spec["receptor_tau_ms"][0])
    tau_nmda = float(tau_nmda_ms)
    frac = float(nmda_frac)
    if not (0.0 <= frac <= 1.0):
        raise ValueError(f"nmda_frac must be in [0, 1], got {frac}")

    split_idx = np.flatnonzero(mask)
    keep_idx = np.flatnonzero(~mask)

    pre_parts = [pre_old[keep_idx]]
    post_parts = [post_old[keep_idx]]
    rec_parts = [rec_old[keep_idx]]
    blk_parts = [blk_old[keep_idx]]
    w_parts = [w_old[keep_idx]]

    if split_idx.size > 0:
        if frac < 1.0:
            pre_parts.append(pre_old[split_idx])
            post_parts.append(post_old[split_idx])
            rec_parts.append(np.zeros(split_idx.size, dtype=np.int32))
            blk_parts.append(blk_old[split_idx])
            w_parts.append((1.0 - frac) * w_old[split_idx])
        if frac > 0.0:
            pre_parts.append(pre_old[split_idx])
            post_parts.append(post_old[split_idx])
            rec_parts.append(np.full(split_idx.size, 3, dtype=np.int32))
            blk_parts.append(blk_old[split_idx])
            w_parts.append(frac * w_old[split_idx] * (tau_ampa / tau_nmda))

    new_spec = dict(base_spec)
    new_spec["edge_pre"] = np.concatenate(pre_parts)
    new_spec["edge_post"] = np.concatenate(post_parts)
    new_spec["edge_receptor"] = np.concatenate(rec_parts)
    new_spec["edge_block"] = np.concatenate(blk_parts)
    new_spec["edge_weight_nS"] = np.concatenate(w_parts).astype(np.float32)
    new_spec["receptor_names"] = (*base_spec["receptor_names"], "NMDA")
    new_spec["receptor_tau_ms"] = (*base_spec["receptor_tau_ms"], tau_nmda)
    new_spec["receptor_reversal_mV"] = (*base_spec["receptor_reversal_mV"], float(base_spec["receptor_reversal_mV"][0]))

    taus_old = np.asarray(base_spec["receptor_tau_ms"], dtype=np.float64)
    taus_new = np.asarray(new_spec["receptor_tau_ms"], dtype=np.float64)
    q_old = float(np.sum(w_old * taus_old[rec_old]))
    q_new = float(np.sum(np.asarray(new_spec["edge_weight_nS"], dtype=np.float64) * taus_new[new_spec["edge_receptor"]]))
    new_spec["nmda_charge_ratio"] = float(q_new / max(q_old, 1e-30))
    new_spec["nmda_charge_rel_err"] = float(abs(q_new - q_old) / max(q_old, 1e-30))
    return new_spec


def reconstruct_inverse_source_covariance(
    K_pop: np.ndarray,
    channel_order: tuple[tuple[str, str], ...],
    freqs_hz: np.ndarray,
    proto_ab: np.ndarray,
    proto_gm40: np.ndarray,
    channels_mm: np.ndarray,
    *,
    classes: tuple[str, ...] = ("freq_invariant", "diagonal", "within_layer", "full_cross"),
    gamma_caps: tuple[float, ...] = (0.05, 0.15, 0.30, 0.50, 0.80),
    n_restarts: int = 4,
    seed: int = 20261211,
) -> dict[str, Any]:
    """PSD-constrained inverse 9x9 source cross-spectral reconstruction against empirical motifs."""
    from scipy import optimize

    K_bar = np.mean(np.asarray(K_pop, dtype=np.complex128), axis=0)  # [C, F, 9]
    b_ab = (freqs_hz >= 10.0) & (freqs_hz <= 30.0)
    b_gm = (freqs_hz >= 40.0) & (freqs_hz <= 100.0)
    K_ab = K_bar[:, b_ab, :]  # [C, Fab, 9]
    K_gm = K_bar[:, b_gm, :]  # [C, Fgm, 9]

    idx_s = int(np.argmin(np.abs(channels_mm - (-0.40))))
    idx_d = int(np.argmin(np.abs(channels_mm - 0.30)))
    tgt_ab = np.asarray(proto_ab, dtype=np.float64)
    tgt_gm = np.asarray(proto_gm40, dtype=np.float64)

    def _pearson_v(a: np.ndarray, b: np.ndarray) -> float:
        ac = a - np.mean(a)
        bc = b - np.mean(b)
        den = float(np.sqrt(np.sum(ac * ac) * np.sum(bc * bc)))
        return 0.0 if den < 1e-30 else float(np.sum(ac * bc) / den)

    def _band_corr(K_b: np.ndarray, S: np.ndarray, tgt: np.ndarray) -> tuple[float, np.ndarray]:
        P_cf = np.einsum("cfp,pq,cfq->cf", K_b, S, K_b.conj()).real
        P_cf = np.maximum(P_cf, 0.0)
        mu = P_cf.mean(axis=0, keepdims=True)
        sd = np.maximum(P_cf.std(axis=0, keepdims=True), 1e-12)
        prof = ((P_cf - mu) / sd).mean(axis=1)
        return _pearson_v(prof, tgt), P_cf.mean(axis=1)

    def _build_R_full(vec: np.ndarray, gamma_max: float, rank: int = 5) -> np.ndarray:
        U = (vec[: 9 * rank] + 1j * vec[9 * rank : 18 * rank]).reshape(9, rank)
        norms = np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        U = U / norms
        G = U @ U.conj().T
        np.fill_diagonal(G, 1.0 + 0.0j)
        off = np.abs(G - np.diag(np.diag(G)))
        max_off = float(np.max(off))
        lam = min(1.0, float(gamma_max) / max(max_off, 1e-12))
        R = (1.0 - lam) * np.eye(9, dtype=np.complex128) + lam * G
        np.fill_diagonal(R, 1.0 + 0.0j)
        return R

    def _build_R_within_layer(vec: np.ndarray, gamma_max: float, rank: int = 3) -> np.ndarray:
        R = np.eye(9, dtype=np.complex128)
        stride = 2 * 3 * rank
        for li in range(3):
            sub = vec[li * stride : (li + 1) * stride]
            U = (sub[: 3 * rank] + 1j * sub[3 * rank :]).reshape(3, rank)
            U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
            G = U @ U.conj().T
            np.fill_diagonal(G, 1.0 + 0.0j)
            off = np.abs(G - np.diag(np.diag(G)))
            lam = min(1.0, float(gamma_max) / max(float(np.max(off)), 1e-12))
            Rl = (1.0 - lam) * np.eye(3, dtype=np.complex128) + lam * G
            np.fill_diagonal(Rl, 1.0 + 0.0j)
            R[li * 3 : (li + 1) * 3, li * 3 : (li + 1) * 3] = Rl
        return R

    def _assemble_S(theta: np.ndarray, R: np.ndarray) -> np.ndarray:
        d = np.exp(np.clip(theta, -3.5, 3.5))
        S = (d[:, None] * d[None, :]) * R
        return 0.5 * (S + S.conj().T)

    def _summarize_fit(name: str, S_ab: np.ndarray, S_gm: np.ndarray, gamma_cap: float) -> dict[str, Any]:
        r_ab, p_ab = _band_corr(K_ab, S_ab, tgt_ab)
        r_gm, p_gm = _band_corr(K_gm, S_gm, tgt_gm)
        ds_ab = float(p_ab[idx_d] / max(p_ab[idx_s], 1e-30))
        sd_gm = float(p_gm[idx_s] / max(p_gm[idx_d], 1e-30))

        def _mat_stats(S: np.ndarray) -> dict[str, Any]:
            eigs = np.linalg.eigvalsh(S)
            diag = np.maximum(np.real(np.diag(S)), 1e-30)
            coh_mat = np.abs(S) / np.sqrt(np.outer(diag, diag))
            np.fill_diagonal(coh_mat, 0.0)
            src_s = float(np.sum(diag[0:3]))
            src_d = float(np.sum(diag[6:9]))
            cross_pairs = []
            for p in range(9):
                for q in range(p + 1, 9):
                    if channel_order[p][0] != channel_order[q][0]:
                        cross_pairs.append({
                            "pair": f"{channel_order[p][0]}_{channel_order[p][1]}__{channel_order[q][0]}_{channel_order[q][1]}",
                            "coherency": float(coh_mat[p, q]),
                            "phase_deg": float(np.degrees(np.angle(S[p, q]))),
                        })
            cross_pairs.sort(key=lambda r: r["coherency"], reverse=True)
            return {
                "min_eig": float(np.min(eigs)),
                "max_offdiag_coherency": float(np.max(coh_mat)),
                "src_D_over_S": float(src_d / max(src_s, 1e-30)),
                "src_S_over_D": float(src_s / max(src_d, 1e-30)),
                "top5_cross_layer_coherencies": cross_pairs[:5],
            }

        return {
            "class_name": name,
            "gamma_cap": float(gamma_cap),
            "r_ab": float(r_ab),
            "r_gm40": float(r_gm),
            "ds_ab": ds_ab,
            "sd_gm40": sd_gm,
            "S_ab_stats": _mat_stats(S_ab),
            "S_gm_stats": _mat_stats(S_gm),
            "S_ab_real": S_ab.real.tolist(),
            "S_ab_imag": S_ab.imag.tolist(),
            "S_gm_real": S_gm.real.tolist(),
            "S_gm_imag": S_gm.imag.tolist(),
        }

    rng = np.random.default_rng(int(seed))
    results: dict[str, Any] = {}

    def _solve_opt(dim: int, unpack_fn: Any) -> tuple[np.ndarray, np.ndarray]:
        best_val = 1e9
        best_x = np.zeros(dim, dtype=np.float64)
        bounds = [(-3.5, 3.5)] * min(18, dim) + [(-3.0, 3.0)] * max(0, dim - 18)

        def _obj(x: np.ndarray) -> float:
            S_ab, S_gm = unpack_fn(x)
            rab, _ = _band_corr(K_ab, S_ab, tgt_ab)
            rgm, _ = _band_corr(K_gm, S_gm, tgt_gm)
            return -(rab + rgm)

        for ri in range(n_restarts):
            x0 = np.zeros(dim, dtype=np.float64) if ri == 0 else rng.normal(0.0, 0.6, size=dim)
            res = optimize.minimize(_obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 180})
            if float(res.fun) < best_val:
                best_val = float(res.fun)
                best_x = res.x.copy()
        return unpack_fn(best_x)

    if "freq_invariant" in classes:
        gcap = 0.80
        dim = 9 + 2 * 9 * 5
        S_ab, S_gm = _solve_opt(
            dim,
            lambda x: (
                _assemble_S(x[:9], _build_R_full(x[9:], gcap, rank=5)),
                _assemble_S(x[:9], _build_R_full(x[9:], gcap, rank=5)),
            ),
        )
        results["freq_invariant"] = _summarize_fit("freq_invariant", S_ab, S_gm, gcap)

    if "diagonal" in classes:
        S_ab, S_gm = _solve_opt(
            18,
            lambda x: (_assemble_S(x[:9], np.eye(9, dtype=np.complex128)), _assemble_S(x[9:18], np.eye(9, dtype=np.complex128))),
        )
        results["diagonal"] = _summarize_fit("diagonal", S_ab, S_gm, 0.0)

    if "within_layer" in classes:
        gcap = 0.80
        u_dim = 3 * 2 * 3 * 3
        dim = 18 + 2 * u_dim
        S_ab, S_gm = _solve_opt(
            dim,
            lambda x: (
                _assemble_S(x[:9], _build_R_within_layer(x[18 : 18 + u_dim], gcap, rank=3)),
                _assemble_S(x[9:18], _build_R_within_layer(x[18 + u_dim :], gcap, rank=3)),
            ),
        )
        results["within_layer"] = _summarize_fit("within_layer", S_ab, S_gm, gcap)

    if "full_cross" in classes:
        u_dim = 2 * 9 * 5
        dim = 18 + 2 * u_dim
        for gcap in gamma_caps:
            key = f"full_cross_g{str(gcap).replace('.', 'p')}"
            S_ab, S_gm = _solve_opt(
                dim,
                lambda x, gc=gcap: (
                    _assemble_S(x[:9], _build_R_full(x[18 : 18 + u_dim], gc, rank=5)),
                    _assemble_S(x[9:18], _build_R_full(x[18 + u_dim :], gc, rank=5)),
                ),
            )
            results[key] = _summarize_fit(key, S_ab, S_gm, gcap)

    return results
