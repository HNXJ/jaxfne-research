"""District 3/4: NMDA-calibrated cortical column + TC-RE loop + multi-condition FIM rank analysis.

Leaves ``jomission/integrated/core.py`` v1 defaults completely untouched for backward compatibility.
Directly tests two hypotheses left open by City v1 and District 5:
  1. Does realistic recurrent NMDA weighting onto PV interneurons yield subanesthetic Ketamine
     disinhibition (``delta_E_subanes > delta_E_anes``) alongside Propofol suppression and TC-RE rebound?
  2. Does combining pharmacological perturbations (``Baseline + Propofol + Ketamine + ACh``) break
     District 5's rank-1/4 single-condition MEG/EEG conductance degeneracy?
"""
from __future__ import annotations

import functools
import time
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jomission.integrated.core import (
    AugmentationConfig,
    IntegratedColumnConfig,
    _float_key_bits,
    _freeze_static_value,
    _mod_from_numeric_key,
    _mod_numeric_key,
    _thaw_static_value,
    _unfloat_key_bits,
    compute_four_modality_observables,
    verify_radial_meg_nullity_and_eeg_sensitivity,
)
from jomission.integrated.pharmacology import (
    ReceptorModulation,
    _jax_float_dtype,
    ach_modulation,
    da_modulation,
    ketamine_nmda_modulation,
    make_closed_pk_mass_balance_check,
    propofol_gabaa_modulation,
    verify_pk_mass_conservation,
)
from jomission.integrated.thalamocortical import (
    ThalamocorticalConfig,
    init_tcre_state,
    step_tcre_oscillator,
)

INTEGRATED_CITY_V2_DEV_8: list[int] = [9018, 9019, 9020, 9021, 9022, 9023, 9024, 9025]
INTEGRATED_CITY_V2_LOCKED_8: list[int] = [9027, 9028, 9029, 9030, 9031, 9032, 9033, 9034]

_FORBIDDEN_V2_RANGES: tuple[tuple[int, int], ...] = (
    (1377, 1377),
    (2018, 2042),
    (2050, 2067),
    (3018, 3034),
    (4018, 4057),
    (5018, 5034),
    (6018, 6034),
    (7018, 7034),
    (8018, 8034),
    (9027, 9034),
)


def validate_city_v2_seeds(seeds: list[int]) -> None:
    if not seeds:
        raise ValueError("seeds must be non-empty")
    for s in seeds:
        sv = int(s)
        for lo, hi in _FORBIDDEN_V2_RANGES:
            if lo <= sv <= hi:
                raise RuntimeError(f"IntegratedCityV2: seed {sv} forbidden (overlaps [{lo}..{hi}])")


@dataclass(frozen=True)
class IntegratedCityV2Config:
    """NMDA-rich cortical column coupled bidirectionally to TC-RE rebound loop."""

    col: IntegratedColumnConfig = IntegratedColumnConfig(
        n_e=40,
        n_pv=10,
        n_sst=6,
        n_vip=4,
        dt_ms=1.0,
        duration_ms=1000.0,
        warmup_ms=200.0,
    )
    tcre: ThalamocorticalConfig = ThalamocorticalConfig(g_tc_ctx=0.45, g_ctx_tc=0.18)
    k_nmda_ee: float = 0.75
    k_nmda_epv: float = 2.40
    tonic_e_drive: float = 13.8
    tonic_pv_drive: float = 7.2


def _simulate_v2_single_seed(
    seed_key: jax.Array,
    v2_cfg: IntegratedCityV2Config,
    mod: ReceptorModulation,
    scale_n: float = 1.0,
) -> dict[str, jax.Array]:
    cfg = v2_cfg.col
    n_e = max(8, int(round(cfg.n_e * scale_n)))
    n_pv = max(4, int(round(cfg.n_pv * scale_n)))
    n_sst = max(2, int(round(cfg.n_sst * scale_n)))
    n_vip = max(2, int(round(cfg.n_vip * scale_n)))
    n_steps = int(round(cfg.duration_ms / cfg.dt_ms))

    dec_ampa = jnp.float32(np.exp(-cfg.dt_ms / max(0.5, cfg.tau_ampa_ms)))
    dec_nmda = jnp.float32(np.exp(-cfg.dt_ms / max(1.0, cfg.tau_nmda_ms)))
    dec_gabaa = jnp.float32(np.exp(-cfg.dt_ms / max(0.5, cfg.tau_gabaa_ms * mod.tau_gabaa_mult)))
    dec_gabab = jnp.float32(np.exp(-cfg.dt_ms / max(1.0, cfg.tau_gabab_ms)))
    dec_m = jnp.float32(np.exp(-cfg.dt_ms / max(1.0, cfg.tau_m_ms)))
    dec_v_e = jnp.float32(np.exp(-cfg.dt_ms / 20.0))
    dec_v_pv = jnp.float32(np.exp(-cfg.dt_ms / 10.0))
    dec_v_sst = jnp.float32(np.exp(-cfg.dt_ms / 20.0))
    dec_v_vip = jnp.float32(np.exp(-cfg.dt_ms / 15.0))

    g_gabaa = jnp.float32(mod.g_gabaa_mult * mod.g_da_d1_gabaa_mult)
    g_nmda_e = jnp.float32(mod.g_nmda_e_mult * mod.g_da_d1_nmda_mult)
    g_nmda_pv = jnp.float32(mod.g_nmda_pv_mult)
    g_m_adapt = jnp.float32(0.40 * mod.g_m_adapt_mult)
    g_ee_lat = jnp.float32(mod.g_ee_lat_mult)
    g_ff_l4 = jnp.float32(mod.g_ff_l4_mult)
    vip_add = jnp.float32(mod.vip_drive_add)
    d2_gate = jnp.float32(mod.g_da_d2_gate_mult)

    k_ee = jnp.float32(0.16) * g_ee_lat
    k_epv = jnp.float32(0.26)
    k_esst = jnp.float32(0.14)
    k_pve = jnp.float32(0.42)
    k_sste = jnp.float32(0.12)
    k_vipsst = jnp.float32(0.10)

    init_carry = (
        jnp.full((n_e,), -64.0, dtype=jnp.float32),
        jnp.full((n_pv,), -64.0, dtype=jnp.float32),
        jnp.full((n_sst,), -64.0, dtype=jnp.float32),
        jnp.full((n_vip,), -64.0, dtype=jnp.float32),
        jnp.zeros((n_e,), dtype=jnp.float32),
        jnp.float32(0.15),  # s_ampa
        jnp.float32(0.35),  # s_nmda (warm start near active cortical state)
        jnp.float32(0.20),  # s_gabaa
        jnp.float32(0.10),  # s_gabab
        jnp.float32(0.05),  # s_vip
        init_tcre_state(),
        seed_key,
    )

    def _step(carry, _):
        v_e, v_pv, v_sst, v_vip, w_m, s_a, s_n, s_ga, s_gb, s_vip, tcre_st, key = carry
        key, k1, k2, k3, k4 = jax.random.split(key, 5)

        noise_e = jax.random.normal(k1, (n_e,), dtype=jnp.float32) * 4.8
        noise_pv = jax.random.normal(k2, (n_pv,), dtype=jnp.float32) * 3.8
        noise_sst = jax.random.normal(k3, (n_sst,), dtype=jnp.float32) * 3.2
        noise_vip = jax.random.normal(k4, (n_vip,), dtype=jnp.float32) * 3.0

        # Bidirectional TC-RE loop driven by mean cortical excitatory synaptic state
        tcre_n, tcre_obs = step_tcre_oscillator(tcre_st, jnp.clip(s_a, 0.0, 1.5), cfg.dt_ms, v2_cfg.tcre, mod)
        i_tc = tcre_obs["i_tc_to_ctx"]

        mg_e = 1.0 / (1.0 + 0.25 * jnp.exp(-0.062 * v_e))
        mg_pv = 1.0 / (1.0 + 0.25 * jnp.exp(-0.062 * v_pv))

        i_ampa_e = (k_ee * s_a) * (0.0 - v_e)
        i_nmda_e = (k_ee * jnp.float32(v2_cfg.k_nmda_ee) * g_nmda_e * s_n * mg_e) * (0.0 - v_e)
        i_gabaa_e = (k_pve * g_gabaa * s_ga) * (-75.0 - v_e)
        i_gabab_e = (k_sste * s_gb) * (-90.0 - v_e)
        i_ff_e = jnp.float32(v2_cfg.tonic_e_drive) * g_ff_l4 * d2_gate + i_tc

        # Conserved axial current proxy (nA)
        i_ax_mean = jnp.mean(i_ampa_e + i_nmda_e - 0.85 * (i_gabaa_e + i_gabab_e)) * cfg.i_axial_scale_nA * 0.02

        v_e_inf = -65.0 + i_ff_e + 0.55 * (i_ampa_e + i_nmda_e + i_gabaa_e + i_gabab_e) - 0.65 * w_m + noise_e
        i_pv_exc = k_epv * (s_a + jnp.float32(v2_cfg.k_nmda_epv) * g_nmda_pv * s_n * mg_pv) * (0.0 - v_pv)
        v_pv_inf = -65.0 + jnp.float32(v2_cfg.tonic_pv_drive) + 0.45 * i_pv_exc + noise_pv
        v_sst_inf = -65.0 + 11.2 + 0.25 * ((k_esst * s_a) * (0.0 - v_sst) + (k_vipsst * s_vip) * (-75.0 - v_sst)) + noise_sst
        v_vip_inf = -65.0 + 10.5 + 8.0 * vip_add + noise_vip

        v_e_n = v_e_inf + (v_e - v_e_inf) * dec_v_e
        v_pv_n = v_pv_inf + (v_pv - v_pv_inf) * dec_v_pv
        v_sst_n = v_sst_inf + (v_sst - v_sst_inf) * dec_v_sst
        v_vip_n = v_vip_inf + (v_vip - v_vip_inf) * dec_v_vip

        sp_e = (v_e_n >= -52.0).astype(jnp.float32)
        sp_pv = (v_pv_n >= -52.0).astype(jnp.float32)
        sp_sst = (v_sst_n >= -52.0).astype(jnp.float32)
        sp_vip = (v_vip_n >= -52.0).astype(jnp.float32)

        v_e_n = jnp.where(sp_e > 0.5, -70.0, v_e_n)
        v_pv_n = jnp.where(sp_pv > 0.5, -70.0, v_pv_n)
        v_sst_n = jnp.where(sp_sst > 0.5, -70.0, v_sst_n)
        v_vip_n = jnp.where(sp_vip > 0.5, -70.0, v_vip_n)

        w_m_n = w_m * dec_m + g_m_adapt * sp_e
        re_m = jnp.mean(sp_e)
        rpv_m = jnp.mean(sp_pv)
        rsst_m = jnp.mean(sp_sst)
        rvip_m = jnp.mean(sp_vip)

        s_a_n = jnp.clip(s_a * dec_ampa + re_m * 4.5, 0.0, 2.5)
        s_n_n = jnp.clip(s_n * dec_nmda + re_m * 1.4, 0.0, 2.5)
        s_ga_n = jnp.clip(s_ga * dec_gabaa + rpv_m * 3.8, 0.0, 2.5)
        s_gb_n = jnp.clip(s_gb * dec_gabab + rsst_m * 1.8, 0.0, 2.0)
        s_vip_n = jnp.clip(s_vip * dec_gabaa + rvip_m * 2.2, 0.0, 2.0)

        out = (re_m, rpv_m, rsst_m, rvip_m, i_ax_mean, tcre_obs["tc_rate_hz"])
        return (v_e_n, v_pv_n, v_sst_n, v_vip_n, w_m_n, s_a_n, s_n_n, s_ga_n, s_gb_n, s_vip_n, tcre_n, key), out

    _, (sp_e_t, sp_pv_t, sp_sst_t, sp_vip_t, i_ax_t, tc_hz_t) = jax.lax.scan(_step, init_carry, None, length=n_steps)
    return {
        "sp_e_t": sp_e_t,
        "sp_pv_t": sp_pv_t,
        "sp_sst_t": sp_sst_t,
        "sp_vip_t": sp_vip_t,
        "i_axial_nA_t": i_ax_t,
        "tc_rate_hz_t": tc_hz_t,
    }


def _mean_field_observables(theta: jax.Array, mod_vec: tuple[float, float, float, float]) -> jax.Array:
    """Smooth differentiable steady-state E/PV/SST/LFP/EEG/MEG proxy for exact jacfwd FIM.

    theta = [i_ext_scale, g_pv_scale, g_sst_scale, g_nmda_scale]
    mod_vec = (g_gabaa_mult, g_nmda_pv_mult, g_nmda_e_mult, g_ff_mult)
    """
    i_ext, g_pv, g_sst, g_nmda = theta[0], theta[1], theta[2], theta[3]
    m_ga, m_npv, m_ne, m_ff = mod_vec

    # Fixed 8-step damped relaxation (fully differentiable via jax.jacfwd)
    fd = _jax_float_dtype()
    r_e = jnp.asarray(0.35, dtype=fd)
    r_pv = jnp.asarray(0.35, dtype=fd)
    r_sst = jnp.asarray(0.25, dtype=fd)
    for _ in range(8):
        e_in = 1.8 * i_ext * m_ff + 0.9 * g_nmda * m_ne * r_e - 1.15 * g_pv * m_ga * r_pv - 0.55 * g_sst * r_sst
        pv_in = 0.7 * i_ext + 1.35 * g_nmda * m_npv * r_e
        sst_in = 0.5 * i_ext + 0.85 * r_e - 0.25 * (m_ff - 1.0)
        r_e = 0.5 * r_e + 0.5 * jax.nn.sigmoid(e_in)
        r_pv = 0.5 * r_pv + 0.5 * jax.nn.sigmoid(pv_in)
        r_sst = 0.5 * r_sst + 0.5 * jax.nn.sigmoid(sst_in)

    # Distinct modal projections: MEG sees tangential superficial E-SST dipole; EEG sees net radial E-PV-SST;
    # LFP sees local dipolar sink-source balance; SPK sees cell-type rates directly.
    meg_amp = 1.0 * r_e - 0.45 * g_sst * r_sst
    eeg_amp = 1.2 * r_e - 0.35 * g_pv * m_ga * r_pv - 0.25 * g_sst * r_sst
    lfp_amp = 1.5 * r_e + 0.40 * g_nmda * m_ne * r_e - 0.65 * g_pv * m_ga * r_pv
    return jnp.array([meg_amp, eeg_amp, lfp_amp, r_e, r_pv, r_sst], dtype=fd)


def compute_pharmacological_fim_rank() -> dict[str, Any]:
    """Exact ``jax.jacfwd`` FIM rank comparison: single-condition vs multi-condition pharmacology."""
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        theta0 = jnp.array([1.0, 1.0, 1.0, 1.0], dtype=_jax_float_dtype())
        names = ["i_ext_scale", "g_pv_scale", "g_sst_scale", "g_nmda_scale"]

        conds = {
            "Baseline": (1.0, 1.0, 1.0, 1.0),
            "Propofol_High": (propofol_gabaa_modulation(5.0).g_gabaa_mult, 1.0, 1.0, 1.0),
            "Ketamine_Subanes": (
                1.0,
                ketamine_nmda_modulation(0.25).g_nmda_pv_mult,
                ketamine_nmda_modulation(0.25).g_nmda_e_mult,
                1.0,
            ),
            "ACh_High": (1.0, 1.0, 1.0, ach_modulation(0.8).g_ff_l4_mult),
        }

        def _summarize(jac: np.ndarray, sigma: float = 0.01) -> dict[str, Any]:
            fim = (jac.T @ jac) / (sigma**2)
            sv = np.linalg.svd(fim, compute_uv=False)
            rank = int(np.sum(sv > 1e-3 * max(1e-30, float(sv[0]))))
            cov = np.linalg.pinv(fim + 1e-9 * np.eye(4))
            crlb_sd = np.sqrt(np.maximum(0.0, np.diag(cov)))
            log_det = float(np.sum(np.log(np.maximum(1e-30, sv))))
            cond_num = float(sv[0] / max(1e-30, sv[-1]))
            return {
                "effective_rank": rank,
                "max_possible_rank": 4,
                "singular_values": [float(x) for x in sv],
                "condition_number": cond_num,
                "log_det_fim": log_det,
                "crlb_sd": {names[i]: float(crlb_sd[i]) for i in range(4)},
            }

        j_base = np.asarray(jax.jacfwd(lambda th: _mean_field_observables(th, conds["Baseline"]))(theta0))
        j_multi = np.concatenate(
            [np.asarray(jax.jacfwd(lambda th, mv=mv: _mean_field_observables(th, mv))(theta0)) for mv in conds.values()],
            axis=0,
        )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
    # Index 0,1 = MEG, EEG; index 0..5 = MEG, EEG, LFP, r_E, r_PV, r_SST
    j_base_meg_eeg = j_base[[0, 1], :]
    multi_meg_eeg_rows = [0, 1, 6, 7, 12, 13, 18, 19]
    j_multi_meg_eeg = j_multi[multi_meg_eeg_rows, :]

    r1 = _summarize(j_base_meg_eeg)
    r2 = _summarize(j_multi_meg_eeg)
    r3 = _summarize(j_multi)
    return {
        "SingleCondition_Baseline_MEG_EEG": r1,
        "MultiCondition_Pharm_MEG_EEG": r2,
        "MultiCondition_Pharm_4Modality": r3,
        "rank_lifted_by_pharmacology": bool(r2["effective_rank"] > r1["effective_rank"]),
        "rank_lifted_by_4modality": bool(r3["effective_rank"] >= r2["effective_rank"]),
    }


@functools.lru_cache(maxsize=64)
def _get_compiled_city_v2_batch_sim(
    v2_cfg_key: Any,
    mod_key: tuple[bytes, ...],
    scale_n_bits: bytes,
    use_x64: bool,
    backend: str,
):
    """Return a cached ``jax.jit(jax.vmap(...))`` callable for ``_simulate_v2_single_seed``.

    Keys on every field of ``IntegratedCityV2Config`` (including nested ``col``
    and ``tcre`` configs), every numeric field of ``ReceptorModulation``
    (excluding metadata ``label``), ``scale_n``, ``jax_enable_x64``, and backend
    so repeat calls avoid recompiling while preserving exact XLA constant folding.
    """
    _ = (use_x64, backend)
    v2_cfg = _thaw_static_value(v2_cfg_key)
    mod = _mod_from_numeric_key(mod_key)
    scale_n = _unfloat_key_bits(scale_n_bits)
    return jax.jit(jax.vmap(lambda k: _simulate_v2_single_seed(k, v2_cfg, mod, scale_n)))


def _tc_rate_hz_mean(tc_rate_hz_t: np.ndarray, col: IntegratedColumnConfig) -> float:
    w0 = int(round(col.warmup_ms / col.dt_ms))
    return float(np.mean(tc_rate_hz_t[:, w0:]))


def run_integrated_city_v2_benchmark(seeds: list[int] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = list(seeds) if seeds is not None else list(INTEGRATED_CITY_V2_DEV_8)
    validate_city_v2_seeds(seeds)
    v2_cfg = IntegratedCityV2Config()
    aug = AugmentationConfig()

    panel = [
        ReceptorModulation.identity(label="Baseline"),
        propofol_gabaa_modulation(1.5, label="Propofol_Low_1p5"),
        propofol_gabaa_modulation(5.0, label="Propofol_High_5p0"),
        ketamine_nmda_modulation(0.25, label="Ketamine_Subanes_0p25"),
        ketamine_nmda_modulation(2.5, label="Ketamine_Anes_2p5"),
        ach_modulation(0.8, label="ACh_High_0p8"),
        da_modulation(0.5, label="DA_Optimal_D1_0p5"),
        ketamine_nmda_modulation(0.25).compose(propofol_gabaa_modulation(1.5), label="Ket0p25+Prop1p5"),
    ]

    v2_cfg_key = _freeze_static_value(v2_cfg)
    scale_n_bits = _float_key_bits(1.0)
    use_x64 = bool(jax.config.jax_enable_x64)
    backend = str(jax.default_backend())

    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds], axis=0)
    conditions: dict[str, Any] = {}
    base_e = None
    for mod in panel:
        jit_fn = _get_compiled_city_v2_batch_sim(
            v2_cfg_key, _mod_numeric_key(mod), scale_n_bits, use_x64, backend
        )
        raw = jit_fn(keys)
        batch = {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}
        obs = compute_four_modality_observables(batch, v2_cfg.col, aug, scale_n=1.0)
        obs["tc_rate_hz_mean"] = _tc_rate_hz_mean(batch["tc_rate_hz_t"], v2_cfg.col)
        obs["modulation"] = mod.to_dict()
        if mod.label == "Baseline":
            base_e = float(obs["spk"]["rate_e_hz_mean"])
        obs["delta_rate_e_hz_vs_baseline"] = float(obs["spk"]["rate_e_hz_mean"] - (base_e or 0.0))
        conditions[mod.label] = obs

    radial = verify_radial_meg_nullity_and_eeg_sensitivity()
    pk_open = verify_pk_mass_conservation()
    pk_closed = make_closed_pk_mass_balance_check()
    fim = compute_pharmacological_fim_rank()

    prop_de = conditions["Propofol_High_5p0"]["delta_rate_e_hz_vs_baseline"]
    ket_sub_de = conditions["Ketamine_Subanes_0p25"]["delta_rate_e_hz_vs_baseline"]
    ket_anes_de = conditions["Ketamine_Anes_2p5"]["delta_rate_e_hz_vs_baseline"]
    kirchhoff_ok = all(c["lfp"]["kirchhoff_max_abs_net_nA"] < 1e-12 for c in conditions.values())

    return {
        "schema": "jaxfne_integrated_city_v2_pharm_tcre_fim",
        "integrated_city_v2_dev_seeds_8": seeds,
        "integrated_city_v2_locked_seeds_8": list(INTEGRATED_CITY_V2_LOCKED_8),
        "empirical_omission_data_accessed": False,
        "elapsed_s": float(time.perf_counter() - t0),
        "invariants": {
            "radial_meg_vs_eeg": radial,
            "pk_open_mass_balance": pk_open,
            "pk_closed_mass_balance": pk_closed,
            "kirchhoff_all_pass": bool(kirchhoff_ok),
            "all_physics_pass": bool(radial["passed"] and pk_open["passed"] and pk_closed["passed"] and kirchhoff_ok),
        },
        "qualitative_checks": {
            "propofol_high_suppresses_e": bool(prop_de < 0.0),
            "propofol_high_delta_e_hz": float(prop_de),
            "ketamine_subanes_disinhibits_vs_anes": bool(ket_sub_de > ket_anes_de),
            "ketamine_subanes_delta_e_hz": float(ket_sub_de),
            "ketamine_anes_delta_e_hz": float(ket_anes_de),
        },
        "fim_rank_analysis": fim,
        "conditions": conditions,
    }
