"""Contest 3B: Extended Multi-Receptor Laminar Pharmacology & Ketamine Inverted-U v2.

Enforces 8 frozen noncompensatory gates across 4 modalities (SPK + LFP/CSD + EEG + MEG)
and 11 receptor constructors atop ``jaxfne>=0.5.20`` (originated on 0.5.19):
  1. physics_and_pk: Kirchhoff < 1e-12, Sarvas radial MEG null < 1e-15, Parseval < 1e-4,
     PK mass balance < 1e-13, all 11 receptor constructors exact zero-dose == 0.0.
  2. calm_baseline: 4.0 <= E_base <= 18.0 Hz and PV_base >= 8.0 Hz.
  3. propofol_suppression: delta_E_prop <= -2.0 Hz.
  4. ketamine_inverted_u_rate: delta_E_ket_sub > +0.5 Hz AND delta_E_ket_sub > delta_E_ket_anes + 0.5 Hz.
  5. ketamine_inverted_u_gamma: LFP_gamma_ket_sub > LFP_gamma_ket_anes.
  6. ach_enhancement: delta_E_ach > +0.5 Hz.
  7. serotonin_bidirectional: delta_E_5ht2a > +0.5 Hz AND delta_E_5ht1a < -0.5 Hz.
  8. multi_receptor_panel: DA_opt_nmda > DA_excess_nmda, NE_opt_net_gain > NE_excess_net_gain,
     delta_E_gabab < -0.5 Hz, delta_E_ampakine > +0.5 Hz.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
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
    _thaw_static_value,
    _unfloat_key_bits,
    compute_four_modality_observables,
    verify_radial_meg_nullity_and_eeg_sensitivity,
)
from jomission.integrated.receptors_v2 import (
    ALL_RECEPTOR_CONSTRUCTORS_V2,
    ExtendedReceptorModulation,
    ach_v2,
    ampakine_modulation,
    da_v2,
    gabab_baclofen_modulation,
    ketamine_v2,
    norepinephrine_ne_modulation,
    propofol_v2,
    serotonin_5ht1a_modulation,
    serotonin_5ht2a_modulation,
    simulate_pkpd_bolus_infusion_trajectory,
)
from jomission.integrated.thalamocortical import (
    ThalamocorticalConfig,
    init_tcre_state,
    step_tcre_oscillator,
)

CONTEST3B_PUBLIC_SEEDS: list[int] = [10201, 10202]
CONTEST3B_MIN_SEED: int = 10000
CONTEST3B_HIDDEN_LO: int = 10210
CONTEST3B_HIDDEN_HI: int = 10299

FROZEN_GATES_V2: dict[str, str] = {
    "physics_and_pk": (
        "Kirchhoff < 1e-12, Sarvas radial MEG null < 1e-15, Parseval < 1e-4, "
        "PK mass balance < 1e-13, all 11 receptor constructors exact zero-dose == 0.0"
    ),
    "calm_baseline": "4.0 <= E_base <= 18.0 Hz and PV_base >= 8.0 Hz",
    "propofol_suppression": "delta_E_prop <= -2.0 Hz",
    "ketamine_inverted_u_rate": "delta_E_ket_sub > +0.5 Hz and delta_E_ket_sub > delta_E_ket_anes + 0.5 Hz",
    "ketamine_inverted_u_gamma": "LFP_gamma_ket_sub > LFP_gamma_ket_anes",
    "ach_enhancement": "delta_E_ach > +0.5 Hz",
    "serotonin_bidirectional": "delta_E_5ht2a > +0.5 Hz and delta_E_5ht1a < -0.5 Hz",
    "multi_receptor_panel": (
        "DA_opt_nmda > DA_excess_nmda, NE_opt_net_gain > NE_excess_net_gain, "
        "delta_E_gabab < -0.5 Hz, delta_E_ampakine > +0.5 Hz"
    ),
}


def validate_c3b_seeds(seeds: list[int]) -> None:
    if not seeds:
        raise RuntimeError("Contest 3B: seeds must be non-empty")
    for s in seeds:
        sv = int(s)
        if sv < CONTEST3B_MIN_SEED:
            raise RuntimeError(f"Contest 3B: seed {sv} forbidden (< {CONTEST3B_MIN_SEED})")


def derive_c3b_hidden_seeds(
    ledger_entries: list[dict[str, Any]],
    *,
    n_hidden: int = 7,
    lo: int = CONTEST3B_HIDDEN_LO,
    hi: int = CONTEST3B_HIDDEN_HI,
) -> list[int]:
    if lo < CONTEST3B_MIN_SEED:
        raise RuntimeError(f"Contest 3B: hidden seed lower bound {lo} < {CONTEST3B_MIN_SEED}")
    payload = json.dumps(ledger_entries, separators=(",", ":"), sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    span = hi - lo + 1
    out: list[int] = []
    counter = 0
    while len(out) < int(n_hidden):
        h = hashlib.sha256(digest + counter.to_bytes(4, "big")).digest()
        val = lo + (int.from_bytes(h[:4], "big") % span)
        counter += 1
        if val not in out and val >= CONTEST3B_MIN_SEED:
            out.append(val)
    return out


def score_pharm_v2_genome_bytes(genome: dict[str, Any]) -> tuple[int, int]:
    stripped = {k: v for k, v in genome.items() if k not in ("name", "notes", "parent", "author")}
    n_bytes = len(json.dumps(stripped, separators=(",", ":"), sort_keys=True).encode("utf-8"))

    def _cnt(obj: Any) -> int:
        if isinstance(obj, bool):
            return 0
        if isinstance(obj, (int, float)):
            return 1
        if isinstance(obj, dict):
            return sum(_cnt(v) for v in obj.values())
        return 0

    return n_bytes, _cnt(stripped)


@dataclass(frozen=True)
class PharmContestV2Candidate:
    name: str
    parent: str
    notes: str
    genome: dict[str, Any]


_GENOME_DEFAULTS: tuple[tuple[str, float], ...] = (
    ("g_tc_ctx", 0.35),
    ("w_pve", 0.42),
    ("k_nmda_epv", 2.40),
    ("k_nmda_ee", 0.75),
    ("tonic_e", 13.8),
    ("tonic_pv", 7.2),
    ("k_epv", 0.26),
    ("g_apical_e", 1.0),
    ("g_girk_scale", 0.25),
    ("g_hcn_base", 0.08),
    ("pv_sat", 0.0),
)


def _genome_param_key(genome: dict[str, Any]) -> tuple[bytes, ...]:
    return tuple(
        _float_key_bits(float(genome.get(name, default)))
        for name, default in _GENOME_DEFAULTS
    )


def _simulate_pharm_v2_genome_single(
    key: jax.Array,
    genome: dict[str, Any],
    mod: ExtendedReceptorModulation,
    col_cfg: IntegratedColumnConfig,
) -> dict[str, jax.Array]:
    n_e, n_pv, n_sst, n_vip = col_cfg.n_e, col_cfg.n_pv, col_cfg.n_sst, col_cfg.n_vip
    n_steps = int(round(col_cfg.duration_ms / col_cfg.dt_ms))
    tcre_cfg = ThalamocorticalConfig(g_tc_ctx=float(genome.get("g_tc_ctx", 0.35)), g_ctx_tc=0.15)
    base_mod = mod.to_base()

    w_pve = jnp.float32(genome.get("w_pve", 0.42))
    k_nmda_epv = jnp.float32(genome.get("k_nmda_epv", 2.40))
    k_nmda_ee = jnp.float32(genome.get("k_nmda_ee", 0.75))
    tonic_e = jnp.float32(genome.get("tonic_e", 13.8))
    tonic_pv = jnp.float32(genome.get("tonic_pv", 7.2))
    k_epv = jnp.float32(genome.get("k_epv", 0.26))
    g_apical_e = jnp.float32(genome.get("g_apical_e", 1.0))
    g_girk_scale = jnp.float32(genome.get("g_girk_scale", 0.25))
    g_hcn_base = jnp.float32(genome.get("g_hcn_base", 0.08))
    pv_sat = jnp.float32(genome.get("pv_sat", 0.0))

    dec_ampa_e = jnp.float32(np.exp(-col_cfg.dt_ms / max(0.5, col_cfg.tau_ampa_ms * mod.tau_ampa_mult)))
    dec_ampa = jnp.float32(np.exp(-col_cfg.dt_ms / col_cfg.tau_ampa_ms))
    dec_nmda = jnp.float32(np.exp(-col_cfg.dt_ms / col_cfg.tau_nmda_ms))
    dec_gabaa = jnp.float32(np.exp(-col_cfg.dt_ms / max(0.5, col_cfg.tau_gabaa_ms * mod.tau_gabaa_mult)))
    dec_gabab = jnp.float32(np.exp(-col_cfg.dt_ms / max(1.0, col_cfg.tau_gabab_ms * mod.tau_gabab_mult)))
    dec_m = jnp.float32(np.exp(-col_cfg.dt_ms / col_cfg.tau_m_ms))
    dec_v_e = jnp.float32(np.exp(-col_cfg.dt_ms / 20.0))
    dec_v_pv = jnp.float32(np.exp(-col_cfg.dt_ms / 10.0))
    dec_v_sst = jnp.float32(np.exp(-col_cfg.dt_ms / 20.0))
    dec_v_vip = jnp.float32(np.exp(-col_cfg.dt_ms / 15.0))

    g_ampa = jnp.float32(mod.g_ampa_mult)
    g_gabaa = jnp.float32(mod.g_gabaa_mult * mod.g_da_d1_gabaa_mult)
    g_gabab = jnp.float32(mod.g_gabab_mult)
    g_nmda_e = jnp.float32(mod.g_nmda_e_mult * mod.g_da_d1_nmda_mult)
    g_nmda_pv = jnp.float32(mod.g_nmda_pv_mult)
    g_m_adapt = jnp.float32(0.40 * mod.g_m_adapt_mult)
    g_ee_lat = jnp.float32(mod.g_ee_lat_mult * mod.cb1_pre_inh_mult)
    g_ff_l4 = jnp.float32(mod.g_ff_l4_mult * mod.ne_snr_gain_mult)
    ne_noise = jnp.float32(mod.ne_stress_noise_mult)
    apical_gain = jnp.float32(mod.g_apical_gain_mult)
    apical_depol = jnp.float32(mod.apical_depol_add)
    g_girk = jnp.float32(g_girk_scale * mod.g_girk_add)
    g_hcn = jnp.float32(g_hcn_base * mod.g_hcn_mult)
    vip_add = jnp.float32(mod.vip_drive_add)
    d2_gate = jnp.float32(mod.g_da_d2_gate_mult)

    init = (
        jnp.full((n_e,), -64.0, dtype=jnp.float32),
        jnp.full((n_pv,), -64.0, dtype=jnp.float32),
        jnp.full((n_sst,), -64.0, dtype=jnp.float32),
        jnp.full((n_vip,), -64.0, dtype=jnp.float32),
        jnp.zeros((n_e,), dtype=jnp.float32),
        jnp.float32(0.18),
        jnp.float32(0.18),
        jnp.float32(0.45),
        jnp.float32(0.22),
        jnp.float32(0.10),
        jnp.float32(0.05),
        init_tcre_state(),
        key,
    )

    def _step(carry, _):
        v_e, v_pv, v_sst, v_vip, w_m, s_a, s_a_e, s_n, s_ga, s_gb, s_vip, tcre_st, k = carry
        k, k1, k2, k3, k4 = jax.random.split(k, 5)
        n_e_z = jax.random.normal(k1, (n_e,), dtype=jnp.float32) * (4.5 * ne_noise)
        n_pv_z = jax.random.normal(k2, (n_pv,), dtype=jnp.float32) * 3.5
        n_sst_z = jax.random.normal(k3, (n_sst,), dtype=jnp.float32) * 3.0
        n_vip_z = jax.random.normal(k4, (n_vip,), dtype=jnp.float32) * 2.8

        tcre_n, tcre_obs = step_tcre_oscillator(tcre_st, jnp.clip(s_a, 0.0, 1.5), col_cfg.dt_ms, tcre_cfg, base_mod)
        i_tc = tcre_obs["i_tc_to_ctx"]

        mg_e = 1.0 / (1.0 + 0.25 * jnp.exp(-0.062 * v_e))
        mg_pv = 1.0 / (1.0 + 0.25 * jnp.exp(-0.062 * v_pv))

        i_ampa_e = (0.16 * g_ampa * g_ee_lat * s_a_e) * (0.0 - v_e)
        # Pyramidal dendritic/recurrent NMDA drive scaled by apical 5-HT2A gain
        i_nmda_e = (0.16 * g_ee_lat * k_nmda_ee * g_nmda_e * g_apical_e * apical_gain * s_n * mg_e) * (0.0 - v_e)
        i_gabaa_e = (w_pve * g_gabaa * s_ga) * (-75.0 - v_e)
        i_gabab_e = (0.12 * g_gabab * s_gb) * (-90.0 - v_e)
        i_girk_e = g_girk * (-90.0 - v_e)
        i_hcn_e = g_hcn * (-40.0 - v_e)
        i_apical_depol = g_apical_e * apical_depol
        # Feedforward L4/TC AMPA drive scales with AMPAkine PAM (exact identity at g_ampa == 1.0)
        i_ff_e = tonic_e * g_ff_l4 * d2_gate * (1.0 + 0.35 * (g_ampa - 1.0)) + i_tc * g_ampa

        i_ax = jnp.mean(i_ampa_e + i_nmda_e + i_apical_depol - 0.85 * (i_gabaa_e + i_gabab_e + i_girk_e)) * col_cfg.i_axial_scale_nA * 0.02

        v_e_inf = (
            -65.0
            + i_ff_e
            + i_apical_depol
            + 0.55 * (i_ampa_e + i_nmda_e + i_gabaa_e + i_gabab_e + i_girk_e + i_hcn_e)
            - 0.65 * w_m
            + n_e_z
        )
        raw_pv_nmda = k_nmda_epv * g_nmda_pv * s_n * mg_pv
        # Optional saturating PV NMDA term (pv_sat > 0) so subanesthetic Ketamine disinhibits steeply
        # while anesthetic Ketamine hits pyramidal NMDA turnover instead of continuing to drop PV.
        eff_pv_nmda = jnp.where(
            pv_sat > 0.0,
            raw_pv_nmda / (1.0 + pv_sat * raw_pv_nmda),
            raw_pv_nmda,
        )
        i_pv_exc = k_epv * (s_a + eff_pv_nmda) * (0.0 - v_pv)
        v_pv_inf = -65.0 + tonic_pv + 0.55 * i_pv_exc + n_pv_z
        v_sst_inf = -65.0 + 11.2 + 0.25 * ((0.14 * g_ampa * s_a) * (0.0 - v_sst) + (0.10 * s_vip) * (-75.0 - v_sst)) + n_sst_z
        v_vip_inf = -65.0 + 10.5 + 8.0 * vip_add + n_vip_z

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
        re_m, rpv_m, rsst_m, rvip_m = jnp.mean(sp_e), jnp.mean(sp_pv), jnp.mean(sp_sst), jnp.mean(sp_vip)

        s_a_n = jnp.clip(s_a * dec_ampa + re_m * 4.5, 0.0, 2.5)
        s_a_e_n = jnp.clip(s_a_e * dec_ampa_e + re_m * 4.5, 0.0, 2.5)
        s_n_n = jnp.clip(s_n * dec_nmda + re_m * 1.4, 0.0, 2.5)
        s_ga_n = jnp.clip(s_ga * dec_gabaa + rpv_m * 3.8, 0.0, 2.5)
        s_gb_n = jnp.clip(s_gb * dec_gabab + rsst_m * 1.8, 0.0, 2.0)
        s_vip_n = jnp.clip(s_vip * dec_gabaa + rvip_m * 2.2, 0.0, 2.0)
        return (v_e_n, v_pv_n, v_sst_n, v_vip_n, w_m_n, s_a_n, s_a_e_n, s_n_n, s_ga_n, s_gb_n, s_vip_n, tcre_n, k), (
            re_m,
            rpv_m,
            rsst_m,
            rvip_m,
            i_ax,
        )

    _, (sp_e_t, sp_pv_t, sp_sst_t, sp_vip_t, i_ax_t) = jax.lax.scan(_step, init, None, length=n_steps)
    return {
        "sp_e_t": sp_e_t,
        "sp_pv_t": sp_pv_t,
        "sp_sst_t": sp_sst_t,
        "sp_vip_t": sp_vip_t,
        "i_axial_nA_t": i_ax_t,
    }


@functools.lru_cache(maxsize=64)
def _get_compiled_pharm_v2_genome_sim(
    genome_key: tuple[bytes, ...],
    mod_key: Any,
    col_cfg_key: Any,
    use_x64: bool,
    backend: str,
):
    """Return a cached ``jax.jit(jax.vmap(...))`` callable for ``_simulate_pharm_v2_genome_single``."""
    _ = (use_x64, backend)
    genome = {
        name: _unfloat_key_bits(bits)
        for (name, _), bits in zip(_GENOME_DEFAULTS, genome_key, strict=True)
    }
    mod = _thaw_static_value(mod_key)
    col_cfg = _thaw_static_value(col_cfg_key)
    return jax.jit(jax.vmap(lambda k: _simulate_pharm_v2_genome_single(k, genome, mod, col_cfg)))


def _simulate_pharm_v2_genome(
    seeds: list[int],
    genome: dict[str, Any],
    mod: ExtendedReceptorModulation,
    col_cfg: IntegratedColumnConfig,
) -> dict[str, np.ndarray]:
    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds], axis=0)
    jit_fn = _get_compiled_pharm_v2_genome_sim(
        _genome_param_key(genome),
        _freeze_static_value(dataclasses.replace(mod, label="")),
        _freeze_static_value(col_cfg),
        bool(jax.config.jax_enable_x64),
        str(jax.default_backend()),
    )
    raw = jit_fn(keys)
    return {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}


def evaluate_pharm_v2_candidate(cand: PharmContestV2Candidate, seeds: list[int]) -> dict[str, Any]:
    validate_c3b_seeds(seeds)
    col_cfg = IntegratedColumnConfig(n_e=40, n_pv=10, n_sst=6, n_vip=4, dt_ms=1.0, duration_ms=900.0, warmup_ms=200.0)
    aug = AugmentationConfig()

    mods: dict[str, ExtendedReceptorModulation] = {
        "Baseline": ExtendedReceptorModulation.identity("Baseline"),
        "Propofol_High_5p0": propofol_v2(5.0, label="Propofol_High_5p0"),
        "Ketamine_Subanes_0p25": ketamine_v2(0.25, label="Ketamine_Subanes_0p25"),
        "Ketamine_Anes_2p5": ketamine_v2(2.5, label="Ketamine_Anes_2p5"),
        "ACh_High_0p8": ach_v2(0.8, label="ACh_High_0p8"),
        "Serotonin_5HT2A_1p0": serotonin_5ht2a_modulation(1.0, label="Serotonin_5HT2A_1p0"),
        "Serotonin_5HT1A_1p0": serotonin_5ht1a_modulation(1.0, label="Serotonin_5HT1A_1p0"),
        "GABAB_Baclofen_5p0": gabab_baclofen_modulation(5.0, label="GABAB_Baclofen_5p0"),
        "AMPAkine_2p5": ampakine_modulation(2.5, label="AMPAkine_2p5"),
    }

    res_map: dict[str, Any] = {}
    for mname, mod in mods.items():
        b = _simulate_pharm_v2_genome(seeds, cand.genome, mod, col_cfg)
        res_map[mname] = compute_four_modality_observables(b, col_cfg, aug, scale_n=1.0)

    e_base = res_map["Baseline"]["spk"]["rate_e_hz_mean"]
    pv_base = res_map["Baseline"]["spk"]["rate_pv_hz_mean"]
    de_prop = res_map["Propofol_High_5p0"]["spk"]["rate_e_hz_mean"] - e_base
    de_ket_sub = res_map["Ketamine_Subanes_0p25"]["spk"]["rate_e_hz_mean"] - e_base
    de_ket_anes = res_map["Ketamine_Anes_2p5"]["spk"]["rate_e_hz_mean"] - e_base
    de_ach = res_map["ACh_High_0p8"]["spk"]["rate_e_hz_mean"] - e_base
    de_5ht2a = res_map["Serotonin_5HT2A_1p0"]["spk"]["rate_e_hz_mean"] - e_base
    de_5ht1a = res_map["Serotonin_5HT1A_1p0"]["spk"]["rate_e_hz_mean"] - e_base
    de_gabab = res_map["GABAB_Baclofen_5p0"]["spk"]["rate_e_hz_mean"] - e_base
    de_ampakine = res_map["AMPAkine_2p5"]["spk"]["rate_e_hz_mean"] - e_base
    gam_base = res_map["Baseline"]["lfp"]["bands_V2"]["gamma"]
    gam_sub = res_map["Ketamine_Subanes_0p25"]["lfp"]["bands_V2"]["gamma"]
    gam_anes = res_map["Ketamine_Anes_2p5"]["lfp"]["bands_V2"]["gamma"]

    # DA and NE inverted-U panel checks
    da_opt_nmda = da_v2(0.5).g_da_d1_nmda_mult
    da_exc_nmda = da_v2(1.8).g_da_d1_nmda_mult
    ne_opt = norepinephrine_ne_modulation(0.5)
    ne_exc = norepinephrine_ne_modulation(2.0)
    ne_opt_net_gain = ne_opt.ne_snr_gain_mult / max(1e-6, ne_opt.ne_stress_noise_mult)
    ne_exc_net_gain = ne_exc.ne_snr_gain_mult / max(1e-6, ne_exc.ne_stress_noise_mult)

    # Physics & PK invariants
    kirch_max = max(r["lfp"]["kirchhoff_max_abs_net_nA"] for r in res_map.values())
    parseval_max = max(r["lfp"]["parseval_rel_err"] for r in res_map.values())
    zero_dose_deltas = {
        name: fn(0.0).max_abs_delta_from_identity()
        for name, fn in ALL_RECEPTOR_CONSTRUCTORS_V2.items()
    }
    zero_ok = len(zero_dose_deltas) == 11 and all(v == 0.0 for v in zero_dose_deltas.values())
    radial = verify_radial_meg_nullity_and_eeg_sensitivity()
    pk_traj = simulate_pkpd_bolus_infusion_trajectory(propofol_v2)

    gates = {
        "physics_and_pk": bool(
            kirch_max < 1e-12
            and parseval_max < 1e-4
            and radial["passed"]
            and pk_traj["passed"]
            and zero_ok
        ),
        "calm_baseline": bool(4.0 <= e_base <= 18.0 and pv_base >= 8.0),
        "propofol_suppression": bool(de_prop <= -2.0),
        "ketamine_inverted_u_rate": bool(de_ket_sub > 0.5 and de_ket_sub > de_ket_anes + 0.5),
        "ketamine_inverted_u_gamma": bool(gam_sub > gam_anes),
        "ach_enhancement": bool(de_ach > 0.5),
        "serotonin_bidirectional": bool(de_5ht2a > 0.5 and de_5ht1a < -0.5),
        "multi_receptor_panel": bool(
            da_opt_nmda > da_exc_nmda
            and ne_opt_net_gain > ne_exc_net_gain
            and de_gabab < -0.5
            and de_ampakine > 0.5
        ),
    }

    nb, nn = score_pharm_v2_genome_bytes(cand.genome)
    return {
        "name": cand.name,
        "parent": cand.parent,
        "notes": cand.notes,
        "genome": cand.genome,
        "structural_bytes": nb,
        "n_numeric_constants": nn,
        "baseline_e_hz": float(e_base),
        "baseline_pv_hz": float(pv_base),
        "delta_e_prop_hz": float(de_prop),
        "delta_e_ket_sub_hz": float(de_ket_sub),
        "delta_e_ket_anes_hz": float(de_ket_anes),
        "ket_inverted_u_gap_hz": float(de_ket_sub - de_ket_anes),
        "delta_e_ach_hz": float(de_ach),
        "delta_e_5ht2a_hz": float(de_5ht2a),
        "delta_e_5ht1a_hz": float(de_5ht1a),
        "delta_e_gabab_hz": float(de_gabab),
        "delta_e_ampakine_hz": float(de_ampakine),
        "lfp_gamma_base_V2": float(gam_base),
        "lfp_gamma_ket_sub_V2": float(gam_sub),
        "lfp_gamma_ket_anes_V2": float(gam_anes),
        "da_opt_nmda_mult": float(da_opt_nmda),
        "da_excess_nmda_mult": float(da_exc_nmda),
        "ne_opt_net_gain": float(ne_opt_net_gain),
        "ne_excess_net_gain": float(ne_exc_net_gain),
        "physics": {
            "kirchhoff_max_abs_net_nA": float(kirch_max),
            "parseval_max_rel_err": float(parseval_max),
            "sarvas_radial_meg_ratio": float(radial.get("radial_meg_ratio", radial.get("max_radial_meg_ratio", 0.0))),
            "sarvas_passed": bool(radial["passed"]),
            "pk_mass_balance_rel_err": float(pk_traj["relative_mass_balance_error"]),
            "pk_peak_c_effect": float(pk_traj["peak_c_effect"]),
            "pk_peak_time_s": float(pk_traj["peak_time_s"]),
            "zero_dose_all_11_exact_zero": bool(zero_ok),
            "zero_dose_deltas": zero_dose_deltas,
        },
        "gates": gates,
        "passed": bool(all(gates.values())),
    }
