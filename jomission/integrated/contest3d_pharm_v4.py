"""Contest 3D: True NE Inverted-U, Decoupled CB1 DSI & 14-Receptor Pharmacology v4.

Upgrades Contest 3C to ``receptors_v3`` (14 receptors, all exact zero-dose ``== 0.0``):
  1. ``norepinephrine_ne_v3``: true bell-shaped alpha2A PFC-SNR boost peaking at
     ``optimal_level = 0.45`` and falling toward ``1.0`` under high alpha1/beta stress.
  2. ``endocannabinoid_cb1_v3``: decoupled presynaptic DSI with ZERO double-suppression
     (``g_gabaa_mult == 1.0``; presynaptic inhibitory suppression purely on
     ``cb1_pre_inh_mult``, mild ``g_ee_lat_mult`` suppression ``0.08``).
  3. Diagnostic live readouts for 3 new drugs (``Benzodiazepine``, ``mGluR2/3``,
     ``M1_Agonist``) plus co-admin ``Ketamine_Subanes + mGluR2/3``.

Exact SAME 10 frozen noncompensatory gates as Contest 3C (Gate 1 checks all 14
receptor constructors for exact zero-dose ``== 0.0``).
Fresh seed firewall: public ``[10801, 10802]``, any seed ``< 10800`` raises
``RuntimeError``, and 7 hidden seeds in ``[10810..10899]`` are SHA-256 derived
from the frozen public ledger.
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
from jomission.integrated.receptors_v3 import (
    ExtendedReceptorModulation,
    ach_v2,
    ampakine_modulation,
    benzodiazepine_gabaa_v3,
    da_v2,
    endocannabinoid_cb1_v3,
    gabab_baclofen_modulation,
    hcn_ih_blocker_modulation,
    ketamine_v2,
    mglur23_agonist_v3,
    muscarinic_m1_agonist_v3,
    norepinephrine_ne_v3,
    propofol_v2,
    serotonin_5ht1a_modulation,
    serotonin_5ht2a_modulation,
    simulate_pkpd_bolus_infusion_trajectory,
    verify_all_14_zero_dose_identity,
)
from jomission.integrated.thalamocortical import (
    ThalamocorticalConfig,
    init_tcre_state,
    step_tcre_oscillator,
)

CONTEST3D_PUBLIC_SEEDS: list[int] = [10801, 10802]
CONTEST3D_MIN_SEED: int = 10800
CONTEST3D_HIDDEN_LO: int = 10810
CONTEST3D_HIDDEN_HI: int = 10899

FROZEN_GATES_V4: dict[str, str] = {
    "physics_and_pk": (
        "Kirchhoff < 1e-12, Sarvas radial MEG null < 1e-15, Parseval < 1e-4, "
        "PK bolus+infusion mass balance < 1e-13, all 14 receptor constructors exact zero-dose == 0.0"
    ),
    "calm_baseline": "4.0 <= E_base <= 18.0 Hz and PV_base >= 8.0 Hz",
    "propofol_suppression": "delta_E_prop <= -2.0 Hz",
    "ketamine_inverted_u_rate": "delta_E_ket_sub > +0.5 Hz and delta_E_ket_sub > delta_E_ket_anes + 0.5 Hz",
    "ketamine_inverted_u_gamma_strict": "LFP_gamma_ket_sub > LFP_gamma_base and LFP_gamma_ket_sub > LFP_gamma_ket_anes",
    "ach_enhancement": "delta_E_ach > +0.5 Hz",
    "serotonin_bidirectional_non_collapse": (
        "delta_E_5ht2a > +0.5 Hz and delta_E_5ht1a <= -0.5 Hz and E_5ht1a >= 0.5 Hz"
    ),
    "in_circuit_da_and_ne_inverted_u": (
        "live mean_i_nmda_e(DA_opt_0p5) > mean_i_nmda_e(DA_excess_1p8), "
        "E_ne_opt > E_ne_excess, and var_v_e(NE_excess) > var_v_e(NE_opt)"
    ),
    "extended_receptor_panel_live": (
        "live delta_E_gabab <= -0.5 Hz, delta_E_ampakine >= +0.5 Hz, "
        "delta_E_cb1 > +0.2 Hz, and |delta_E_hcn| >= 0.2 Hz"
    ),
    "coadmin_interactions_live": (
        "live E_ket_prop < E_ket_sub - 1.5 Hz (Ketamine_Subanes + Propofol), "
        "and E_5ht1a < E_5ht2a_1a < E_5ht2a (5-HT2A + 5-HT1A)"
    ),
}


def validate_c3d_seeds(seeds: list[int]) -> None:
    if not seeds:
        raise RuntimeError("Contest 3D: seeds must be non-empty")
    for s in seeds:
        sv = int(s)
        if sv < CONTEST3D_MIN_SEED:
            raise RuntimeError(f"Contest 3D: seed {sv} forbidden (< {CONTEST3D_MIN_SEED})")


def derive_c3d_hidden_seeds(
    ledger_entries: list[dict[str, Any]],
    *,
    n_hidden: int = 7,
    lo: int = CONTEST3D_HIDDEN_LO,
    hi: int = CONTEST3D_HIDDEN_HI,
) -> list[int]:
    if lo < CONTEST3D_MIN_SEED:
        raise RuntimeError(f"Contest 3D: hidden seed lower bound {lo} < {CONTEST3D_MIN_SEED}")
    payload = json.dumps(ledger_entries, separators=(",", ":"), sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    span = hi - lo + 1
    out: list[int] = []
    counter = 0
    while len(out) < int(n_hidden):
        h = hashlib.sha256(digest + counter.to_bytes(4, "big")).digest()
        val = lo + (int.from_bytes(h[:4], "big") % span)
        counter += 1
        if val not in out and val >= CONTEST3D_MIN_SEED:
            out.append(val)
    return out


def score_pharm_v4_genome_bytes(genome: dict[str, Any]) -> tuple[int, int]:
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
class PharmContestV4Candidate:
    name: str
    parent: str
    notes: str
    genome: dict[str, Any]


_GENOME_DEFAULTS: tuple[tuple[str, float], ...] = (
    ("g_tc_ctx", 0.35),
    ("w_pve", 1.38),
    ("k_nmda_epv", 4.50),
    ("k_nmda_ee", 3.50),
    ("tonic_e", 11.8),
    ("tonic_pv", 2.0),
    ("k_epv", 0.72),
    ("g_apical_e", 1.0),
    ("g_girk_scale", 0.14),
    ("g_hcn_base", 0.10),
    ("g_m_base", 0.40),
    ("pv_sat", 0.0),
)


def _genome_param_key(genome: dict[str, Any]) -> tuple[bytes, ...]:
    return tuple(
        _float_key_bits(float(genome.get(name, default)))
        for name, default in _GENOME_DEFAULTS
    )


def _simulate_pharm_v4_genome_single(
    key: jax.Array,
    genome: dict[str, Any],
    mod: ExtendedReceptorModulation,
    col_cfg: IntegratedColumnConfig,
) -> dict[str, jax.Array]:
    """Simulate a single seed for Contest 3D with decoupled CB1 DSI and NE v3."""
    n_e, n_pv, n_sst, n_vip = col_cfg.n_e, col_cfg.n_pv, col_cfg.n_sst, col_cfg.n_vip
    n_steps = int(round(col_cfg.duration_ms / col_cfg.dt_ms))
    tcre_cfg = ThalamocorticalConfig(g_tc_ctx=float(genome.get("g_tc_ctx", 0.35)), g_ctx_tc=0.15)
    base_mod = mod.to_base()

    w_pve = jnp.float32(genome.get("w_pve", 1.38))
    k_nmda_epv = jnp.float32(genome.get("k_nmda_epv", 4.50))
    k_nmda_ee = jnp.float32(genome.get("k_nmda_ee", 3.50))
    tonic_e = jnp.float32(genome.get("tonic_e", 11.8))
    tonic_pv = jnp.float32(genome.get("tonic_pv", 2.0))
    k_epv = jnp.float32(genome.get("k_epv", 0.72))
    g_apical_e = jnp.float32(genome.get("g_apical_e", 1.0))
    g_girk_scale = jnp.float32(genome.get("g_girk_scale", 0.14))
    g_hcn_base = jnp.float32(genome.get("g_hcn_base", 0.10))
    g_m_base = jnp.float32(genome.get("g_m_base", 0.40))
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
    # ZERO double-suppression: under endocannabinoid_cb1_v3, g_gabaa_mult == 1.0
    # and cb1_pre_inh_mult is applied exactly once.
    g_gabaa = jnp.float32(mod.g_gabaa_mult * mod.g_da_d1_gabaa_mult * mod.cb1_pre_inh_mult)
    g_gabab = jnp.float32(mod.g_gabab_mult)
    g_nmda_e = jnp.float32(mod.g_nmda_e_mult * mod.g_da_d1_nmda_mult)
    g_nmda_pv = jnp.float32(mod.g_nmda_pv_mult)
    g_m_adapt = jnp.float32(g_m_base * mod.g_m_adapt_mult)
    g_ee_lat = jnp.float32(mod.g_ee_lat_mult)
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
        i_nmda_e = (0.16 * g_ee_lat * k_nmda_ee * g_nmda_e * g_apical_e * apical_gain * s_n * mg_e) * (0.0 - v_e)
        i_gabaa_e = (w_pve * g_gabaa * s_ga) * (-75.0 - v_e)
        i_gabab_e = (0.12 * g_gabab * s_gb) * (-90.0 - v_e)
        i_girk_e = g_girk * (-90.0 - v_e)
        i_hcn_e = g_hcn * (-40.0 - v_e)
        i_apical_depol = g_apical_e * apical_depol
        i_ff_e = tonic_e * g_ff_l4 * d2_gate * (1.0 + 0.35 * (g_ampa - 1.0)) + i_tc * g_ampa

        i_ax = (
            jnp.mean(i_ampa_e + i_nmda_e + i_apical_depol - 0.85 * (i_gabaa_e + i_gabab_e + i_girk_e))
            * col_cfg.i_axial_scale_nA
            * 0.02
        )

        v_e_inf = (
            -65.0
            + i_ff_e
            + i_apical_depol
            + 0.55 * (i_ampa_e + i_nmda_e + i_gabaa_e + i_gabab_e + i_girk_e + i_hcn_e)
            - 0.65 * w_m
            + n_e_z
        )
        raw_pv_nmda = k_nmda_epv * g_nmda_pv * s_n * mg_pv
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
            jnp.mean(i_nmda_e),
            jnp.var(v_e_n),
        )

    _, (sp_e_t, sp_pv_t, sp_sst_t, sp_vip_t, i_ax_t, mean_i_nmda_e_t, var_v_e_t) = jax.lax.scan(
        _step, init, None, length=n_steps
    )
    return {
        "sp_e_t": sp_e_t,
        "sp_pv_t": sp_pv_t,
        "sp_sst_t": sp_sst_t,
        "sp_vip_t": sp_vip_t,
        "i_axial_nA_t": i_ax_t,
        "mean_i_nmda_e_t": mean_i_nmda_e_t,
        "var_v_e_t": var_v_e_t,
    }


@functools.lru_cache(maxsize=64)
def _get_compiled_pharm_v4_genome_sim(
    genome_key: tuple[bytes, ...],
    mod_key: Any,
    col_cfg_key: Any,
    use_x64: bool,
    backend: str,
):
    """Return a cached ``jax.jit(jax.vmap(...))`` callable for ``_simulate_pharm_v4_genome_single``."""
    _ = (use_x64, backend)
    genome = {
        name: _unfloat_key_bits(bits)
        for (name, _), bits in zip(_GENOME_DEFAULTS, genome_key, strict=True)
    }
    mod = _thaw_static_value(mod_key)
    col_cfg = _thaw_static_value(col_cfg_key)
    return jax.jit(jax.vmap(lambda k: _simulate_pharm_v4_genome_single(k, genome, mod, col_cfg)))


def _simulate_pharm_v4_genome(
    seeds: list[int],
    genome: dict[str, Any],
    mod: ExtendedReceptorModulation,
    col_cfg: IntegratedColumnConfig,
) -> dict[str, np.ndarray]:
    """Simulate laminar E/PV/SST/VIP column with decoupled CB1 DSI and NE v3."""
    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds], axis=0)
    jit_fn = _get_compiled_pharm_v4_genome_sim(
        _genome_param_key(genome),
        _freeze_static_value(dataclasses.replace(mod, label="")),
        _freeze_static_value(col_cfg),
        bool(jax.config.jax_enable_x64),
        str(jax.default_backend()),
    )
    raw = jit_fn(keys)
    return {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}


def evaluate_pharm_v4_candidate(cand: PharmContestV4Candidate, seeds: list[int]) -> dict[str, Any]:
    validate_c3d_seeds(seeds)
    col_cfg = IntegratedColumnConfig(n_e=40, n_pv=10, n_sst=6, n_vip=4, dt_ms=1.0, duration_ms=900.0, warmup_ms=200.0)
    aug = AugmentationConfig()
    warmup_idx = int(round(col_cfg.warmup_ms / col_cfg.dt_ms))

    mod_ket_sub = ketamine_v2(0.25, label="Ketamine_Subanes_0p25")
    mod_prop = propofol_v2(5.0, label="Propofol_High_5p0")
    mod_5ht2a = serotonin_5ht2a_modulation(1.0, label="Serotonin_5HT2A_1p0")
    mod_5ht1a = serotonin_5ht1a_modulation(1.0, label="Serotonin_5HT1A_1p0")
    mod_cb1 = endocannabinoid_cb1_v3(1.0, label="CB1_Agonist_1p0")
    if mod_cb1.g_gabaa_mult != 1.0:
        raise RuntimeError("CB1 v3 invariant violated: g_gabaa_mult must be 1.0")
    mod_benzo = benzodiazepine_gabaa_v3(2.0, label="Benzodiazepine_2p0")
    mod_mglur23 = mglur23_agonist_v3(2.0, label="mGluR23_Agonist_2p0")
    mod_m1 = muscarinic_m1_agonist_v3(2.0, label="M1_Agonist_2p0")

    mods: dict[str, ExtendedReceptorModulation] = {
        "Baseline": ExtendedReceptorModulation.identity("Baseline"),
        "Propofol_High_5p0": mod_prop,
        "Ketamine_Subanes_0p25": mod_ket_sub,
        "Ketamine_Anes_2p5": ketamine_v2(2.5, label="Ketamine_Anes_2p5"),
        "ACh_High_0p8": ach_v2(0.8, label="ACh_High_0p8"),
        "Serotonin_5HT2A_1p0": mod_5ht2a,
        "Serotonin_5HT1A_1p0": mod_5ht1a,
        "DA_Opt_0p5": da_v2(0.5, label="DA_Opt_0p5"),
        "DA_Excess_1p8": da_v2(1.8, label="DA_Excess_1p8"),
        "NE_Opt_0p5": norepinephrine_ne_v3(0.5, label="NE_Opt_0p5"),
        "NE_Excess_2p0": norepinephrine_ne_v3(2.0, label="NE_Excess_2p0"),
        "GABAB_Baclofen_5p0": gabab_baclofen_modulation(5.0, label="GABAB_Baclofen_5p0"),
        "AMPAkine_2p5": ampakine_modulation(2.5, label="AMPAkine_2p5"),
        "CB1_Agonist_1p0": mod_cb1,
        "HCN_Blocker_5p0": hcn_ih_blocker_modulation(5.0, label="HCN_Blocker_5p0"),
        "CoAdmin_KetSub_Prop": mod_ket_sub.compose(mod_prop, label="CoAdmin_KetSub_Prop"),
        "CoAdmin_5HT2A_5HT1A": mod_5ht2a.compose(mod_5ht1a, label="CoAdmin_5HT2A_5HT1A"),
        # Diagnostic live readouts for 3 new drugs + Ketamine+mGluR2/3 co-admin
        "Benzodiazepine_2p0": mod_benzo,
        "mGluR23_Agonist_2p0": mod_mglur23,
        "M1_Agonist_2p0": mod_m1,
        "CoAdmin_KetSub_mGluR23": mod_ket_sub.compose(mod_mglur23, label="CoAdmin_KetSub_mGluR23"),
    }

    res_map: dict[str, Any] = {}
    mean_i_nmda_map: dict[str, float] = {}
    var_v_e_map: dict[str, float] = {}
    for mname, mod in mods.items():
        b = _simulate_pharm_v4_genome(seeds, cand.genome, mod, col_cfg)
        res_map[mname] = compute_four_modality_observables(b, col_cfg, aug, scale_n=1.0)
        mean_i_nmda_map[mname] = float(np.mean(b["mean_i_nmda_e_t"][:, warmup_idx:]))
        var_v_e_map[mname] = float(np.mean(b["var_v_e_t"][:, warmup_idx:]))

    def _e(name: str) -> float:
        return float(res_map[name]["spk"]["rate_e_hz_mean"])

    e_base = _e("Baseline")
    pv_base = float(res_map["Baseline"]["spk"]["rate_pv_hz_mean"])
    de_prop = _e("Propofol_High_5p0") - e_base
    de_ket_sub = _e("Ketamine_Subanes_0p25") - e_base
    de_ket_anes = _e("Ketamine_Anes_2p5") - e_base
    de_ach = _e("ACh_High_0p8") - e_base
    de_5ht2a = _e("Serotonin_5HT2A_1p0") - e_base
    e_5ht2a = _e("Serotonin_5HT2A_1p0")
    e_5ht1a = _e("Serotonin_5HT1A_1p0")
    de_5ht1a = e_5ht1a - e_base
    de_gabab = _e("GABAB_Baclofen_5p0") - e_base
    de_ampakine = _e("AMPAkine_2p5") - e_base
    de_cb1 = _e("CB1_Agonist_1p0") - e_base
    de_hcn = _e("HCN_Blocker_5p0") - e_base

    e_ket_sub = _e("Ketamine_Subanes_0p25")
    e_ket_prop = _e("CoAdmin_KetSub_Prop")
    e_5ht2a_1a = _e("CoAdmin_5HT2A_5HT1A")

    e_ne_opt = _e("NE_Opt_0p5")
    e_ne_exc = _e("NE_Excess_2p0")
    var_v_e_ne_opt = var_v_e_map["NE_Opt_0p5"]
    var_v_e_ne_exc = var_v_e_map["NE_Excess_2p0"]
    i_nmda_da_opt = mean_i_nmda_map["DA_Opt_0p5"]
    i_nmda_da_exc = mean_i_nmda_map["DA_Excess_1p8"]

    gam_base = float(res_map["Baseline"]["lfp"]["bands_V2"]["gamma"])
    gam_sub = float(res_map["Ketamine_Subanes_0p25"]["lfp"]["bands_V2"]["gamma"])
    gam_anes = float(res_map["Ketamine_Anes_2p5"]["lfp"]["bands_V2"]["gamma"])

    # New drug diagnostic readouts
    e_benzo = _e("Benzodiazepine_2p0")
    e_mglur23 = _e("mGluR23_Agonist_2p0")
    e_m1 = _e("M1_Agonist_2p0")
    e_ket_mglur23 = _e("CoAdmin_KetSub_mGluR23")
    i_nmda_ket_sub = mean_i_nmda_map["Ketamine_Subanes_0p25"]
    i_nmda_ket_mglur23 = mean_i_nmda_map["CoAdmin_KetSub_mGluR23"]

    # Physics & PK invariants
    kirch_max = max(r["lfp"]["kirchhoff_max_abs_net_nA"] for r in res_map.values())
    parseval_max = max(r["lfp"]["parseval_rel_err"] for r in res_map.values())
    zero_info = verify_all_14_zero_dose_identity()
    zero_ok = bool(zero_info["all_exact_zero"])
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
        "ketamine_inverted_u_gamma_strict": bool(gam_sub > gam_base and gam_sub > gam_anes),
        "ach_enhancement": bool(de_ach > 0.5),
        "serotonin_bidirectional_non_collapse": bool(
            de_5ht2a > 0.5 and de_5ht1a <= -0.5 and e_5ht1a >= 0.5
        ),
        "in_circuit_da_and_ne_inverted_u": bool(
            i_nmda_da_opt > i_nmda_da_exc
            and e_ne_opt > e_ne_exc
            and var_v_e_ne_exc > var_v_e_ne_opt
        ),
        "extended_receptor_panel_live": bool(
            de_gabab <= -0.5
            and de_ampakine >= 0.5
            and de_cb1 > 0.2
            and abs(de_hcn) >= 0.2
        ),
        "coadmin_interactions_live": bool(
            e_ket_prop < e_ket_sub - 1.5
            and e_5ht1a < e_5ht2a_1a < e_5ht2a
        ),
    }

    nb, nn = score_pharm_v4_genome_bytes(cand.genome)
    per_condition_summary = {
        mname: {
            "e_hz": float(res_map[mname]["spk"]["rate_e_hz_mean"]),
            "pv_hz": float(res_map[mname]["spk"]["rate_pv_hz_mean"]),
            "mean_i_nmda_e": float(mean_i_nmda_map[mname]),
            "var_v_e": float(var_v_e_map[mname]),
            "lfp_gamma_V2": float(res_map[mname]["lfp"]["bands_V2"]["gamma"]),
            "eeg_gamma_V2": float(res_map[mname]["eeg"]["bands_V2"]["gamma"]),
            "meg_gamma_T2": float(res_map[mname]["meg"]["bands_T2"]["gamma"]),
        }
        for mname in mods
    }
    new_drug_diagnostics = {
        "benzodiazepine_e_hz": float(e_benzo),
        "delta_e_benzodiazepine_hz": float(e_benzo - e_base),
        "mglur23_e_hz": float(e_mglur23),
        "delta_e_mglur23_hz": float(e_mglur23 - e_base),
        "m1_agonist_e_hz": float(e_m1),
        "delta_e_m1_agonist_hz": float(e_m1 - e_base),
        "ket_sub_mglur23_e_hz": float(e_ket_mglur23),
        "delta_e_ket_mglur23_vs_ket_sub_hz": float(e_ket_mglur23 - e_ket_sub),
        "mean_i_nmda_e_ket_sub": float(i_nmda_ket_sub),
        "mean_i_nmda_e_ket_mglur23": float(i_nmda_ket_mglur23),
        "mglur23_blunts_ket_nmda": bool(i_nmda_ket_mglur23 < i_nmda_ket_sub),
        "mglur23_blunts_ket_rate": bool(e_ket_mglur23 < e_ket_sub),
    }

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
        "e_5ht2a_hz": float(e_5ht2a),
        "e_5ht1a_hz": float(e_5ht1a),
        "e_5ht2a_1a_hz": float(e_5ht2a_1a),
        "e_ket_sub_hz": float(e_ket_sub),
        "e_ket_prop_hz": float(e_ket_prop),
        "delta_e_gabab_hz": float(de_gabab),
        "delta_e_ampakine_hz": float(de_ampakine),
        "delta_e_cb1_hz": float(de_cb1),
        "delta_e_hcn_hz": float(de_hcn),
        "e_ne_opt_hz": float(e_ne_opt),
        "e_ne_excess_hz": float(e_ne_exc),
        "var_v_e_ne_opt": float(var_v_e_ne_opt),
        "var_v_e_ne_excess": float(var_v_e_ne_exc),
        "mean_i_nmda_e_da_opt": float(i_nmda_da_opt),
        "mean_i_nmda_e_da_excess": float(i_nmda_da_exc),
        "lfp_gamma_base_V2": float(gam_base),
        "lfp_gamma_ket_sub_V2": float(gam_sub),
        "lfp_gamma_ket_anes_V2": float(gam_anes),
        "new_drug_diagnostics": new_drug_diagnostics,
        "per_condition": per_condition_summary,
        "physics": {
            "kirchhoff_max_abs_net_nA": float(kirch_max),
            "parseval_max_rel_err": float(parseval_max),
            "sarvas_radial_meg_ratio": float(radial.get("max_abs_meg_radial_T_per_Am", 0.0)),
            "sarvas_passed": bool(radial["passed"]),
            "pk_mass_balance_rel_err": float(pk_traj["relative_mass_balance_error"]),
            "pk_peak_c_effect": float(pk_traj["peak_c_effect"]),
            "pk_peak_time_s": float(pk_traj["peak_time_s"]),
            "zero_dose_all_14_exact_zero": bool(zero_ok),
            "zero_dose_count": int(zero_info["count"]),
            "zero_dose_deltas": zero_info["deltas"],
            "cb1_g_gabaa_mult": float(mod_cb1.g_gabaa_mult),
            "cb1_pre_inh_mult": float(mod_cb1.cb1_pre_inh_mult),
        },
        "gates": gates,
        "passed": bool(all(gates.values())),
    }
