"""Contest 3: Laminar E/PV/SST/VIP pharmacology & Ketamine disinhibition paradox.

Enforces simultaneous noncompensatory physics & 4-modality pharmacology gates:
  - Kirchhoff < 1e-12, Sarvas radial MEG null < 1e-15, Parseval < 1e-4, zero-dose == 0.0
  - Calm baseline rates (4 <= E <= 18 Hz, PV >= 8 Hz)
  - Propofol suppresses E (delta_E <= -2.0 Hz)
  - Subanesthetic Ketamine disinhibits E (delta_E_sub > +0.5 Hz AND delta_E_sub > delta_E_anes)
  - Subanesthetic Ketamine boosts LFP gamma over anesthetic Ketamine
  - ACh enhances E (delta_E_ach > +0.5 Hz)
  - DA inverted-U (DA_Optimal_0p5 NMDA gain > DA_Excess_1p8)
"""
from __future__ import annotations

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
    _mod_from_numeric_key,
    _mod_numeric_key,
    _thaw_static_value,
    _unfloat_key_bits,
    compute_four_modality_observables,
    verify_radial_meg_nullity_and_eeg_sensitivity,
)
from jomission.integrated.pharmacology import (
    ReceptorModulation,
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

CONTEST3_PUBLIC_SEEDS: list[int] = [9501, 9502]
_FORBIDDEN_C3_RANGES: tuple[tuple[int, int], ...] = (
    (1377, 1377),
    (2018, 2042),
    (2050, 2067),
    (3018, 3034),
    (4018, 4057),
    (5018, 5034),
    (6018, 6034),
    (7018, 7034),
    (8018, 8034),
    (9018, 9034),
    (9101, 9102),
    (9301, 9302),
)


def _is_forbidden_c3(sv: int) -> bool:
    return any(lo <= sv <= hi for lo, hi in _FORBIDDEN_C3_RANGES)


def derive_c3_hidden_seeds(ledger_entries: list[dict[str, Any]], *, n_hidden: int = 7, lo: int = 9600, hi: int = 9699) -> list[int]:
    payload = json.dumps(ledger_entries, separators=(",", ":"), sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    span = hi - lo + 1
    out: list[int] = []
    counter = 0
    while len(out) < int(n_hidden):
        h = hashlib.sha256(digest + counter.to_bytes(4, "big")).digest()
        val = lo + (int.from_bytes(h[:4], "big") % span)
        counter += 1
        if val not in out and not _is_forbidden_c3(val):
            out.append(val)
    return out


def score_pharm_genome_bytes(genome: dict[str, Any]) -> tuple[int, int]:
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
class PharmContestCandidate:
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
)


def _genome_param_key(genome: dict[str, Any]) -> tuple[bytes, ...]:
    return tuple(
        _float_key_bits(float(genome.get(name, default)))
        for name, default in _GENOME_DEFAULTS
    )


def _simulate_pharm_genome_single(
    key: jax.Array,
    genome: dict[str, Any],
    mod: ReceptorModulation,
    col_cfg: IntegratedColumnConfig,
) -> dict[str, jax.Array]:
    n_e, n_pv, n_sst, n_vip = col_cfg.n_e, col_cfg.n_pv, col_cfg.n_sst, col_cfg.n_vip
    n_steps = int(round(col_cfg.duration_ms / col_cfg.dt_ms))
    tcre_cfg = ThalamocorticalConfig(g_tc_ctx=float(genome.get("g_tc_ctx", 0.35)), g_ctx_tc=0.15)

    w_pve = jnp.float32(genome.get("w_pve", 0.42))
    k_nmda_epv = jnp.float32(genome.get("k_nmda_epv", 2.40))
    k_nmda_ee = jnp.float32(genome.get("k_nmda_ee", 0.75))
    tonic_e = jnp.float32(genome.get("tonic_e", 13.8))
    tonic_pv = jnp.float32(genome.get("tonic_pv", 7.2))
    k_epv = jnp.float32(genome.get("k_epv", 0.26))

    dec_ampa = jnp.float32(np.exp(-col_cfg.dt_ms / col_cfg.tau_ampa_ms))
    dec_nmda = jnp.float32(np.exp(-col_cfg.dt_ms / col_cfg.tau_nmda_ms))
    dec_gabaa = jnp.float32(np.exp(-col_cfg.dt_ms / max(0.5, col_cfg.tau_gabaa_ms * mod.tau_gabaa_mult)))
    dec_gabab = jnp.float32(np.exp(-col_cfg.dt_ms / col_cfg.tau_gabab_ms))
    dec_m = jnp.float32(np.exp(-col_cfg.dt_ms / col_cfg.tau_m_ms))
    dec_v_e = jnp.float32(np.exp(-col_cfg.dt_ms / 20.0))
    dec_v_pv = jnp.float32(np.exp(-col_cfg.dt_ms / 10.0))
    dec_v_sst = jnp.float32(np.exp(-col_cfg.dt_ms / 20.0))
    dec_v_vip = jnp.float32(np.exp(-col_cfg.dt_ms / 15.0))

    g_gabaa = jnp.float32(mod.g_gabaa_mult * mod.g_da_d1_gabaa_mult)
    g_nmda_e = jnp.float32(mod.g_nmda_e_mult * mod.g_da_d1_nmda_mult)
    g_nmda_pv = jnp.float32(mod.g_nmda_pv_mult)
    g_m_adapt = jnp.float32(0.40 * mod.g_m_adapt_mult)
    g_ee_lat = jnp.float32(mod.g_ee_lat_mult)
    g_ff_l4 = jnp.float32(mod.g_ff_l4_mult)
    vip_add = jnp.float32(mod.vip_drive_add)
    d2_gate = jnp.float32(mod.g_da_d2_gate_mult)

    init = (
        jnp.full((n_e,), -64.0, dtype=jnp.float32),
        jnp.full((n_pv,), -64.0, dtype=jnp.float32),
        jnp.full((n_sst,), -64.0, dtype=jnp.float32),
        jnp.full((n_vip,), -64.0, dtype=jnp.float32),
        jnp.zeros((n_e,), dtype=jnp.float32),
        jnp.float32(0.18),
        jnp.float32(0.45),
        jnp.float32(0.22),
        jnp.float32(0.10),
        jnp.float32(0.05),
        init_tcre_state(),
        key,
    )

    def _step(carry, _):
        v_e, v_pv, v_sst, v_vip, w_m, s_a, s_n, s_ga, s_gb, s_vip, tcre_st, k = carry
        k, k1, k2, k3, k4 = jax.random.split(k, 5)
        n_e_z = jax.random.normal(k1, (n_e,), dtype=jnp.float32) * 4.5
        n_pv_z = jax.random.normal(k2, (n_pv,), dtype=jnp.float32) * 3.5
        n_sst_z = jax.random.normal(k3, (n_sst,), dtype=jnp.float32) * 3.0
        n_vip_z = jax.random.normal(k4, (n_vip,), dtype=jnp.float32) * 2.8

        tcre_n, tcre_obs = step_tcre_oscillator(tcre_st, jnp.clip(s_a, 0.0, 1.5), col_cfg.dt_ms, tcre_cfg, mod)
        i_tc = tcre_obs["i_tc_to_ctx"]

        mg_e = 1.0 / (1.0 + 0.25 * jnp.exp(-0.062 * v_e))
        mg_pv = 1.0 / (1.0 + 0.25 * jnp.exp(-0.062 * v_pv))

        i_ampa_e = (0.16 * g_ee_lat * s_a) * (0.0 - v_e)
        i_nmda_e = (0.16 * g_ee_lat * k_nmda_ee * g_nmda_e * s_n * mg_e) * (0.0 - v_e)
        i_gabaa_e = (w_pve * g_gabaa * s_ga) * (-75.0 - v_e)
        i_gabab_e = (0.12 * s_gb) * (-90.0 - v_e)
        i_ff_e = tonic_e * g_ff_l4 * d2_gate + i_tc

        i_ax = jnp.mean(i_ampa_e + i_nmda_e - 0.85 * (i_gabaa_e + i_gabab_e)) * col_cfg.i_axial_scale_nA * 0.02

        v_e_inf = -65.0 + i_ff_e + 0.55 * (i_ampa_e + i_nmda_e + i_gabaa_e + i_gabab_e) - 0.65 * w_m + n_e_z
        i_pv_exc = k_epv * (s_a + k_nmda_epv * g_nmda_pv * s_n * mg_pv) * (0.0 - v_pv)
        v_pv_inf = -65.0 + tonic_pv + 0.55 * i_pv_exc + n_pv_z
        v_sst_inf = -65.0 + 11.2 + 0.25 * ((0.14 * s_a) * (0.0 - v_sst) + (0.10 * s_vip) * (-75.0 - v_sst)) + n_sst_z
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
        s_n_n = jnp.clip(s_n * dec_nmda + re_m * 1.4, 0.0, 2.5)
        s_ga_n = jnp.clip(s_ga * dec_gabaa + rpv_m * 3.8, 0.0, 2.5)
        s_gb_n = jnp.clip(s_gb * dec_gabab + rsst_m * 1.8, 0.0, 2.0)
        s_vip_n = jnp.clip(s_vip * dec_gabaa + rvip_m * 2.2, 0.0, 2.0)
        return (v_e_n, v_pv_n, v_sst_n, v_vip_n, w_m_n, s_a_n, s_n_n, s_ga_n, s_gb_n, s_vip_n, tcre_n, k), (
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
def _get_compiled_pharm_genome_sim(
    genome_key: tuple[bytes, ...],
    mod_key: tuple[bytes, ...],
    col_cfg_key: Any,
    use_x64: bool,
    backend: str,
):
    """Return a cached ``jax.jit(jax.vmap(...))`` callable for ``_simulate_pharm_genome_single``."""
    _ = (use_x64, backend)
    genome = {
        name: _unfloat_key_bits(bits)
        for (name, _), bits in zip(_GENOME_DEFAULTS, genome_key, strict=True)
    }
    mod = _mod_from_numeric_key(mod_key)
    col_cfg = _thaw_static_value(col_cfg_key)
    return jax.jit(jax.vmap(lambda k: _simulate_pharm_genome_single(k, genome, mod, col_cfg)))


def _simulate_pharm_genome(
    seeds: list[int],
    genome: dict[str, Any],
    mod: ReceptorModulation,
    col_cfg: IntegratedColumnConfig,
) -> dict[str, np.ndarray]:
    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds], axis=0)
    jit_fn = _get_compiled_pharm_genome_sim(
        _genome_param_key(genome),
        _mod_numeric_key(mod),
        _freeze_static_value(col_cfg),
        bool(jax.config.jax_enable_x64),
        str(jax.default_backend()),
    )
    raw = jit_fn(keys)
    return {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}


def evaluate_pharm_contest_candidate(cand: PharmContestCandidate, seeds: list[int]) -> dict[str, Any]:
    for s in seeds:
        if _is_forbidden_c3(int(s)):
            raise RuntimeError(f"Contest 3: seed {s} forbidden")
    col_cfg = IntegratedColumnConfig(n_e=40, n_pv=10, n_sst=6, n_vip=4, dt_ms=1.0, duration_ms=900.0, warmup_ms=200.0)
    aug = AugmentationConfig()
    mods = {
        "Baseline": ReceptorModulation.identity("Baseline"),
        "Propofol_High_5p0": propofol_gabaa_modulation(5.0, label="Propofol_High_5p0"),
        "Ketamine_Subanes_0p25": ketamine_nmda_modulation(0.25, label="Ketamine_Subanes_0p25"),
        "Ketamine_Anes_2p5": ketamine_nmda_modulation(2.5, label="Ketamine_Anes_2p5"),
        "ACh_High_0p8": ach_modulation(0.8, label="ACh_High_0p8"),
    }
    res_map: dict[str, Any] = {}
    for mname, mod in mods.items():
        b = _simulate_pharm_genome(seeds, cand.genome, mod, col_cfg)
        res_map[mname] = compute_four_modality_observables(b, col_cfg, aug, scale_n=1.0)

    e_base = res_map["Baseline"]["spk"]["rate_e_hz_mean"]
    pv_base = res_map["Baseline"]["spk"]["rate_pv_hz_mean"]
    de_prop = res_map["Propofol_High_5p0"]["spk"]["rate_e_hz_mean"] - e_base
    de_ket_sub = res_map["Ketamine_Subanes_0p25"]["spk"]["rate_e_hz_mean"] - e_base
    de_ket_anes = res_map["Ketamine_Anes_2p5"]["spk"]["rate_e_hz_mean"] - e_base
    de_ach = res_map["ACh_High_0p8"]["spk"]["rate_e_hz_mean"] - e_base
    gam_sub = res_map["Ketamine_Subanes_0p25"]["lfp"]["bands_V2"]["gamma"]
    gam_anes = res_map["Ketamine_Anes_2p5"]["lfp"]["bands_V2"]["gamma"]

    da_opt_nmda = da_modulation(0.5).g_da_d1_nmda_mult
    da_exc_nmda = da_modulation(1.8).g_da_d1_nmda_mult
    kirch_ok = all(r["lfp"]["kirchhoff_max_abs_net_nA"] < 1e-12 for r in res_map.values())
    parseval_ok = all(r["lfp"]["parseval_rel_err"] < 1e-4 for r in res_map.values())
    zero_ok = all(
        m.max_abs_delta_from_identity() == 0.0
        for m in (propofol_gabaa_modulation(0.0), ketamine_nmda_modulation(0.0), ach_modulation(0.0), da_modulation(0.0))
    )
    radial = verify_radial_meg_nullity_and_eeg_sensitivity()
    pk_closed = make_closed_pk_mass_balance_check()
    pk_open = verify_pk_mass_conservation()

    gates = {
        "all_physics_pass": bool(kirch_ok and parseval_ok and zero_ok and radial["passed"] and pk_closed["passed"] and pk_open["passed"]),
        "calm_baseline_e": bool(4.0 <= e_base <= 18.0 and pv_base >= 8.0),
        "propofol_suppresses_e": bool(de_prop <= -2.0),
        "ketamine_subanes_disinhibits_e": bool(de_ket_sub > 0.5 and de_ket_sub > de_ket_anes),
        "ketamine_subanes_boosts_gamma_vs_anes": bool(gam_sub > gam_anes),
        "ach_enhances_e": bool(de_ach > 0.5),
        "da_inverted_u": bool(da_opt_nmda > da_exc_nmda),
    }
    nb, nn = score_pharm_genome_bytes(cand.genome)
    return {
        "name": cand.name,
        "parent": cand.parent,
        "notes": cand.notes,
        "structural_bytes": nb,
        "n_numeric_constants": nn,
        "baseline_e_hz": float(e_base),
        "baseline_pv_hz": float(pv_base),
        "delta_e_prop_hz": float(de_prop),
        "delta_e_ket_sub_hz": float(de_ket_sub),
        "delta_e_ket_anes_hz": float(de_ket_anes),
        "delta_e_ach_hz": float(de_ach),
        "lfp_gamma_ket_sub_V2": float(gam_sub),
        "lfp_gamma_ket_anes_V2": float(gam_anes),
        "gates": gates,
        "passed": bool(all(gates.values())),
    }
