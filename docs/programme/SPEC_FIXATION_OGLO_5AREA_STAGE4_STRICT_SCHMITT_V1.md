# Fixation-OGLO — 5-Area Stage 4: Strict-Reset Schmitt-IOI Oscillator (v1)

**Status:** `SEALED_PRE_EXECUTION` (`OPT_B_STRICT_SCHMITT_ONLY`, selected by `ocma-automata` vote `89.6/100`, `docs/programme/automata_log_fixation_oglo.jsonl`).
**Date:** 2026-12-22
**Baseline:** `dev@260141dd` (Stage 3 sealed at `results/fixation_oglo/fixation_oglo_5area_stage3_v1.json`).
**Runner:** `scripts/run_fixation_oglo_5area_stage4.py` -> `results/fixation_oglo/fixation_oglo_5area_stage4_v1.json`.

---

## 1. Single Principal Delta (`OPT_B_STRICT_SCHMITT_ONLY`)

Stage 3 independent critic (`76eab8c2`) identified that `on_dur` froze rather than resetting inside the hysteresis band `[0.04, 0.16]`:
```python
# Stage 3 (frozen inside band):
on_dur_inc = jnp.where(is_high, on_dur + dt_s, on_dur)
on_dur_n = jnp.where(is_low, jnp.float32(0.0), on_dur_inc)

# Stage 4 (strict contiguous high requirement):
on_dur_n = jnp.where(is_high, on_dur + dt_s, jnp.float32(0.0))
```
Everything else — weights (`FF=2.5`), thresholds (`ON_TH=0.16, OFF_TH=0.04`), sustain (`0.040 s`), refractory (`0.35 s`), `eta_T=0.35`, `T_init=0.70 s`, and `OGLO5_DEV_SEEDS_8=[4018..4025]` — is held **100% frozen**.

---

## 2. Three Active Arms + Head-to-Head Comparison vs Stage 3 `A1` (`m = 4 <= 6`)

| Arm | `strict_on_dur_reset` | True SOA (ms) | Role |
|---|---|---:|---|
| `A5_S4_A1_Fixed1Hz_SOA1200` | `False` (fixed `1.00 Hz`) | 1200 | Control |
| `A5_S4_A2_StrictSchmitt_SOA1000` | `True` | 1000 | Standard-tempo accuracy |
| `A5_S4_A3_StrictSchmitt_SOA1200` | `True` | 1200 | Direct head-to-head vs `A1` |
| `A5_S4_A4_StrictSchmitt_SOA1500` | `True` | 1500 | Slow-tempo accuracy |

**Primary family (`m = 4`, exact Holm floor `4/128 = 0.03125 < 0.05` at `n = 8`):**
`a3_minus_a1_selectivity`, `a3_minus_a1_O_temp_delay_PFC`, `a3_minus_a1_O_ident_pooled_PFC`, `a3_minus_a1_O_temp_delay_FEF`.

**Strict firewall & holds:** `empirical_omission_data_accessed = false`, `OGLO5_CONF_SEEDS_8 = [4027..4034]` locked, `seed 2026` locked.
