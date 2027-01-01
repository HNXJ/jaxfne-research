# Pre-Execution Specification: Tier 4 `Extra` — Rung 5 (`fixation oglo`, `v2`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent negative baseline:** `Extra R5 v1` **`PARTIAL_NEGATIVE`** (`origin/dev@2b17a286`, receipt `works/fixation-oglo/data/techtree_extra_r5_oglo_v1.json`, `7/10` gate keys `True`, `0/270` aborts; sole miss `NoStim p_temp_om_mean = 0.0787` vs `< 0.05`)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("extra")`, `N = 450`, `360 E + 90 PV`, `7820` intra-column ephaptic pairs, `0` cross-area ephaptic edges)  
**Seed firewall:** Fresh disjoint development seeds **`EXTRA_R5_V2_DEV_SEEDS_20 = [17411..17430]`** (`n = 20`, `dt = 0.05 ms` on `[17411..17416]`; strictly disjoint from `Extra R1–R2` `[17101..17120]`, locked confirmatory `[17127..17134]`, diagnostic `[17135..17138]`, `R3 v1`/`R4 v1` `[17141..17170]`, legacy reserved `[17171..17210]`, and `R1 v2`/`R3 v2–v3`/`R4 v2–v4`/`R5 v1` `[17301..17410]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r5_oglo_v2.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r5_v2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single-Delta Change from `Extra R5 v1`

- **Single delta:** `w_conc_thr: 0.05 → 0.10` (existing `LiteR5Params` entrainment-confidence gate threshold on `w_conc = max(w_osc) - 1/5`; zero new equations, zero relaxed gates, exact `g_om_pA = 0.0` bitwise parity with `Extra R4 v4`, and every other parameter identical to `EXTRA_R5_PARAMS`).
- **Spent-seed calibration (`[17391..17410]`, `NoStim`-only replay, exact `v1` reproduction `diff = 0.00e+00`, `max_eom_drv = 0.0212` across trial):**

| `w_conc_thr` | Mean `NoStim p_temp` | Max seed `p_temp` | Nonzero seeds | Offline `[17135..17138]` `pt = (AO, BO)`, `dJ`, `dC`, `std_eom` |
|---:|---:|---:|---:|---|
| `0.05` (`v1`) | `0.078692` | `0.6775` | `10/20` | `(0.660, 0.749)`, `+0.602`, `+0.373`, `0.0284` |
| `0.08` | `0.021518` | `0.3958` | `4/20` | `(0.624, 0.749)`, `+0.612`, `+0.393`, `0.0250` |
| **`0.10` (selected)** | **`0.006242`** | **`0.1248`** | **`1/20`** | `(0.573, 0.749)`, `+0.573`, `+0.390`, `0.0203` |
| `0.12` | `0.000000` | `0.0000` | `0/20` | `(0.533, 0.749)`, `+0.533`, `+0.365`, `0.0166` |
| `0.14` | `0.000000` | `0.0000` | `0/20` | — |

Selection note: `w_conc_thr = 0.08` clears `mean < 0.025`, but leaves `4/20` nonzero seeds (`max = 0.3958`), posing fresh-cohort outlier variance risk relative to `< 0.05`. `w_conc_thr = 0.10` cuts `NoStim` mean to `0.006242` (`8×` below `< 0.05`; `1/20` nonzero, `max = 0.1248`) while retaining huge signal margins (`pt = (0.573, 0.749)`, `dJ = +0.573`, `dC = +0.390`, `std_eom = 0.0203`).

## 2. Qualification Gates (`ER5-G1..ER5-G6`)

Identical verbatim to [`SPEC_EXTRA_R5_OGLO.md`](SPEC_EXTRA_R5_OGLO.md) §2 (exact frozen `Lite/Mid/Large R5` thresholds, zero relaxation). If any gate fails, the receipt is preserved immutably as `PARTIAL_NEGATIVE`.
