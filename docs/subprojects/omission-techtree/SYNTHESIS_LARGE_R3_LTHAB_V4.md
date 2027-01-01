# Synthesis: Tier 3 `Large` — Rung 3 `v4` (`fixation longterm habituation`, `r1.motor_gain = 0.35`, `n = 20`) — `PARTIAL_NEGATIVE`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (**`5/6` top-level gates / `7/9` gate keys PASS; `2/9` `False`** — `LR3-G1` [`0/120` aborts], `LR3-G2`, `LR3-G3` [`20/20`, `err = 0.2609`], **`LR3-G4b` [`7/7` areas `p_sf ≤ 0.045780`]**, **`LR3-G4c` [`7/7` areas `p_sf ≤ 0.036110`]**, `LR3-G5`, and `LR3-G6` ALL `PASS`; solely `LR3-G4` composite failed via `LR3-G4a`'s `h_drop_n_pos >= 18/20` criterion [`V1–FEF` `13–16/20`, `PFC` `18/20`] despite every area clearing `F1 > 5.0`, `h_drop > 2.0`, and `h_drop_p_sf ≤ 0.001610`; receipt preserved immutably without threshold relaxation)  
**Pre-exec freeze SHA:** `e5c6c1bb` (`origin/dev`, critic `c41c3aa4` `ACCEPT 96/100`)  
**Parent seals:** `Large R3 v1` (`7cc18186`, `5/6` top-level / `7/9` keys) · `Large R3 v2` (`3175ef82`, `4/6` top-level / `5/9` keys) · `Large R3 v3` (`e2981308`, `4/6` top-level / `4/9` keys)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r3_lthab_v4.json`](../../../works/fixation-oglo/data/techtree_large_r3_lthab_v4.json) (`elapsed_s = 452.84 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`)  
**Seeds:** `LARGE_R3_V4_DEV_SEEDS_20 = [16301..16320]` (`dt=0.05 ms` on `[16301..16303]`; locked confirmatory `[16127..16134]` untouched)  
**Single principal delta vs `v2` (`3175ef82`):** **`r1.motor_gain: 0.45 -> 0.35`** (reverting `v3`'s `r_set_hz = 11.5 Hz` back to exact frozen `LiteR3Params`: `u_dep = 1.20`, `r_set_hz = 14.0 Hz`, `120 ms` window, `LARGE_R3_AREA_LAG_STEPS = {"V1": 0, "V2": 0, "V4": 1, "TEO": 1, "LIP": 2, "FEF": 2, "PFC": 3}`, and all `9` gate thresholds strictly unchanged).  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` (`5474` kernel pairs).

## 1. Gate Summary (`LR3-G1..LR3-G6`, All 9 Keys, Strictly Proportional `18/20` Rule)

| Gate | Result | Evidence |
|---|---|---|
| `LR3-G1_frozen_parity_and_pref1_zero` | **`PASS`** | `alpha=0` & `wscale=1` parity `True`, `eph_cross_area_edges = 0`, `all_psth_complete = True`, **`total_aborts = 0`** (`per_arm_aborts`: all `6` arms `= 0`), all pre-`F1` diffs `0.0` |
| `LR3-G2_admissibility_x_bounds_and_stationarity` | **`PASS`** | `all_finite = True`, `max_cell_rate_hz = 12.42 Hz`, `x_syn ∈ [0.45, 1.0]`, E stationarity mean shift `-0.01..+0.03 Hz`, PV `-0.09..+0.13 Hz` |
| `LR3-G3_continuous_16s_fixation` | **`PASS`** | `hab_full`: `20/20` completed (`100%`), `mean_active_error = 0.2609` (`< 0.50`) |
| `LR3-G4_habituation_falsifier_recovery` | **`FAIL`** | Composite gate (`LR3-G4a and LR3-G4b and LR3-G4c`); fails solely on `LR3-G4a` |
| `LR3-G4a_habituation_depth` | **`FAIL`** | All `7/7` areas clear `F1 > 5.0` (`14.14–16.93 Hz`), `h_drop > 2.0` (`2.20–2.67 Hz`), and `h_drop_p_sf ≤ 0.001610`, **but `h_drop_n_pos >= 18/20` failed in `6/7` areas** (`V1 15/20, V2 15/20, V4 16/20, TEO 15/20, LIP 16/20, FEF 13/20`; `PFC 18/20` passed) |
| `LR3-G4b_falsifier_separation` | **`PASS`** | All `7/7` areas `Full − C0 > 1.5 Hz` (`+1.99..+3.24 Hz`) and `p_sf < 0.05` (`0.000181..0.045780`) |
| `LR3-G4c_spontaneous_recovery` | **`PASS`** | All `7/7` areas `rec_hz > 1.0 Hz` (`1.88–3.41 Hz`) and `p_sf < 0.05` (`0.000137..0.036110`) |
| `LR3-G5_ephaptic_dt_and_determinism` | **`PASS`** | `dt=0.05 ms` (`[16301..16303]`): completed, finite, all `7` areas `h_drop > 0` (`1.97–3.24 Hz`) & `rec > 0` (`2.35–4.51 Hz`); repeat `max_rel_diff = 0.0` |
| `LR3-G6_visualizations_generated` | **`PASS`** | All `4` relative-path 7-area `V0–V3` figures saved (`passed = False`, `r_set=14.0 Hz, mg=0.35` in `V3` suptitle) |

*H3 count reconciliation:* Top-level gates `LR3-G1, G2, G3, G4, G5, G6` = **`5/6` PASS** (`G1, G2, G3, G5, G6`), `1/6` FAIL (`G4`). All `9` gate keys = **`7/9` PASS**, `2/9` FAIL (`G4, G4a`). `sum(per_arm_aborts.values()) = 0 == total_aborts`.

## 2. Per-Area Habituation, `C0` Falsifier & Recovery (`n = 20`, Verbatim)

| Area | `F1` (Hz) | `h_drop` Full (Hz, `n_pos`, `p_sf`) | `h_drop` `C0` (Hz) | `Full − C0` (Hz, `n_pos`, `p_sf`) | `rec_hz` (`rec_n_pos`, `p_sf`) |
|---|---:|---|---:|---|---|
| `V1` | `16.93` | `2.67` (**`15/20`**, `1.39e-4`) | `-0.57` | `+3.24` (`17/20`, `1.81e-4`) | `3.41` (`17/20`, `1.37e-4`) |
| `V2` | `15.68` | `2.42` (**`15/20`**, `0.001610`) | `-0.60` | `+3.02` (`15/20`, `0.005585`) | `2.56` (`17/20`, `0.010641`) |
| `V4` | `15.50` | `2.59` (**`16/20`**, `2.50e-4`) | `-0.62` | `+3.21` (`16/20`, `0.001278`) | `3.22` (`17/20`, `0.001627`) |
| `TEO` | `14.90` | `2.32` (**`15/20`**, `5.53e-4`) | `-0.21` | `+2.53` (`12/20`, `0.017670`) | `2.27` (`16/20`, `0.022028`) |
| `LIP` | `14.75` | `2.20` (**`16/20`**, `2.59e-4`) | `-0.75` | `+2.95` (`14/20`, `0.003567`) | `2.94` (`17/20`, `0.003933`) |
| `FEF` | `14.29` | `2.24` (**`13/20`**, `0.001419`) | `0.25` | `+1.99` (`11/20`, `0.045780`) | `1.88` (`15/20`, `0.036110`) |
| `PFC` | `14.14` | `2.29` (`18/20`, `1.30e-4`) | `-0.65` | `+2.94` (`14/20`, `0.005623`) | `2.89` (`17/20`, `0.001936`) |

- **Ephaptic coupling diagnostic (`LR3-G5`):** `active_err` (`hab_full − hab_full_alpha000`) = `+0.0852` (`sd = 0.0603`, `p_sf = 5.72e-6`), consistent with `Large R1–R3`.
- **Explicit `1.0 s` `Large R1` initial-slew trade-off:** As recorded in `SPEC_LARGE_R3_LTHAB_V4.md`, `motor_gain = 0.35` slightly slows initial `1.0 s` acquisition from `r = 3.5` (`Large R1` `[16101..16110]` `err = 0.5026`, exceeding `LR1-G3 < 0.50`, vs `0.4938` at `0.45`). `Large R1` (`949842db`) and `Large R2` (`e88f2424`) remain sealed verbatim at `motor_gain = 0.45`.

## 3. Mechanistic Interpretation & Scope

1. **Delayed-loop stabilization confirmed out-of-sample:** Reducing `r1.motor_gain: 0.45 -> 0.35` completely eliminated closed-loop gaze aborts (`0/120` trials across all `6` arms), stabilized `C0` (`h_drop = -0.75..+0.25 Hz`, `6/7` negative), improved `16 s` hold error (`0.2609`), and achieved **7/7** passing areas on both `LR3-G4b` (falsifier separation, `p_sf ≤ 0.045780`) and `LR3-G4c` (spontaneous recovery, `p_sf ≤ 0.036110`).
2. **Habituation effect vs `n_pos >= 18/20` sign-count sensitivity:** On `[16301..16320]`, every area exhibits clear `h_drop = F1 − mean(F5, F6)` depression (`2.20–2.67 Hz`, exact paired sign-flip `p_sf ≤ 0.001610`, `> 31×` below `0.05`; `F1 − F3` = `2.87–3.02 Hz`). Because `h_drop` sat `2.2–2.7 Hz` above a slight `F5 → F6` rebound in `6/7` areas (`+0.16..+0.59 Hz`; `TEO` `-0.08 Hz`, visible in `V3` Panel A), `2–7/20` individual seeds were `≤ 0`, failing the unrelaxed `h_drop_n_pos >= 18/20` (`ceil(0.9 * 20)`) gate (`V1–FEF` `13–16/20`; `PFC` `18/20` passed).
3. **Mechanistic Scope & Boundary:** Evaluates continuous `16 s` non-reset presynaptic E→E `sSTD` habituation and spontaneous recovery during autonomous fixation across `7` laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`, `r1.motor_gain = 0.35`). Preserves `v1` (`7cc18186`), `v2` (`3175ef82`), `v3` (`e2981308`), and `v4` `PARTIAL_NEGATIVE` receipts immutably with zero threshold relaxation. Does not retroactively modify `Large R1`/`R2`, and does not establish oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/large_r3_v4_v0_schematic.png`](figures/large_r3_v4_v0_schematic.png)
- `V1`: [`figures/large_r3_v4_v1_spont_raster.png`](figures/large_r3_v4_v1_spont_raster.png)
- `V2`: [`figures/large_r3_v4_v2_closed_loop.png`](figures/large_r3_v4_v2_closed_loop.png)
- `V3`: [`figures/large_r3_v4_v3_atlas.png`](figures/large_r3_v4_v3_atlas.png) *(honestly titled `passed = False, r_set=14.0 Hz, mg=0.35`; zero overlap/clipping)*
