# Synthesis: Tier 2 `Mid` — Rung 4 (`fixation glo`, `v1`) — `QUALIFIED`

**Date:** 2026-12-30  
**Author:** HN  
**Status:** **`QUALIFIED`** (`6/6` gates PASS, `10/10` gate keys `True`, first-try zero-shot transfer)  
**Pre-exec freeze SHA:** `b6687fc5` (`origin/dev`, critic `a8d5312a` `ACCEPT 98/100`)  
**Post-exec critic:** `70b570ff` (`VERDICT: ACCEPT 98/100`, 0 P0, 0 P1; P2 legend headroom applied in `V3` Panel C)  
**Parent baseline:** `Mid R3 v3` `QUALIFIED` (`a086fc36`, critic `ACCEPT 99/100`)  
**Receipt:** [`works/fixation-oglo/data/techtree_mid_r4_glo_v1.json`](../../../works/fixation-oglo/data/techtree_mid_r4_glo_v1.json) (`elapsed_s = 1348.18 s`, `jaxfne==0.5.19`)  
**Seeds:** `MID_R4_DEV_SEEDS_10 = [15151..15160]` (disjoint; locked confirmatory `[15127..15134]` untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · `g_om_pA = 0.0` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`MR4-G1..MR4-G6`, Exact Frozen `Lite R4` Thresholds)

| Gate Key | Result | Evidence |
|---|---|---|
| `MR4-G1_parity_psth_aborts_and_zero_leak` | `PASS` | `alpha=0` parity `0.0 mV / 0` spikes; `sSTD w_scale=1` parity `0.0 mV / 0` spikes; `eph_cross_area_edges = 0`; `all_psth_complete = True`; `total_aborts = 0`; `max_pre_p4_leak_hz = 0.0` |
| `MR4-G2_admissibility_bounds_and_stationarity` | `PASS` | `all_finite = True`; `E ∈ [4.38, 5.64] Hz`, `PV ∈ [7.35, 9.07] Hz`; `max_cell_rate = 12.71 Hz`; `NoStim |drift_e| ∈ [0.0125, 0.1264] Hz`; `NoStim yhat_A = yhat_B = 0.0000` |
| `MR4-G3_continuous_16s_fixation` | `PASS` | `10/10` completed in all 4 `full` conditions (`err ∈ [0.2172, 0.2561]`) and `NoStim` (`err = 0.1807`) |
| `MR4-G4a_context_yhat_dissociation` | `PASS` | `yhat_A(AAAA−AAAB) = +0.4730` (`SE = 0.0496`, `10/10`, `p_sf = 0.001953`); `yhat_B(AAAB−AAAA) = +0.5132` (`SE = 0.0510`, `10/10`, `p_sf = 0.001953`) |
| `MR4-G4b_local_oddball_and_sstd` | `PASS` | `V1 LO_mean = +1.337 Hz` (`SE = 0.239`, `10/10`, `p_sf = 0.00195`); `V1 LO(Full−NoSTD) = +1.450 Hz` (`SE = 0.205`, `10/10`, `p_sf = 0.001953`) |
| `MR4-G4c_global_oddball_and_ctx` | `PASS` | `PFC GO_mean = +2.873 Hz` (`SE = 0.547`, `9/10`, `p_sf = 0.00391`); `PFC GO_on_B = +4.531 Hz` (`p_sf = 0.00195`); `PFC GO(Full−C0) = +1.780 Hz` (`SE = 0.666`, `9/10`, `p_sf = 0.031250`) |
| `MR4-G4d_surprise_current_dissociation` | `PASS` | `e_B(dev−std) = +0.2213` (`SE = 0.0206`, `10/10`, `p_sf = 0.001953`); `e_A(dev−std) = +0.1040` (`SE = 0.0229`, `9/10`, `p_sf = 0.005859`) |
| `MR4-G5_ephaptic_dt_and_determinism` | `PASS` | `dt=0.05 ms` (`[15151, 15152]`): `all_completed`, `0` aborts, `all_finite`, `max_rate = 12.22 Hz`, `LO_v1 = +1.389 Hz`, `GO_pfc = +4.080 Hz`; repeat-run `max_rel_diff = 0.000000` |
| `MR4-G6_visualizations_generated` | `PASS` | 4/4 `V0–V3` figures generated and visually inspected |

## 2. 5-Area Local–Global Hierarchical Dissociation (`Full`, `n = 10`)

- **Hierarchy × Oddball interaction** `(GO_PFC − GO_V1) − (LO_PFC − LO_V1)`: **`+2.448 Hz`** (`SE = 0.382`, `CI95 = [+1.585, +3.311]`, `p_sf = 0.001953`).

| Area | `LO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_on_B` (Hz, `p_sf`) | `GO_on_A` (Hz, `p_sf`) |
|---|---|---|---|---|
| **V1** | `+1.337` (`0.239`, `10/10`, `0.00195`) | `+0.451` (`0.258`, `8/10`, `0.12109`) | `+1.580` (`0.00391`) | `-0.677` (`0.26953`) |
| **V4** | `+1.215` (`0.260`, `10/10`, `0.00195`) | `+0.538` (`0.240`, `6/10`, `0.08594`) | `+1.649` (`0.02344`) | `-0.573` (`0.42188`) |
| **TEO** | `+1.068` (`0.287`, `8/10`, `0.00781`) | `+0.339` (`0.252`, `7/10`, `0.23047`) | `+1.181` (`0.05469`) | `-0.503` (`0.57812`) |
| **FEF** | `+0.981` (`0.327`, `8/10`, `0.02344`) | `+0.200` (`0.254`, `6/10`, `0.46094`) | `+1.146` (`0.09375`) | `-0.747` (`0.38281`) |
| **PFC** | `+1.311` (`0.371`, `9/10`, `0.01172`) | **`+2.873`** (`0.547`, `9/10`, `0.00391`) | **`+4.531`** (`0.00195`) | `+1.215` (`0.22656`) |

## 3. Causal Ablations & Un-Gated Findings (Reported Verbatim)

- **STD necessity:** `V1 LO(Full−NoSTD) = +1.450 Hz` (`10/10`, `p_sf = 0.001953`).
- **Context necessity:** `PFC GO(Full−C0) = +1.780 Hz` (`9/10`, `p_sf = 0.031250`).
- **Top-down feedback ablation (unresolved, matches `Lite R4`):** `V4 GO(Full−NoFB) = +0.156 Hz` (`5/10`, `p_sf = 0.761719`); `PFC GO(Full−NoFB) = -0.399 Hz` (`5/10`, `p_sf = 0.519531`).
- **Ephaptic ablation (`Full − α=0.0`, un-gated):** Adding `α = 0.02` significantly increased `GO_mean` in sensory/mid areas (`V1: +0.998 Hz, p = 0.00391`; `V4: +1.146 Hz, p = 0.00195`; `TEO: +0.885 Hz, p = 0.00391`; `FEF: +0.590 Hz, p = 0.10938`; `PFC: +0.061 Hz, p = 0.90625`) while reducing `LO_mean` across all 5 areas (`V1: -1.033, p = 0.01953`; `V4: -0.955, p = 0.04883`; `TEO: -1.198, p = 0.02539`; `FEF: -1.441, p = 0.01953`; `PFC: -2.786, p = 0.00391`). Active fixation error difference (`AAAA_dev`): `+0.0272` (`p = 0.14258`).
- **Figure note:** During initial execution, `V3` rendered before `MR4-G6` flipped `passed` from `False` to `True`; `V0` label spacing and `V3` suptitle (`passed = True`) were re-rendered strictly from the immutable saved receipt JSON without modifying any numerical data or rerunning simulation.

## 4. Visualizations

- `V0`: [`figures/mid_r4_v0_schematic.png`](figures/mid_r4_v0_schematic.png)
- `V1`: [`figures/mid_r4_v1_spont_raster.png`](figures/mid_r4_v1_spont_raster.png)
- `V2`: [`figures/mid_r4_v2_closed_loop.png`](figures/mid_r4_v2_closed_loop.png)
- `V3`: [`figures/mid_r4_v3_atlas.png`](figures/mid_r4_v3_atlas.png)
