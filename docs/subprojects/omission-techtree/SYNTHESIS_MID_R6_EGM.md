# Synthesis: Tier 2 `Mid` — Rung 6 (`fixation fourglo`, EGM `v1`) — `QUALIFIED`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`QUALIFIED`** (`6/6` gates PASS, `330/330` completed with `0` aborts, first-try zero-shot transfer of frozen `Lite R6 v4` `EGMParams()`)  
**Pre-exec freeze SHA:** `7b540e29` (`origin/dev`, critic `8a17782d` `ACCEPT 96/100`)  
**Post-exec critic:** `d443fdcd` (`VERDICT: ACCEPT 94/100`, 0 P0; P1 `Alpha0` wording & P2 units/`n_pos` resolved below)  
**Parent baseline:** `Mid R5 v2` `QUALIFIED` (`6efdbf01`, critic `ACCEPT 99/100`)  
**Receipt:** [`works/fixation-oglo/data/techtree_mid_r6_fourglo_v1.json`](../../../works/fixation-oglo/data/techtree_mid_r6_fourglo_v1.json) (`elapsed_s = 1918.84 s`, `jaxfne==0.5.19`)  
**Seeds:** `MID_R6_DEV_SEEDS_20 = [15241..15260]` (`dt=0.05 ms` on `[15241..15246]`; locked confirmatory `[15127..15134]` untouched)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`MR6-G1..MR6-G6`, Exact Frozen `Lite R6 v4` Thresholds)

| Gate | Result | Evidence |
|---|---|---|
| `MR6-G1_closure_determinism_firewall` | `PASS` | `300/300` `dt=0.1` completed, `0` aborts, `all_finite = True`, `max_r50 = 0.9179 (< 1.0)`, `max_rate = 15.79 Hz (< 40.0)`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `MR6-G2_adaptation_lo_sstd` | `PASS` | `expch_lo_v1_ch = +3.542 Hz` (`15/20`, `p_sf = 0.000061`); `expch_lo_sstd_ablation = +2.639 Hz` (`13/20`, `p_sf = 0.018593`) |
| `MR6-G3_context_selectivity_nostim` | `PASS` | `t_selectivity_aaab = +0.465` (`20/20`, `p_sf = 0.000002`); `t_ab_vs_nostim = +0.483` (`20/20`, `p_sf = 0.000002`); `NoStim yh_max = 0.0`, `e_sum = 0.0` |
| `MR6-G4_go_dissociation_noctx` | `PASS` | `rep_go_pfc = +1.901 Hz` (`10/20`, `p_sf = 0.005676`, `ctx_abl = +2.734 Hz`, `15/20`, `p_sf = 0.000610`); `nov_go_pfc = +4.948 Hz` (`13/20`, `p_sf = 0.001312`, `ctx_abl = +4.714 Hz`, `12/20`, `p_sf = 0.001846`) |
| `MR6-G5_dt005_robustness` | `PASS` | `30/30` completed (`[15241..15246]`), `0` aborts, `max_rate = 14.39 Hz`, `dt005_t_selectivity = +0.391`, `dt005_nostim_yh = 0.0` |
| `MR6-G6_ephaptic_audit_and_viz` | `PASS` | `ephaptic_aaab = -0.061 Hz (p = 0.922)`, `ephaptic_aaac = -1.641 Hz (p = 0.319)`; 4/4 `V0–V3` figures generated & inspected |

## 2. All Contrasts & Holm–Bonferroni (`m = 4`, Reported Verbatim)

- **Holm–Bonferroni (`m = 4`):** `pure_ssa_V1_ch_DCBA_minus_AAAA` `p_holm = 0.000122`, `novel_identity_GO_PFC_AAAC_minus_AAAB` `p_holm = 0.003937`, `global_repeat_GO_PFC_AAAA_minus_AAAB` `p_holm = 0.011353`, `expected_change_LO_V1_AAAB_minus_DCAB` `p_holm = 0.035095` *(negative sign — see below)*.
- **Secondary / diagnostic contrasts:**
  - `pure_ssa_v1_ch = +4.583 Hz` (`17/20`, `p_sf = 0.000031`), `pure_ssa_v1_ch_nostd = +0.868 Hz` (`8/20`, `p_sf = 0.191406`), `pure_ssa_sstd_ablation = +3.715 Hz` (`17/20`, `p_sf = 0.001122`).
  - `expch_lo_v1_ch_nostd = +0.903 Hz` (`12/20`, `p_sf = 0.268127`).
  - `expch_lo_v1_matched = V1(AAAB_std − DCAB_ms) = -0.790 Hz` (`5/20`, `p_sf = 0.035095`) — **preserved negative secondary diagnostic**: whole-V1 `B` response is slightly reduced relative to many-standards `DCAB_ms`.
  - `rep_go_pfc_noctx = -0.833 Hz` (`2/20`, `p_sf = 0.006042`); `nov_go_pfc_noctx = +0.234 Hz` (`8/20`, `p_sf = 0.261719`).
  - `nov_go_vs_dbac = +5.313 Hz` (`15/20`, `p_sf = 0.000320`).
  - `rep_go_pfc_s = +3.333 Hz` (`10/20`, `p_sf = 0.002563`); `nov_go_pfc_s = +7.760 Hz` (`13/20`, `p_sf = 0.001282`).
  - `aaab_pre_p4_yhat = 0.4671`, `aaab_max_p3_eneg = 0.1000`.
  - `ephaptic_aaab = -0.061 Hz` (`10/20`, `p_sf = 0.921715`); `ephaptic_aaac = -1.641 Hz` (`6/20`, `p_sf = 0.318909`).

## 3. Mechanistic Scope & Boundary

This rung qualifies the **hybrid spiking-plus-state** `AdexEph TFNE + sSTD + EGM` architecture (`N = 225`, `dt = 0.1 ms` spiking network coupled to the strictly causal, zero-oracle phenomenological `EGM` state tracker on `V1(M)` afferents with `g_fb = 0.0`). It establishes **within-model sufficiency and ablation-based necessity** (`sSTD` for adaptation/LO, `EGM` context for repeat & novel GO) across 5 cortical areas — **not** biophysical uniqueness, spiking-only endogenous implementation of `c_rep`/`T_mat`, or biological validation. The negative `expch_lo_v1_matched` sign and null `alpha=0.02` vs. `Alpha0` ephaptic PFC contrasts (`ephaptic_aaab`, `ephaptic_aaac`) are preserved verbatim.

## 4. Visualizations

- `V0`: [`figures/mid_r6_v0_schematic.png`](figures/mid_r6_v0_schematic.png)
- `V1`: [`figures/mid_r6_v1_spont_raster.png`](figures/mid_r6_v1_spont_raster.png)
- `V2`: [`figures/mid_r6_v2_closed_loop.png`](figures/mid_r6_v2_closed_loop.png) *(note: `sum(e_prev)` briefly clips above `1.25` at probe `t = 16.1 s`; cosmetic only)*
- `V3`: [`figures/mid_r6_v3_atlas.png`](figures/mid_r6_v3_atlas.png)
