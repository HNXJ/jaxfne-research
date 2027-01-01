# Pre-Execution Specification: Tier 4 `Extra` — Rung 6 (`fixation fourglo`, EGM `v2` — `n = 60` Statistical Power Upgrade)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Extra R6 v1` `PARTIAL_NEGATIVE` (`origin/dev@dcdead34`, `5/6` PASS [`ER6-G1`, `ER6-G3`, `ER6-G4`, `ER6-G5`, `ER6-G6`], `0/330` aborts, `max_r50 = 0.8288`, `T_sel = +0.4851`, `Rep GO = +3.7413 Hz`, `Nov GO = +7.2483 Hz`; sole miss `ER6-G2` `expch_lo_sstd_ablation = +1.9097 Hz, SD = 5.0121 Hz, 12/20, p_sf = 0.1023`; `v1` preserved immutably at `works/fixation-oglo/data/techtree_extra_r6_fourglo_v1.json`)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("extra")`, `V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `N = 450`, `360 E + 90 PV`, `7820` intra-column ephaptic pairs, `0` cross-area ephaptic edges)  
**Seed firewall:** Fresh disjoint development seeds **`EXTRA_R6_V2_DEV_SEEDS_60 = [17451..17510]`** (`dt = 0.05 ms` on **`EXTRA_R6_V2_DT005_SEEDS_6 = [17451..17456]`**; strictly disjoint from `Extra R1–R2` `[17101..17120]`, locked confirmatory `[17127..17134]`, diagnostic `[17135..17138]`, `R3 v1`/`R4 v1` `[17141..17170]`, legacy reserved `[17171..17210]`, `R1 v2`/`R3 v2–v3`/`R4 v2–v4`/`R5 v1–v2` `[17301..17430]`, and `R6 v1` `[17431..17450]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r6_fourglo_v2.json` (`v1` untouched)  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r6_v2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (`v1` untouched)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset neural `state` carry · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta vs `Extra R6 v1`: Sample Size `n: 20 → 60`

- **Zero circuit, controller, or `EGMParams` delta vs `v1`:** `EXTRA_R6_BASE_PARAMS` (`kp_sens_pA = 320.0`, `motor_gain = 0.24`, `kd_sens_pA = 70.0`, `acq_margin_s = 14.0`, giving `30.7 s` timeout on `n_active = 835` FourGLO trials; receipt key `r4_max_total_s` records `ExtraR4Params`'s `30.6 s`) and all `30` `EGMParams()` fields (`V1(M)` afferent, `g_ctx_pA = 240.0`, `g_fb = 0.0`, `g_om_pA = 0.0`, `x_static_nostd = 0.65`) are untouched verbatim.
- **Single delta:** pre-registered fresh cohort size **`n: 20 → 60`** (`[17451..17510]`), yielding `900` `dt = 0.1 ms` main trials (`60 × 15`) + `30` `dt = 0.05 ms` trials (`6 × 5` on `[17451..17456]`) = **`930` total trials**. Under unchanged `ER6-G1`, requiring `0/900` main aborts is strictly harder than `0/300`.
- **Zero pooling:** `v2` is evaluated strictly on `[17451..17510]`, never pooled with `v1` `[17431..17450]` or pilot `[17135..17138]`.

## 2. Power Justification (`Extra R6 v1`, `n = 20`)

| Contrast (`v1`, `[17431..17450]`) | Mean (SD) | Paired `d` | `n_pos` | `p_sf` |
|---|---:|---:|---:|---:|
| `expch_lo_v1_ch` (Hz) | `+2.8125` (`3.3530`) | `0.839` | `15/20` | `0.00175` |
| `expch_lo_v1_ch_nostd` (Hz) | `+0.9028` (`2.8240`) | `0.320` | `8/20` | `0.1895` |
| `expch_lo_sstd_ablation` (Hz) | `+1.9097` (`5.0121`) | **`0.381`** | `12/20` | `0.1023` |

- Two-sided normal-approximation power at `α = 0.05` and fixed `d = 0.381` (`DERIVED`): `n = 20`: `39.9%`; `n = 40`: `67.4%`; `n = 55`: `80.7%`; **`n = 60`: `83.9%`** (`n_for_90pct ≈ 73`). Exact `t`/sign-flip power is ~1–2% lower, and `d` is estimated from `n = 20`. `n = 60` clears 80% approximate power on a single pre-registered cohort without optional stopping.

## 3. Deterministic Sign-Flip Inference for `n > 20`

Because exact enumeration of `2^60` sign assignments is intractable, `_extra_r6_pair_contrast` dispatches deterministically by sample size (already implemented and untouched from `v1`):
- **`n <= 20`:** delegates verbatim to `_pair_contrast` (exact `2^n`, bit-identical to `v1`).
- **`n > 20`:** deterministic chunked (`25,000` draws/chunk) Phipson–Smyth Monte Carlo two-sided sign-flip test with **`B = 100,000`** draws and fixed **`seed = 20270101`**: `p_sf_two_sided = (ge + 1) / (B + 1)` (`1.0` when `obs == 0.0`, `NaN` when any difference is non-finite), tagged `p_sf_method = "mc_sign_flip_100000_seed20270101"`. Display `ci95` uses Wald `mean ± 1.96 · SE` (`t_{59,0.975} = 2.001`); no gate reads `ci95`.

## 4. Qualification Gates (`ER6-G1..ER6-G6`, 100% Unchanged)

Identical thresholds to [`SPEC_EXTRA_R6_EGM.md`](SPEC_EXTRA_R6_EGM.md) §2 (`900` `dt = 0.1 ms` main trials + `30` `dt = 0.05 ms` trials on `[17451..17456]` = `930` total trials). Zero threshold relaxation, zero pooling. If any gate fails (including `ER6-G2` at `n = 60`), `v2` is preserved immutably as `PARTIAL_NEGATIVE` and the 10-area `sSTD` mechanism is diagnosed rather than bumping `n` again.

## 5. Known Cosmetic Disclosures (Preserved Verbatim for Zero Drift vs `v1`)

- `V0` schematic footer prints `max_t=30.6 s` (from `ExtraR4Params.max_total_s`), whereas the FourGLO active timeout is `30.7 s` (`16.7 + 14.0 s`).
- `V3` Panel C y-label reads `T[A, n] (t=830)` (inherited from `Lite/Mid/Large R6`), while `egm.T_mat` is recorded at trial end (`n_active = 835`).
