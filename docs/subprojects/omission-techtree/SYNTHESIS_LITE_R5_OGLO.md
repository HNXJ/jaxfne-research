# Synthesis: Tier 1 `Lite` — Rung 5 (`fixation oglo`)

**Date:** 2026-12-29  
**Author:** HN  
**Verdict:** **`QUALIFIED`** — Lineage `v9` (`n = 20`, fresh disjoint seeds `[14301..14320]`, **`10/10` noncompensatory gate keys `True`**, **`270/270` completed trials with `0` aborts**, zero waivers, zero gate relaxations; `v1–v8` negative receipts preserved verbatim).  
**Primary receipt:** `works/fixation-oglo/data/techtree_lite_r5_oglo_v9.json` (`sha256: 1b66fedfed2219b94fd77cc88bceaaf646c76abfba41d94514874c922ed4d31a`, `200660` bytes, `elapsed_s = 679.8 s`, CPU `jaxfne==0.5.19`)  
**Specification:** [`SPEC_LITE_R5_OGLO.md`](SPEC_LITE_R5_OGLO.md) (§1–§11)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle omission/stimulus/identity/slot/condition flags · continuous non-reset `state` carry · locked confirmatory ranges untouched.  
**Post-execution critic:** `c4bb2cde` (`VERDICT: ACCEPT`, `97/100`; `0` P0, `0` P1; P2-1 & P2-2 fixed before push; P2-3 `V0` shorthand disclosed below).

---

## 1. Key Mechanistic Discovery From Refusing to Waive `v4`

Refusing to waive `v4`'s single `NoStim p_temp = 0.0606` miss exposed **two genuine physical defects** hidden inside the initial `v1–v4` formulation, both repaired with strictly causal `PFC(M)`-local operators (zero new state variables, zero oracle flags, exact `0.0` R4 parity at `g_om_pA = 0.0`):

1. **Un-entrained tempo kicks (`c_ent` gate, `v5–v6`):** An isolated spontaneous `PFC(M)` burst near `P4` in `NoStim` kicked `z_osc` in phase even while the Hebbian tempo weights `w_osc` stayed near uniform `1/K = 0.20`. Gating `p_temp` by `c_ent = clip((max(w_osc) - 1/K - 0.05) / 0.05, 0, 1)` suppressed `NoStim p_temp` from `0.0606` (`v4`) to **`0.0060`** (`v9`, `10×` margin below `< 0.05`) and `Jitter` to **`0.0195`**.
2. **Hidden present-tone omission leak (`s_veto` gate, `v7–v9`):** In `v4`, **`AAAA_std` (where `P4 = A` IS present) received `I_om_A = 110.21 pA` — `1.65×` MORE omission current than actual `AAAA_omit` (`66.75 pA`)**, because `sSTD`-depressed `y_any_prev ≈ 0.31` failed to veto `e_om` on present tones. Replacing `(1 - y_any_prev)` with causal `s_veto = clip(1.0 - 4.0 * max(y_any_prev, y_env[0] + y_env[1]), 0, 1)` (paired with `e_om_thr = 0.05, g_om_pA = 600.0 pA`) crushed fake `AAAA_std` omission current by **`8.8×`** to **`12.58 pA`**, restored strong omission currents (`AAAA_omit = 103.92 pA` mean / `168.51 pA` peak; `AAAB_omit = 119.07 pA` mean / `192.23 pA` peak — both strictly `< stim_pA = 220.0 pA`), boosted `R4 PFC(AAAA_dev - AAAA_std)` to **`+4.72 Hz` (`19/20, p = 0.000046`)**, and achieved `0` aborts across all `270/270` `v9` trials (`240` at `dt = 0.1 ms` + `30` at `dt = 0.05 ms`).

---

## 2. Lineage `v9` Qualification Results (`n = 20`, `[14301..14320]`)

All 10 noncompensatory gate keys passed (`passed = true`):

| Gate | Status | Key Observed Values |
|---|---|---|
| `R5-G1` | **PASS** | `g_om_pA = 0.0` vs R4 `v2`: all diffs **`0.0`**; `eph_cross_area_edges = 0`; `total_aborts = 0`; `all_psth_complete = true`; `max_pre_p4_leak_hz = 0.0` |
| `R5-G2` | **PASS** | `all_finite = true`; `NoStim` E drift `V1 = -0.003`, `V4 = +0.001`, `PFC = -0.028 Hz`; `NoStim p_temp = 0.0060` (`< 0.05`); `NoStim e_om = [0.0, 0.0]` |
| `R5-G3` | **PASS** | `20/20` complete in all `12/12` conditions (`240/240` trials, `0` aborts) |
| `R5-G4a` | **PASS** | `p_temp`: `AAAA_omit = 0.460`, `AAAB_omit = 0.397`, `Jitter = 0.020`, `CoOmit = 0.068`, `NoStim = 0.006` |
| `R5-G4b` | **PASS** | All `6/6` omission vs control & `V1` silence contrasts `p <= 0.00178` (table below) |
| `R5-G4c` | **PASS** | `id_bias`: `AAAA_omit = +7.45 Hz`, `AAAB_omit = -9.38 Hz`, `id_flip = +16.82 Hz` (`19/20, p = 0.0000095`); `C0` collapses `id_flip` to `0.00 Hz` (individual `C0` biases `-0.10 Hz`) |
| `R5-G4d` | **PASS** | R4 compat `[805..813)`: `V1 dev - std = +1.31 Hz` (`18/20, p = 0.00063`), `PFC dev - std = +4.72 Hz` (`19/20, p = 0.000046`) |
| `R5-G5` | **PASS** | `dt = 0.05 ms` (`n = 6`, `[14301..14306]`): `30/30` complete, `0` aborts, `max_cell_rate = 12.74 Hz`, `PFC(AAAA_omit - NoStim) = +3.67 Hz`, `id_flip = +22.40 Hz`; repeat-run (`14301`) `max_rel_diff = 0.0` |
| `R5-G6` | **PASS** | `V0–V3` PNGs generated (repo-relative paths) & visually inspected; `empirical_omission_data_accessed = false` |

### Paired Scientific Contrasts (`n = 20`, exact `2^20` two-sided sign-flip `p_sf`, 95% CI uses `z = 1.96`)

| Contrast | Mean | 95% CI | `n_pos` | Exact `p_sf` |
|---|---:|---:|---:|---:|
| `p_temp(AAAA_omit - Jitter)` | `+0.440` | `[+0.328, +0.553]` | `20/20` | `0.000002` |
| `p_temp(AAAA_omit - CoOmit)` | `+0.392` | `[+0.258, +0.526]` | `19/20` | `0.000040` |
| `PFC(AAAA_omit - NoStim)` | `+3.229 Hz` | `[+1.876, +4.582]` | `16/20` | `0.000275` |
| `PFC(AAAB_omit - NoStim)` | `+2.743 Hz` | `[+1.489, +3.997]` | `16/20` | `0.000690` |
| `PFC(AAAA_omit - Jitter)` | `+4.123 Hz` | `[+2.664, +5.582]` | `18/20` | `0.000032` |
| `PFC(AAAA_omit - CoOmit)` | `+3.038 Hz` | `[+1.438, +4.638]` | `15/20` | `0.001780` |
| `V1(AAAA_dev - AAAA_omit)` | `+2.049 Hz` | `[+1.375, +2.722]` | `19/20` | `0.000046` |
| `V1(AAAA_std - AAAA_omit)` | `+2.170 Hz` | `[+1.488, +2.852]` | `20/20` | `0.000004` |
| `id_flip(AAAA_omit - AAAB_omit)` | `+16.823 Hz` | `[+11.865, +21.781]` | `19/20` | `0.000010` |
| `PFC(AAAA_omit - C0)` | `+3.429 Hz` | `[+2.149, +4.708]` | `19/20` | `0.000051` |
| `PFC(AAAB_omit - C0)` | `+3.498 Hz` | `[+2.171, +4.825]` | `17/20` | `0.000240` |
| `id_flip(Full - C0)` | `+16.823 Hz` | `[+12.036, +21.609]` | `19/20` | `0.000008` |
| `R4 V1(dev - std) [805..813)` | `+1.311 Hz` | `[+0.715, +1.907]` | `18/20` | `0.000633` |
| `R4 PFC(dev - std) [805..813)` | `+4.722 Hz` | `[+3.298, +6.146]` | `19/20` | `0.000046` |
| `PFC(AAAA_omit - AAA__std)*` | `+1.424 Hz` | `[+0.314, +2.533]` | `14/20` | `0.023067` |
| `PFC(AAA__std - Alpha0)*` | `+2.413 Hz` | `[+1.153, +3.674]` | `16/20` | `0.001816` |
| `PFC(AAAA_omit - Alpha0)*` | `+0.781 Hz` | `[-1.424, +2.986]` | `11/20` | `0.497299` |

`*` Un-gated diagnostic/boundary contrasts reported verbatim.

### Visualizations (`V0–V3`)
- `V0`: `docs/subprojects/omission-techtree/figures/lite_r5_v0_schematic.png` (note: bottom equation text retains shorthand `(1-y_any_prev)`; exact `v9` code executes `s_veto` per `SPEC_LITE_R5_OGLO.md` §9)
- `V1`: `docs/subprojects/omission-techtree/figures/lite_r5_v1_spont_raster.png` (`seed = 14301`, `max = 13.0 Hz`, `v_corr = 0.1959`)
- `V2`: `docs/subprojects/omission-techtree/figures/lite_r5_v2_closed_loop.png` (`seed = 14301`, `0` aborts, continuous `20 s` hold)
- `V3`: `docs/subprojects/omission-techtree/figures/lite_r5_v3_atlas.png` (`n = 20` summary atlas)

---

## 3. Preserved Negative Lineages (`v1–v8`, 130 Disjoint Seeds) & 9-Lineage Ephaptic Replication

Every failed lineage receipt is preserved verbatim on disk with `passed = false`:

| Lineage | Seeds (`n`) | Gates | Aborts | `NoStim p_temp` | Key Outcome / Failure Reason | Ephaptic `AAA__std` (`n_pos`, `p_sf`) |
|---|---|---:|---:|---:|---|---|
| `v1` | `[14171..14180]` (10) | `9/10` | `0` (`dt005`: 1) | `0.0439` | `g_om = 400`, `1/15` `dt=0.05` abort (`14172`) | `+3.420 Hz` (`7/10`, `0.0449`) |
| `v2` | `[14181..14190]` (10) | `5/10` | `1` | `0.0428` | `g_om = 300`, underpowered `PFC(AAAA_omit)` | `+4.080 Hz` (`10/10`, `0.0020`) |
| `v3` | `[14191..14200]` (10) | `7/10` | `0` | `0.0057` | `e_om_thr = 0.15, g_om = 480`, `n=10` power | `+3.455 Hz` (`9/10`, `0.0059`) |
| `v4` | `[14201..14220]` (20) | `7/10` | `0` | `0.0606` | `14/14` contrasts `p<=0.02965`; sole miss `NoStim p_temp` | `+3.854 Hz` (`17/20`, `0.00027`) |
| `v5` | `[14221..14240]` (20) | `6/10` | `0` | `0.0000` | `c_ent(0.09,0.10)` clipped `AAAB_omit` (`I_om_B = 71.4 pA`) | `+2.500 Hz` (`15/20`, `0.0144`) |
| `v6` | `[14241..14260]` (20) | `3/10` | `3` | `0.0184` | `c_ent(0.05,0.05)`, 1 pre-`P4` abort seed, `dt005` `-0.41 Hz` | `+3.924 Hz` (`19/20`, `0.00003`) |
| `v7` | `[14261..14280]` (20) | `8/10` | `0` | `0.0056` | `s_veto(4.0,0.05)`, sole miss `AAAB-NS p = 0.0735` | `+3.247 Hz` (`16/20`, `0.00067`) |
| `v8` | `[14281..14300]` (20) | `9/10` | `0` | `0.0118` | `g_om = 600`, `14/14` `p<=0.00759`; `dt005` `n=3` outlier | `+3.142 Hz` (`16/20`, `0.00023`) |
| **`v9`** | **`[14301..14320]` (20)** | **`10/10`** | **`0`** | **`0.0060`** | **QUALIFIED: exact `v8` physics + `dt=0.05` `n=6` (`30/30` 0 aborts)** | **`+2.413 Hz` (`16/20`, `0.00182`)** |

**9-for-9 independent ephaptic replication across `150` disjoint seeds:** `PFC(AAA__std - Alpha0)` was positive in **`125/150` (`83.3%`)** seeds and statistically significant (`p_sf <= 0.0449`) in **all `9/9`** independent cohorts (`+2.41` to `+4.08 Hz`).

---

## 4. Mechanistic Boundary Handoff to Lite Rung 6 (`fixation fourglo`)

Lite R5 `v9` establishes tempo-entrained, identity-selective omission responses on 4-item sequences without oracle flags, and shows `PFC(AAAA_omit - AAA__std) = +1.424 Hz` (`14/20, p = 0.023`) via `c_ent`/`s_veto` modulation—not yet via an explicit 3-vs-4 sequence-length / chunk-termination representation. **Lite Rung 6 (`fixation fourglo`)** is now `READY_NEXT` to build and qualify four-stimulus `GLO` sequence structure on top of this frozen `v9` substrate.
