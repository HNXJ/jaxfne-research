# Synthesis: Contest 4B — Stationary Decorrelated Multi-Region Fractal JDNA Brains (v2)

**Date:** 2026-12-25  
**Author:** HN (Round 2 Lane 1 inside isolated worktree `wt_r2_c4b`, base `564288ca`)  
**Engine:** `jaxfne==0.5.19` (`jaxfne.experimental_hpc.fractal_jdna`, `ADEX_CELL_TYPE_DEFAULTS` keys `E`, `PV`, `SOM`, `VIP`)  
**Parent lineage:** `jdna_contest4_fractal_brains_v1` (`results/integrated_city/jdna_contest4_fractal_brains_v1.json`, left untouched)  
**Receipt:** `results/integrated_city/jdna_contest4b_fractal_brains_v2.json` (`empirical_omission_data_accessed: false`)  
**Ledger:** `results/integrated_city/contest4b_fractal_ledger.jsonl`  
**Seed firewall:** `CONTEST4B_PUBLIC_SEEDS = [10401, 10402]` (all seeds `< 10400` raise `RuntimeError`). Seven hidden seeds derived from SHA-256 of the frozen public ledger: `[10473, 10471, 10466, 10461, 10429, 10439, 10442]`.

## Protocol Delta (Single Lineage Edge vs Contest 4 v1)

- `sim_ms`: `350.0 -> 750.0` ms
- `warmup_ms`: `50.0 -> 300.0` ms (`bin_ms = 50.0` ms → **9 stationary bins** per seed in `300..750 ms`)
- Diagnostic early window `50..300 ms` (5 bins) logged alongside stationary `300..750 ms` and full 15-bin profiles.
- Exact same **6 unrelaxed noncompensatory gates** imported from `jomission/integrated/fractal_contest4.py` (`FROZEN_GATES`).
- Exact same **6 candidates** (`F0..F5`) reused from `build_contest4_candidates()` with zero post-hoc retuning.

## Verdict

**HYPOTHESIS CONFIRMED / HONEST CONTEST NEGATIVE (`winner = None`).**

1. Extending warmup from `50 ms` to `300 ms` **eliminated the 20–100× Fano-factor blowup** diagnosed in Contest 4 v1 across every candidate and all three species:
   - Early transient window (`50..300 ms`): `FF_early = 25.6..134.9` (linear `~2×` scaling with `N` from the AdEx `w = 0` adaptation ramp).
   - Stationary window (`300..750 ms`): `FF_stat = 0.485..5.129` (deeply below the `15.0` ceiling).
2. **Public round (`[10401, 10402]`):** Two candidates passed all **6/6** gates — `F2_Balanced_AI_FastPV` (`1643 B`) and `F5_Balanced_Dense_LocalPV_SOM` (`1650 B`). `F0_v1_Baseline_NegCtrl` failed **2/6** gates (`decorrelated_fano_scaling` and `8region_d5_compression`) as expected.
3. **Hidden round (7 fresh SHA-256 seeds `[10473, 10471, 10466, 10461, 10429, 10439, 10442]`):** Under the frozen tie-breaker (smallest genome bytes among public passers), only `F2_Balanced_AI_FastPV` (`1643 B`) was promoted. It passed **5/6** gates — mouse (`1.233 -> 1.420, ×1.152`) and macaque (`1.259 -> 1.246, ×0.990`) both passed, while human failed Gate 5's ratio threshold (`0.970 -> 1.653, ×1.705 > 1.40`) despite absolute stationary `FF_stat = 1.653 << 15.0`. Therefore **`winner = None`**.

## Frozen Public Results (`[10401, 10402]`, `sim_ms=750`, `warmup_ms=300`)

| Candidate | Bytes | Gates | Mouse `E` (d3→d4 Hz) | Mouse `FF_stat` (d3→d4, ×ratio) | Mouse `FF_early` | Macaque `FF_stat` (d3→d4, ×ratio) | Macaque `FF_early` | Human `FF_stat` (d3→d4, ×ratio) | Human `FF_early` | 8-reg `d=5` B/syn (mou/mac/hum) |
|---|---:|---:|---|---|---|---|---|---|---|---|
| `F0_v1_Baseline_NegCtrl` | 1533 | 4/6 | 5.49→5.50 | 0.84→1.62 (×1.925) | 66.3→134.9 | 2.45→5.13 (×2.096) | 30.1→59.2 | 2.65→4.82 (×1.821) | 25.6→51.4 | 0.2395 / 0.3327 / 0.4839 |
| `F1_HighPoisson_LowDC_Het` | 1648 | 5/6 | 2.43→2.45 | 1.00→1.29 (×1.282) | 47.8→99.1 | 1.31→0.99 (×0.754) | 36.8→77.7 | 0.83→1.31 (×1.579) | 48.0→98.7 | **0.0255 / 0.0276 / 0.0365** |
| `F2_Balanced_AI_FastPV` | **1643** | **6/6** | 2.17→2.22 | 2.53→1.59 (×0.628) | 30.3→62.4 | 1.09→1.21 (×1.108) | 26.9→53.7 | 1.90→1.42 (×0.746) | 27.1→50.1 | **0.0254 / 0.0275 / 0.0364** |
| `F3_StrongDecorrel_PV_Jitter28` | 1651 | 5/6 | 2.38→2.35 | 1.44→1.64 (×1.140) | 35.0→69.2 | 1.61→2.28 (×1.413) | 29.4→57.2 | 1.32→2.72 (×2.063) | 27.1→50.3 | **0.0255 / 0.0276 / 0.0366** |
| `F4_UltraAI_SparseWeakEE` | 1648 | 5/6 | 3.91→3.91 | 1.56→2.66 (×1.707) | 56.2→109.6 | 1.42→2.14 (×1.508) | 50.4→96.8 | 1.06→1.59 (×1.510) | 45.0→87.2 | **0.0255 / 0.0276 / 0.0365** |
| `F5_Balanced_Dense_LocalPV_SOM` | 1650 | **6/6** | 3.33→3.35 | 0.72→0.80 (×1.112) | 61.4→125.3 | 0.67→0.86 (×1.291) | 52.8→106.0 | 0.48→0.64 (×1.330) | 49.4→99.3 | **0.0194 / 0.0214 / 0.0238** |

PV rates (public d3→d4 Hz): `F0` 22.3–23.0, `F1` 6.6–7.8, `F2` 6.3–7.3, `F3` 5.8–6.5, `F4` 9.5–10.3, `F5` 10.7–11.6 (all ≥ 3.0 Hz). All 6 candidates passed `within_region_invariance`, `zero_overflows_and_finite`, `physiological_rates`, and `rate_invariance_across_depth`.

## Hidden Round Results (`F2_Balanced_AI_FastPV`, 7 SHA-256 Seeds `[10473, 10471, 10466, 10461, 10429, 10439, 10442]`)

| Species | `E` rate (d3→d4 Hz) | `PV` rate (d3→d4 Hz) | `FF_stat` (d3→d4) | `FF_stat` ratio | `FF_early` (d3→d4) | Gate 5 |
|---|---|---|---|---:|---|---|
| Mouse | 2.210→2.213 | 6.968→6.905 | 1.233→1.420 | **1.152** | 34.591→68.876 | PASS |
| Macaque | 2.158→2.139 | 6.196→6.344 | 1.259→1.246 | **0.990** | 29.480→59.880 | PASS |
| Human | 2.309→2.296 | 6.047→6.195 | 0.970→1.653 | **1.705** | 27.160→56.266 | **FAIL** (`> 1.40`) |

Pooled across all 63 `(seed, bin)` observations in the hidden round (`7 × 9` stationary bins): mouse `1.279→1.447` (`×1.132`), macaque `1.395→1.310` (`×0.939`), human `1.014→1.687` (`×1.663`) — confirming the human ratio > 1.40 is **not** solely a per-seed averaging artifact.

## Interpretation & Next Step (Contest 4C Recommendation)

- The Contest 4 v1 diagnosis (`w=0` AdEx adaptation ramp) is **definitively confirmed**: separating early (`50..300 ms`) from stationary (`300..750 ms`) reduces `FF` by **23.4–48.5×** on `F2` hidden seeds (`9.7–12.3×` on `F0` macaque/human, up to `123–157×` on `F5` d4 mouse/human).
- `F2_Balanced_AI_FastPV`'s hidden-round failure on human is driven by the `FF_stat(d4)/FF_stat(d3)` ratio when `FF_stat(d3)` sits near `1.0` (`0.970`) with only 9 bins per seed (including one high-variance outlier seed: `3.268` at d4 vs `2.573` at d3), while absolute `FF_stat(d4) = 1.653` is ~9× below the `15.0` ceiling.
- `F5_Balanced_Dense_LocalPV_SOM` (`1650 B`, 7 B larger than `F2`) was **not** promoted under the frozen smallest-bytes tie-breaker, yet it achieved the lowest stationary Fano factors across all 3 species (`0.485..0.861`) and the strongest 8-region `d=5` compression (`0.0194 / 0.0214 / 0.0238 B/syn`). A pre-registered Contest 4C (fresh seeds `>= 10700`, longer stationary window for tighter `FF` ratio CI, and promoting `F5`) is recommended as the follow-up.
