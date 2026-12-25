# Synthesis: Autonomous Discovery Contest 2b (`Fixation-DMS` v2 — Distractor-Resistant WM)

**Date:** 2026-12-24 · **Engine:** pinned `jaxfne==0.5.19`  
**Spec:** [`SPEC_AUTONOMOUS_CONTEST_SWARMS_V1.md`](SPEC_AUTONOMOUS_CONTEST_SWARMS_V1.md)  
**Receipt:** [`results/integrated_city/jdna_contest2b_dms_v2.json`](../../results/integrated_city/jdna_contest2b_dms_v2.json) (`10.13 s`)  
**Ledger:** [`results/integrated_city/contest2b_dms_ledger.jsonl`](../../results/integrated_city/contest2b_dms_ledger.jsonl)  
**Seeds:** Public `[9111, 9112]` (disjoint from v1 `[9101, 9102]` and all forbidden ranges) · Hidden 7 seeds derived from SHA-256 of the closed public ledger (`[9200..9999]`, zero finalists evaluated).

---

## 1. Noncompensatory Standings (`winner = None`, `finalists = []`)

All 7 gates enforced verbatim (`clean_acc >= 0.70`, `dist_acc >= 0.45`, `dist_auc >= 0.75`, `shuf_auc in [0.40, 0.60]`, `mean_rate in [1, 20] Hz`, `scaleup_ff_scale4 < 8.0`, `scaleup_paired_t_scale4 >= 4.0`). Strict parameter bounds enforced (`validate_contest2b_genome`, closing the v1 `da_d1_gate > 1.0` loophole).

| Candidate | Bytes | `#` | Clean Acc | Dist Acc | Dist AUC | Shuf AUC | Overwrite | Carryover | `ScaleN=4` FF | `ScaleN=4` `t` | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `C2B_0_NoWM_Control` | `30` | `1` | `0.188` | `0.000` | `0.369` | `0.492` | `1.000` | `0.378` | `0.87` | `-2.81` | `False` |
| `C2B_1_V1_C5_Baseline` | `48` | `2` | **`1.000`** | `0.000` | `0.625` | `0.477` | `1.000` | `0.378` | `1.00` | `-1.87` | `False` |
| `C2B_2_D1GateOnly_NoWTA` | `61` | `3` | **`1.000`** | `0.000` | `0.625` | `0.490` | `1.000` | `0.378` | `1.02` | `-1.46` | `False` |
| `C2B_3_WTA_V1Physics` | `60` | `3` | **`1.000`** | `0.188` | `0.639` | `0.471` | `0.812` | `0.378` | `1.67` | `+0.71` | `False` |
| `C2B_4_BistableHill_NoAdapt` | `94` | `5` | `0.797` | `0.219` | `0.633` | `0.457` | `0.688` | `0.417` | `1.91` | `+0.83` | `False` |
| `C2B_5_BistableHill_GentleAdapt` | `109` | `6` | `0.938` | `0.188` | `0.639` | `0.471` | `0.812` | `0.378` | `1.87` | `+0.27` | `False` |
| `C2B_6_BistableHill4_StrongAdapt` | `154` | `8` | `0.344` | `0.359` | `0.639` | `0.512` | `0.312` | `0.384` | `3.54` | `+1.78` | `False` |
| `C2B_7_UnbalancedNoise_FanoTrap` | `91` | `3` | **`1.000`** | `0.188` | `0.639` | `0.471` | `0.812` | `0.378` | `1.63` | `+0.56` | `False` |

---

## 2. Analytical & Empirical Obstruction (`0 / 282` Public Exploration Candidates Passed)

Before freezing the 8-candidate roster, **282 physically admissible genomes** were screened strictly on public seeds `[9111, 9112]` (`210` across unmodified v1 physics and cooperative Hill `n=2..4` + gentle adaptation `g_adapt <= 0.30`; `72` testing adaptation-terminated bistable attractors `g_adapt in {0.8, 1.2}`, `tau_adapt_ms in {1800, 2600}`). **Zero cleared all 7 gates.**

1. **Exact tradeoff driven by equal Sample/Distractor input:** Sample `S` and mid-delay Distractor `D` share identical amplitude (`9.5`) and duration (`500 ms`), and the global D1 `input_gate` is clipped to `[0.35, 1.0]` (`clip(..., 0.0, 0.65)`).
   - Weak attractors preserve `clean = 1.000` across trials but are overwritten by `D` (`ovw = 0.812–1.000`, `dist_acc = 0.000–0.188`).
   - Strong attractors resist `D` (`C2B_6` drops `ovw` from `1.000 → 0.312`, lifts `dist_acc` to `0.359`, and `scaleup_paired_t` from `-1.87 → +1.78`) but collapse `clean_acc` to `0.344` by carrying state across the `1000 ms` `ITI + FX` gap with no trial-reset oracle.
2. **Causal temporal bottleneck:** Without an external task-phase signal or trial-boundary reset, the only cue separating Distractor `D` (`500 ms` after `S`) from next-trial Sample `S_{t+1}` (`1000 ms` after `T`) is a `2×` gap ratio.
3. **What genuinely improved:** Adding WTA lateral inhibition (`C2B_3` vs `C2B_2`: `dist_acc 0.000 → 0.188`, `paired_t -1.46 → +0.71`) and cooperative NMDA Hill `n=4` + slow adaptation (`C2B_6`: `ovw 1.000 → 0.312`, `dist_acc 0.000 → 0.359`, `paired_t -1.87 → +1.78`) produced monotonic, mechanistically interpretable gains without cheating.
4. **Qualitative species bridge check:** `mouse`, `macaque`, and `human` `PseudoGenome` scaffolds (`jomission/integrated/jdna_species.py`) replayed deterministically (`deterministic_replay_ok = True`, tagged `qualitative_laminar_scaffold = True`).

## 3. Limitations & Next Step (Contest 2c)

- This harness models a **rate-level 4-channel working-memory circuit** (not yet full spiking `fractal_jdna` at depths `4..14`).
- No gates were lowered and `winner = None` is preserved verbatim.
- Solving genuine distractor-resistant DMS without an oracle requires either (a) a **dedicated Go/Test-triggered clearing signal** (biologically, motor/response-period inhibition or basal-ganglia reset after Test `T`), (b) **distinct salience/context encoding** between `Sample` and `Distractor`, or (c) **activity-silent STSP synaptic reinstatement** cued at Test onset rather than persistent late-delay firing alone.
