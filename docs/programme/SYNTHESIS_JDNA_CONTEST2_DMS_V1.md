# Synthesis: Autonomous Discovery Contest 2 (`Fixation-DMS` + `DA D1`)

**Date:** 2026-12-24 · **Engine:** pinned `jaxfne==0.5.19`  
**Spec:** [`SPEC_AUTONOMOUS_CONTEST_SWARMS_V1.md`](SPEC_AUTONOMOUS_CONTEST_SWARMS_V1.md)  
**Receipt:** [`results/integrated_city/jdna_contest2_dms_v1.json`](../../results/integrated_city/jdna_contest2_dms_v1.json) (`12.22 s`)  
**Ledger:** [`results/integrated_city/contest2_dms_ledger.jsonl`](../../results/integrated_city/contest2_dms_ledger.jsonl)  
**Seeds:** Public `[9101, 9102]` · Hidden 7 seeds derived from SHA-256 of closed public ledger (`[9200..9999]`)

## Verbatim Standings (`winner = None`, `finalists = []`)

| Candidate | Bytes | `#` | Clean Acc | Dist Acc | Dist AUC | Shuf AUC | `ScaleN=4` FF | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `C0_NoWM_Control` | `75` | `2` | `0.188` | `0.000` | `0.252` | `0.418` | `0.86` | `False` |
| `C1_NMDA_Only` | `94` | `3` | **`1.000`** | `0.000` | `0.594` | `0.477` | `1.23` | `False` |
| `C2_NMDA_STF_Base` | `111` | `4` | **`1.000`** | `0.000` | `0.594` | `0.451` | `1.04` | `False` |
| `C3_NMDA_STF_DA_UniformInh` | `98` | `3` | **`1.000`** | `0.000` | `0.594` | `0.453` | `1.27` | `False` |
| `C4_NMDA_STF_DA_SelectiveRec` | `150` | `6` | **`1.000`** | `0.000` | `0.594` | `0.467` | `1.01` | `False` |
| `C5_Compact_ScaleBalanced_STF` | `48` | `2` | **`1.000`** | `0.000` | `0.594` | `0.453` | `1.04` | `False` |

## Diagnostic Takeaway (Noncompensatory Gate Working as Intended)
- All NMDA candidates (`C1–C5`) solved **clean working memory (`1.000`)** and the **`d -> d+2` scale-up Fano-factor gate (`FF = 1.01–1.27 < 8.0`)** with unbiased shuffled nulls (`0.451–0.477`).
- Every candidate **failed distractor-overwrite resistance (`dist_acc = 0.000`, `dist_auc = 0.594 < 0.75`)** because the soft `input_gate` floor (`1 - 0.85 * 0.65 = 0.4475`) still allowed the mid-delay distractor (`9.5 * 0.4475 = 4.25`) to overwrite the decaying sample representation right before late delay.
- **No gates were lowered**; `winner = None` is preserved verbatim. Next iteration (Contest 2b) requires a genuine **bistable attractor / synaptic silent-memory reinstatement** mechanism rather than a soft scalar input gate.
