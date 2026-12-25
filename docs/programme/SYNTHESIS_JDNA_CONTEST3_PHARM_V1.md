# Synthesis: Autonomous Discovery Contest 3 (`Ketamine` Disinhibition & 4-Modality Pharmacology)

**Date:** 2026-12-24 · **Engine:** pinned `jaxfne==0.5.19`  
**Receipt:** [`results/integrated_city/jdna_contest3_pharm_v1.json`](../../results/integrated_city/jdna_contest3_pharm_v1.json) (`47.49 s`)  
**Ledger:** [`results/integrated_city/contest3_pharm_ledger.jsonl`](../../results/integrated_city/contest3_pharm_ledger.jsonl)  
**Seeds:** Public `[9501, 9502]` · Hidden 7 seeds derived from SHA-256 of closed public ledger (`[9600..9699]`)

## Verbatim Standings (`winner = None`, `finalists = []`)

| Candidate | Bytes | `E_base` | `PV_base` | `ΔE_Prop` | `ΔE_KetSub` | `ΔE_KetAnes` | `ΔE_ACh` | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `P0_CityV1_WeakNMDA_NegCtrl` | `106` | `3.32` | `28.21` | `-3.32` | `+0.50` | `+0.30` | `+13.38` | `False` |
| `P1_CityV2_WeakPVE_NegCtrl` | `107` | `8.82` | `12.79` | `-3.04` | `+0.75` | `+1.05` | `+7.75` | `False` |
| `P2_EPV_Disinhib_NMDA` | `106` | `7.27` | `24.36` | **`-2.73`** | **`+1.52`** | `+2.68` | **`+2.54`** | `False` |
| `P3_Strong_PV_TCRE_Balanced` | `107` | `6.45` | `25.29` | `-1.93` | **`+1.36`** | **`+1.63`** | **`+2.77`** | `False` |
| `P4_Compact_KetProp_Minimal` | `89` | `6.75` | `22.86` | **`-2.04`** | **`+2.02`** | `+2.66` | **`+3.36`** | `False` |

## Key Scientific Finding
- **First subanesthetic Ketamine disinhibition achieved:** Adding realistic `E→PV` NMDA dominance drove `ΔE_KetSub` from `−0.66 Hz` (City v2) up to **`+1.36 .. +2.02 Hz`** across `P2–P4` while keeping calm baseline rates (`6.45–7.27 Hz`), Propofol suppression (`-1.93 .. -2.73 Hz`), ACh enhancement (`+2.54 .. +3.36 Hz`), and all physics invariants green.
- **Exact remaining gap (preserved verbatim):** Balancing `E→E` NMDA (`1.65–1.95`) closed the subanesthetic-minus-anesthetic gap from `+2.98 Hz` down to **`0.27 Hz`** in `P3` (`+1.36` vs `+1.63 Hz`), just short of the noncompensatory inverted-U turnover (`ΔE_KetSub > ΔE_KetAnes`). `winner = None` preserved verbatim.
