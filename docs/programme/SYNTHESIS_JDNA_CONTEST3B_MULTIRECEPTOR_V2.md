# Synthesis: Autonomous Discovery Contest 3B (Multi-Receptor Pharmacology & Ketamine Inverted-U v2)

**Date:** 2026-12-24 · **Owner:** HN · **Engine:** pinned `jaxfne==0.5.19`  
**Receipt:** [`results/integrated_city/jdna_contest3b_pharm_v2.json`](../../results/integrated_city/jdna_contest3b_pharm_v2.json) (`243.71 s`)  
**Ledger:** [`results/integrated_city/contest3b_pharm_ledger.jsonl`](../../results/integrated_city/contest3b_pharm_ledger.jsonl)  
**Seeds:** Public `[10201, 10202]` · Hidden 7 SHA-256 hash-derived seeds `[10249, 10274, 10269, 10299, 10289, 10210, 10278]` (`[10210..10299]`; seed firewall forbids `< 10000`)  
**Empirical omission data accessed:** `false`

## Verbatim Standings (`winner = P5_Compact_HighEE`, `110 B`, 8/8 Hidden Pass)

| Round | Candidate | Bytes | `E_base` | `PV_base` | `ΔE_Prop` | `ΔE_KetSub` | `ΔE_KetAnes` | `Ket gap` | `γ_sub` (`V^2`) | `γ_anes` (`V^2`) | `ΔE_ACh` | `ΔE_5HT2A` | `ΔE_5HT1A` | `ΔE_GABAB` | `ΔE_AMPA` | Pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Public | `P0_C3V1_Carryover_Ctrl` | `157` | `7.07` | `29.64` | `-2.29` | `+2.05` | `+2.96` | `-0.91` | `5.21e-15` | `3.84e-15` | `+2.13` | `+2.11` | `-2.73` | `-2.05` | `+2.16` | `False` |
| Public | `P1_HighEE_NMDA_NoSat` | `156` | `4.21` | `10.64` | `-2.05` | `+0.57` | `-0.48` | `+1.05` | `1.81e-15` | `1.01e-15` | `+3.55` | `+2.98` | `-4.21` | `-1.16` | `+3.68` | `True` |
| Public | `P2_HighEE_WarmBase` | `155` | `6.38` | `23.00` | `-2.80` | `+1.46` | `+0.04` | `+1.43` | `4.26e-15` | `3.29e-15` | `+2.27` | `+1.70` | `-6.38` | `-3.20` | `+2.16` | `True` |
| Public | `P3_HighEE_StrongApical` | `156` | `5.23` | `17.50` | `-2.43` | `+1.48` | `-0.23` | `+1.71` | `3.54e-15` | `2.45e-15` | `+2.45` | `+2.70` | `-5.23` | `-1.96` | `+2.52` | `True` |
| Public | `P4_HighEE_Balanced_TCRE` | `155` | `6.50` | `22.07` | `-3.05` | `+1.61` | `+0.79` | `+0.82` | `4.79e-15` | `3.73e-15` | `+2.71` | `+2.57` | `-6.50` | `-1.20` | `+1.71` | `True` |
| Public | `P5_Compact_HighEE` | `110` | `5.45` | `17.36` | `-2.20` | `+1.70` | `+0.38` | `+1.32` | `4.05e-15` | `3.08e-15` | `+2.95` | `+2.57` | `-5.45` | `-1.82` | `+2.73` | `True` |
| **Hidden (7)** | **`P5_Compact_HighEE`** | **`110`** | **`5.48`** | **`17.33`** | **`-2.50`** | **`+1.45`** | **`+0.57`** | **`+0.88`** | **`3.70e-15`** | **`2.62e-15`** | **`+3.18`** | **`+2.54`** | **`-5.48`** | **`-2.02`** | **`+2.84`** | **`True`** |

## Frozen 8 Noncompensatory Gates (Unchanged Before & After Runs)

1. `physics_and_pk`: Kirchhoff `0.0 < 1e-12`, Sarvas radial MEG ratio `0.0 < 1e-15`, Parseval `4.07e-16 < 1e-4` (hidden), PK mass balance `2.44e-15 < 1e-13`, all 11 receptor constructors exact zero-dose `== 0.0`.
2. `calm_baseline`: `4.0 <= E_base <= 18.0 Hz` and `PV_base >= 8.0 Hz`.
3. `propofol_suppression`: `ΔE_prop <= -2.0 Hz`.
4. `ketamine_inverted_u_rate`: `ΔE_ket_sub > +0.5 Hz` and `ΔE_ket_sub > ΔE_ket_anes + 0.5 Hz`.
5. `ketamine_inverted_u_gamma`: `LFP_gamma_ket_sub > LFP_gamma_ket_anes`.
6. `ach_enhancement`: `ΔE_ach > +0.5 Hz`.
7. `serotonin_bidirectional`: `ΔE_5ht2a > +0.5 Hz` and `ΔE_5ht1a < -0.5 Hz`.
8. `multi_receptor_panel`: `DA_opt_nmda (1.45) > DA_excess_nmda (1.00)`, `NE_opt_net_gain (1.211) > NE_excess_net_gain (1.000)`, `ΔE_gabab < -0.5 Hz`, `ΔE_ampakine > +0.5 Hz`.

## Key Scientific Findings

- **Ketamine inverted-U closed on both rate and LFP gamma:** Boosting pyramidal dendritic/recurrent NMDA (`k_nmda_ee = 3.40..3.80`) relative to the Contest 3 v1 carryover control (`k_nmda_ee = 1.95`, which still failed with `gap = -0.91 Hz`) inverted the dose-response curve cleanly across all 5 candidates (`P1..P5`, public `gap = +0.82..+1.71 Hz`) and generalized to 7 hash-derived hidden seeds in `P5_Compact_HighEE` (`dKetSub = +1.45 Hz`, `dKetAnes = +0.57 Hz`, `gap = +0.88 Hz`, `γ_sub = 3.70e-15 > γ_anes = 2.62e-15`).
- **11 receptor constructors & exact PK mass conservation:** `jomission/integrated/receptors_v2.py` adds `ExtendedReceptorModulation` (leaving `pharmacology.py` untouched) with exact zero-dose identity (`0.0`) across `propofol_v2`, `ketamine_v2`, `ach_v2`, `da_v2`, `serotonin_5ht2a`, `serotonin_5ht1a`, `norepinephrine_ne`, `gabab_baclofen`, `ampakine`, `hcn_ih_blocker`, and `endocannabinoid_cb1`. The `float64` bolus+infusion PK/PD trajectory (`integrator="exp"` with virtual elimination sink) achieved `relative_mass_balance_error = 2.44e-15` (peak `c_effect = 7.49` at `t = 36.0 s`, total input mass `70.0`, retained `38.86`, eliminated `31.14`).
- **Mechanistic AMPAkine finding:** In earlier runs (before wiring `g_ampa` to feedforward L4/TC AMPA input), `AMPAkine` paradoxically suppressed E firing (`-1.52..-2.46 Hz`) because prolonging shared `s_a` recruited PV feedback (`k_epv=0.72..0.74`) and M-current adaptation faster than recurrent E->E AMPA excited E. Separating the pyramidal `s_a_e` trace and scaling feedforward L4/TC AMPA input by `g_ampa` (exact identity at `g_ampa == 1.0`, zero effect on any other drug) resolved the artifact (`dAMPA = +1.71..+3.68 Hz` public, `+2.84 Hz` hidden).

## Qualifications & Known Limitations (Independent Critic Audit)

- **`5-HT1A` population silencing:** Every passing candidate (`P1..P5`, including `P5_Compact_HighEE` on the 7 hidden seeds) drives excitatory firing to exact `0.0 Hz` under `Serotonin_5HT1A_1p0` (`ΔE_5ht1a == -E_base`), whereas `P0` (`g_girk_scale = 0.25`) stays active at `4.34 Hz`. The frozen Contest 3B receipt is preserved untouched; any future Contest 3C lineage should add a non-collapse floor gate (e.g., `E_5ht1a >= 0.5 Hz`).
- **Hidden-seed Ketamine LFP gamma vs baseline:** On the 7 hidden seeds, `P5_Compact_HighEE` satisfies Gate 5 (`γ_sub = 3.701e-15 > γ_anes = 2.618e-15 V^2`), though `γ_sub` sits slightly below baseline (`3.891e-15 V^2`), unlike the public-seed peak (`3.735e-15 -> 4.047e-15 -> 3.078e-15 V^2`).
- **Static `DA` / `NE` constructor checks:** In Gate 8 (`multi_receptor_panel`), `DA_opt_nmda > DA_excess_nmda` (`1.45 > 1.00`) and `NE_opt_net_gain > NE_excess_net_gain` (`1.2109 > 1.0004`) verify the receptor constructors directly and are independent of the simulated column genome.
