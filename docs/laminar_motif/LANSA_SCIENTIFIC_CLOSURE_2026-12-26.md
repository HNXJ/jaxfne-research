# LANSA: what can still be resolved, what cannot, and what the paper should say

2026-12-26, for HN. Text examined: the reviewed v6.1 (`fc99b63e`). The manuscript is not changed; proposed text is in section 5. The network check (`P21`) is still running, and section 2 says what waits for it.

A first draft of this report was rejected by an independent review. It said that the alpha/beta reversal belongs to one geometry and that ending dendrites at the pia makes the profile positive in every geometry. Both statements were too strong. This version replaces it.

## Result

1. **In this model the deep alpha/beta profile depends first on the reference.** Uncoupled sources without a reference give no deep profile: the median `r_ab` is below zero in all 24 arms tested, and at most 15% of geometries in any arm are positive. With the pial reference and the softened point operator it is positive in every geometry of every arm. The stored spiking network of P5 behaves alike: `r_ab` +0.77 with the pial reference, −0.11 without (5 seeds).
2. **v6.1 is wrong to say that passive noise reverses the alpha/beta profile and that this proves recurrence is required.** With the line source and the pial reference the sign is open: positive in 57% of 60 geometries as published, and in 53% with dendrites ended at the pia in a 1.75 mm cortex. The paper's weaker statement, that the passive result depends on the operator, holds.
3. **Recurrence may still matter.** With the published cables, the network gives `r_ab` 0.92 to 0.96 in three geometries where passive noise gives −0.20 to 0.09. P21 tests this with corrected cables and depth.
4. **Two errors need correcting before upload.** In the cell-resolved model many dendrites extend above the brain surface, and depth proportions are used as millimetres.

**Recommendation: do not upload v6.1 as it stands.** The reason is to correct these points first. The main argument is not refuted.

New work: `P20` (analytic, declared first; `docs/programme/SPEC_LANSA_P20_PASSIVE_GEOMETRY.md`), its follow-up (exploratory, chosen after the review; `scripts/run_lansa_p20_followup.py`), and `P21` (`docs/programme/SPEC_LANSA_P21_CORRECTED_DEPTH_NETWORK.md`). P5 to P19 keep their records.

## 1. Deficiencies that can be resolved scientifically

| # | Deficiency | Evidence | Kind |
|---|---|---|---|
| 1 | "Reverses" and "required" rest on one wiring and geometry | P20 Q1; declared outcome "depends on geometry" | Claim stronger than its evidence |
| 2 | Cables pass through the surface. In the seed-1 geometry 85% of superficial and 41% of deep cables end above −0.60; 61% and 23% pass the reference contact at −0.70. | This concerns the cell-resolved model (P6 to P8 and the work built on it). P5, P9 and P10 end superficial cables at −0.60. The superficial cables carry the effect: ending only those raises the median `r_ab` from 0.05 to 0.68, ending only the deep ones leaves it at −0.05. | Inconsistent geometry |
| 3 | Where the pia lies is not settled. The code ends cables at −0.60 in some places and calls −0.70 the pial reference in others. | With the pia at −0.70 the median `r_ab` is 0.18 at 1.0 mm and −0.28 at 1.75 mm. | Undocumented assumption |
| 4 | Depth units. The recorded axis (−0.6 to +0.4) is a proportion of thickness; the model uses the same numbers as mm, which makes a 1.0 mm cortex. Macaque V1 is 1.5 to 2.0 mm thick. | P20 Q3, table below | Unit error |
| 5 | One probe varies. Under the line source the spread between probes in one geometry is as large as the spread over all geometries (SD of `r_ab` 0.17 at 1.0 mm, 0.23 at 1.75 mm). The mean of seven probes halves it or better. | Follow-up; P21 uses seven probes | Missing source of uncertainty |
| 6 | SSIM rewards the depth profile alone. The template's own depth profile, repeated at every frequency, scores 0.526; the best model scores 0.436. That map is built from the template, so it is a yardstick and not a rival model. | P20 Q5. Each area against the other ten averages 0.79. | Missing yardstick |
| 7 | V1 model, 11-area template. V1 against the other ten areas has `r_gm40` −0.05 and SSIM 0.41. | P20 Q5; P21 also scores against V1 | Model and target do not match |
| 8 | Mouse counts change two things: the number of sources and the number of inputs per cell. | P20 Q6 (passive): inputs have the larger main effect on `r_gm40` in all four settings (0.32 to 0.57 against 0.20 to 0.33) | Confound |
| 9 | "Phase flip" is stated as shown, while the declared verdict of P17c is `NULL_OR_INCONCLUSIVE`. | P17c | Overclaim |
| 10 | The time step was never tested. | P21 R3 | Missing numerical check |

Passive model, median over geometries and share positive; pial reference unless stated:

| Setting | Line: `r_ab` | Line: `r_gm40` | Point: `r_ab` | Point: `r_gm40` | Point, no reference: `r_ab` |
|---|---|---|---|---|---|
| As published (60) | 0.05 (57%) | 0.59 | 0.79 (100%) | 0.32 | −0.71 (0%) |
| Ended at −0.60, 1.0 mm (60) | 0.60 (100%) | 0.40 | 0.94 (100%) | −0.05 (17%) | −0.52 (0%) |
| Ended at −0.60, 1.5 mm (20) | 0.08 (70%) | 0.61 | 0.66 (100%) | 0.43 | −0.34 (0%) |
| Ended at −0.60, 1.75 mm (60) | 0.00 (53%) | 0.63 | 0.57 (100%) | 0.52 | −0.23 (7%) |
| The same, cable lengths scaled (60) | 0.27 (90%) | 0.77 | 0.68 (100%) | 0.63 | −0.59 (0%) |
| Ended at −0.60, 2.0 mm (20) | −0.07 (40%) | 0.55 | 0.46 (100%) | 0.59 | −0.21 (15%) |
| Ended at −0.70, 1.75 mm (60) | −0.28 (12%) | 0.56 | 0.24 (100%) | 0.64 | −0.43 (0%) |

Correcting only the cables makes gamma fail under the point operator (row 2). Correcting cables and depth together brings both bands back (rows 3 to 6).

The declared rule for Q3 asked for positive medians and SSIM within 0.05 of the 1.0 mm value. With the line source, published lengths miss it by 0.001 in SSIM, and scaled lengths meet it. With the point operator SSIM rises from 0.21 to 0.37 and 0.41, which is outside the band on the good side.

## 2. Ranked investigations

| Rank | Question | Closing check | Status |
|---|---|---|---|
| 1 | Does passive noise reverse alpha/beta in general? | 60 geometries; 95% of one sign | Closed: depends on geometry |
| 2 | What decides the sign? | One change at a time | Closed for the passive model: reference, then operator, depth scale and superficial cables |
| 3 | What does a score mean? | Template profile without frequency; one area left out; chance | Closed |
| 4 | Is superficial theta real? | Exact sign-flip test, 11 areas | Closed: 11 of 11 areas, +0.10 (SD 0.06) log10 units, p = 0.001 if areas are taken as independent. The passive model gives 0.00 to 0.04, depending on the setting |
| 5 | Which part of the mouse change matters? | Counts × inputs | Closed for the passive model: both, the inputs more |
| 6 | Does recurrence improve the map with correct cables and depth? | P21 R1: network minus self, interval above zero with both operators | Running |
| 7 | Do both bands survive in the corrected network? | P21 R2: both intervals above zero with both operators | Running |
| 8 | Does the time step change the result? | P21 R3: rates within 10%, scores within 0.05. Tested on the published circuit only | Running |
| 9 | Does the network's deep alpha/beta profile also need the reference, in the corrected model? | Network `r_ab` without a reference: interval below zero → yes; above zero → no | Not started. P21 did not record it; five short runs |
| 10 | Which ablation, theta and mouse results survive the correction? | Their original rules, one geometry per seed, seven probes | Not started; about a day of GPU time. Needs HN, and only for results the paper keeps |

## 3. Not reducible under present constraints

- **Connectivity and firing rates from mouse.** No complete macaque set by layer and cell class was found for v6.1. The paper can show how much the choice matters, not remove it.
- **Absolute power and narrow peaks.** The published maps are normalised by column.
- **Animals.** The maps hold 11 areas and no variation between animals or sessions.
- **The exact depth scale of each recording.** The axis is a proportion, and thickness is not given with the maps. That its zero is the middle of layer 4 is inferred from the source, not checked in the data.
- **Dendrites as one unbranched cable.** Basal and oblique dendrites need reconstructed macaque cells, which would be a new model.
- **Superficial theta.** Slow feedback and somatic h-current did not produce it. The paper should report it as present in the data and unexplained by the model.

## 4. What this does to the central contribution

Proposed central statement:

> In a cortical column model with realistic cell densities, uncoupled synaptic noise already produces both laminar gradients of the spectrolaminar motif when the potential is measured against a superficial reference. Without the reference the deep alpha/beta profile disappears, in the passive model and in the spiking network. The gradients alone therefore do not identify an oscillatory or recurrent mechanism.

It is stronger than the present one because it holds in every geometry tested with the point operator, it can be tested in recordings by re-referencing the same data, and it says something about how the motif is measured. It needs three conditions beside it: the point operator, cables and depth corrected together, and this model. With the line source the alpha/beta part is not reliable.

P21 decides whether the paper can add what recurrence contributes. If the network keeps a clear alpha/beta profile under the line source where passive noise does not, that is the second result.

Expected effect: three figures (1, 8 and 9) become one, with geometries and yardsticks; theta becomes one figure from the recordings and a short negative result; fewer claims, each supported.

## 5. Proposed text, for HN's decision

A new text needs HN's word and a new pin (`tests/test_lansa_biorxiv_package.py`).

| Place in v6.1 | Now | Proposed |
|---|---|---|
| Abstract, P3, Results, Table 1, Fig. 8 | "reverses α/β polarity …, proving passive sufficiency is operator-dependent and recurrent covariance is required" | "Under the line-source operator the sign of the passive alpha/beta profile varied with geometry (positive in 57% of 60), so passive sufficiency depends on the operator." What recurrence adds: after P21. |
| Methods, depth axis | "−0.60 to +0.40 mm rel. L4" | "Recorded depths are proportions of cortical thickness (−0.60 to +0.40). The model uses the same numbers as millimetres, that is, a 1.0 mm cortex; results for 1.25 to 2.0 mm are given in the supplement." |
| Methods, cables | not stated | State where cables end, and that the cell-resolved model of v6.1 did not end them at the surface |
| Results, first score | SSIM without a yardstick | "The template's own depth profile, repeated at all frequencies, scores 0.53, and each area scores 0.79 on average against the others." |
| Mouse counts | "directly confirming the density-gradient prediction" | "With mouse counts the gamma profile reversed. The counts also set the number of inputs per cell, so this does not isolate the density gradient." |
| Theta | "whose firing-phase flip … is partially mediated by" | "PV and SST currents have opposite spatial profiles, and their relative phase differed between bands. The spiking test was inconclusive." |
| Main text | P-numbers, configuration names, verdict codes, theorem counts | Move to the supplement |
| Abstract | about 300 words and more than 20 statistics | At most 200 words and four numbers |

The mouse and theta sentences describe runs with the published cables. If row 10 of section 2 is not done, the paper has to say so.

Order proposed for the Results: (1) the motif, and what a score means; (2) uncoupled sources, reference and operator, over geometries; (3) what recurrence adds; (4) which circuit features change it; (5) superficial theta.

## Limits of this check

The draws vary the model's geometry; they are not animals. A passive result shows that recurrence is not needed for a score, not that cortex works that way. The follow-up was chosen after P20 was known and has no closing rule. P20 used the mean rates of P5, because P8 did not store its own; its engine matches P8's functions and stored maps to 1.6e-6. P21 moved from the GPU host to the Mac before any scored result, and its seven-probe average was added after P20 had shown how much one probe varies.
