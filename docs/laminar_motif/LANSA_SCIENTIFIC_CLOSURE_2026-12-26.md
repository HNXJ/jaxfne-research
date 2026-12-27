# LANSA: what can still be resolved, what cannot, and what the paper should say

2026-12-26, for HN. Text examined: v6.1 (`fc99b63e`). The manuscript is not changed; proposed text is in section 5. The network check (`P21`) is still running, and section 2 says what waits for it.

Independent reviews rejected earlier drafts of this report because they claimed more than the stored results show. The second said that the reference decides the alpha/beta profile first, and that passive noise gives both gradients whenever the reference is superficial. Neither holds in general. This version replaces them.

## Result

`r_ab` is the match of the deep alpha/beta profile to the recordings, `r_gm40` that of the superficial gamma profile. "Passive" means uncoupled synaptic noise at the rates of P5. Results marked (e) are exploratory: chosen after the declared results were known.

1. **v6.1 is wrong to say in general that passive noise reverses the alpha/beta profile and that recurrence is therefore required.** With the line source and the pial reference, the published cables give a positive `r_ab` in 57% of 60 geometries. By the rule declared beforehand, the sign depends on geometry. v6.1 used one geometry.
2. **The sign depends on several choices at once.** Operator, reference, where the cables end, depth scale, and the cells nearest the probe each change it. No analysis here ranks them.
3. **With the softened point operator, macaque counts and a pial reference, passive noise gives a positive alpha/beta profile in every geometry tested.** Both gradients are present in every geometry with the published cables, and with cables ended at the pia in a cortex of 1.25 mm or more. At 1.0 mm with cables ended at −0.60 gamma fails (17% positive); ended at −0.70 it does not (e).
4. **Without a reference the passive alpha/beta profile is negative with macaque counts and in-degrees** (28 arms, highest median −0.21; 10 of them (e), and 4 repeat a setting on its first 20 draws). This is not general: with mouse counts or in-degrees, 7 of 12 arms have a positive median, up to +0.78. The P5 baseline network has +0.77 with the pial reference and −0.11 without, but 6 of its 16 sweep corners and some P4 arms stay positive without a reference.
5. **Recurrence may still matter.** With the published cables, the network gives `r_ab` 0.92 to 0.96 in three geometries where passive noise gives −0.20 to 0.09 (line source, pial reference; described, not tested). P21 examines the network with corrected cables and depth.
6. **Two errors need correcting before upload.** In the cell-resolved model many dendrites extend above the brain surface, and depth proportions are used as millimetres.

**Recommendation: do not upload v6.1 as it stands.** Correct these points first. The weaker statement in v6.1, that the passive result depends on the operator, holds.

New work: `P20` (analytic, declared first; `docs/programme/SPEC_LANSA_P20_PASSIVE_GEOMETRY.md`), its follow-up (exploratory; `scripts/run_lansa_p20_followup.py`), and `P21` (`docs/programme/SPEC_LANSA_P21_CORRECTED_DEPTH_NETWORK.md`). P5 to P19 keep their records.

### What kind of result each one is

| Class | Results |
|---|---|
| Strict reproduction | P20 matches P8's functions at equal rates and, with 12 rates fitted to them, P8's stored seed-1 maps (P20 Q0). P21 R0, reproducing P18: running. |
| Justified correction | Cables ended at the pia; depth scaled to 1.75 mm (P20 Q3, P21). The published results stay as they were. |
| Exploratory recovery | Pia at −0.70; ending only superficial or only deep cables; P8's single cable seed for all geometries; the mean of seven probes (follow-up). |
| Falsified as a general claim | "Passive noise reverses alpha/beta" (P20 Q1, declared rule). "Recurrence is required" rested on it. |
| Negative results kept | P17c, the phase flip: `NULL_OR_INCONCLUSIVE`. P20 Q3: the declared survival rule fails (below). P11: superficial theta not reproduced. |

## 1. Deficiencies that can be resolved scientifically

| # | Deficiency | Evidence | Kind |
|---|---|---|---|
| 1 | "Reverses" and "required" rest on one geometry | P20 Q1: depends on geometry | Claim stronger than its evidence |
| 2 | Cables pass through the surface. In the seed-1 geometry 85% of superficial and 41% of deep cables end above −0.60; 61% and 23% pass the reference contact at −0.70. | This concerns the cell-resolved model (P6 to P8 and the work built on it); P5, P9 and P10 end superficial cables at −0.60. Ending only the superficial cables raises the median line-source `r_ab` from 0.05 to 0.68, ending only the deep ones leaves it at −0.05 (e). | Inconsistent geometry |
| 3 | Where the pia lies is not settled: cables end at −0.60 in some places, and −0.70 is called the pial reference in others. | With the pia at −0.70 the median `r_ab` is 0.18 at 1.0 mm and −0.28 at 1.75 mm (line source, (e)); 0.85 and 0.24 with the point operator. | Undocumented assumption |
| 4 | Depth units. The recorded axis (−0.6 to +0.4) is a proportion of thickness; the model uses the same numbers as mm, which makes a 1.0 mm cortex. Macaque V1 is 1.5 to 2.0 mm thick. | P20 Q3, below | Unit error |
| 5 | One probe varies. Under the line source the spread between probes in one geometry is as large as the spread over all geometries (SD of `r_ab` 0.17 at 1.0 mm, 0.23 at 1.75 mm). | Follow-up (e). The mean of seven probes changes the picture: line source, pial reference, cables ended, `r_ab` is +0.68 (100% positive) at 1.0 mm and +0.13 (85%) at 1.75 mm in 20 geometries. The declared 95% is still not met at 1.75 mm. | Missing source of uncertainty |
| 6 | SSIM rewards the depth profile alone. The template's own depth profile, repeated at every frequency, scores 0.526; the best score in v6.1's main text is 0.436. That map is built from the template, so it is a yardstick and not a rival model. | P20 Q5. Each area against the other ten averages 0.79. | Missing yardstick |
| 7 | V1 model, 11-area template. V1 against the other ten areas has `r_gm40` −0.05 and SSIM 0.41. | P20 Q5; P21 also scores against V1 | Model and target do not match |
| 8 | Mouse counts change two things: the number of sources and the number of inputs per cell. | P20 Q6 (passive): inputs have the larger main effect on `r_gm40` in all four settings (0.32 to 0.57 against 0.20 to 0.33) | Confound |
| 9 | The phase flip is stated as shown in the Results (`main.tex:406`) although the paper reports its test as inconclusive elsewhere. | P17c | Overclaim |
| 10 | The time step was never tested. | P21 R3 | Missing numerical check |

Passive model, macaque counts, central probe. Median over geometries and share positive; pial reference unless stated.

| Setting | Line: `r_ab` | Line: `r_gm40` | Point: `r_ab` | Point: `r_gm40` | Point, no reference: `r_ab` |
|---|---|---|---|---|---|
| As published (60) | 0.05 (57%) | 0.59 (100%) | 0.79 (100%) | 0.32 (100%) | −0.71 (0%) |
| Ended at −0.60, 1.0 mm (60) | 0.60 (100%) | 0.40 (98%) | 0.94 (100%) | −0.05 (17%) | −0.52 (0%) |
| Ended at −0.60, 1.25 mm (20) | 0.25 (90%) | 0.57 (100%) | 0.82 (100%) | 0.23 (100%) | −0.49 (0%) |
| Ended at −0.60, 1.5 mm (20) | 0.08 (70%) | 0.61 (100%) | 0.66 (100%) | 0.43 (100%) | −0.34 (0%) |
| Ended at −0.60, 1.75 mm (60) | 0.00 (53%) | 0.63 (100%) | 0.57 (100%) | 0.52 (100%) | −0.23 (7%) |
| The same, cable lengths scaled (60) | 0.27 (90%) | 0.77 (100%) | 0.68 (100%) | 0.63 (100%) | −0.59 (0%) |
| Ended at −0.60, 2.0 mm (20) | −0.07 (40%) | 0.55 (100%) | 0.46 (100%) | 0.59 (100%) | −0.21 (15%) |
| Ended at −0.70, 1.0 mm (60), (e) | 0.18 (83%) | 0.57 (100%) | 0.85 (100%) | 0.21 (100%) | −0.60 (0%) |
| Ended at −0.70, 1.75 mm (60), (e) | −0.28 (12%) | 0.56 (100%) | 0.24 (100%) | 0.64 (100%) | −0.43 (0%) |

With the guide-tube reference (−0.80) the line source does worse: median `r_ab` −0.30 (17%) as published and −0.11 (40%) with ended cables at 1.75 mm.

Under the point operator, ending the cables at −0.60 at 1.0 mm removes gamma, and correcting the depth as well restores it. Under the line source gamma stays; alpha/beta is positive in every geometry at 1.0 mm with those cables, but not reliably once the depth is corrected too.

**The declared rule for Q3 fails.** It asked for positive medians and a median SSIM within 0.05 of the 1.0 mm value. The SSIM differences are −0.051 (line source, published lengths), +0.052 (line source, scaled lengths), +0.16 and +0.20 (point operator). Three of the four are increases, but the rule was two-sided.

**Q2, the seed-1 geometry.** The declared rule names a change as a cause if it brings the line-source `r_ab` above 0.5. Three changes do so: ending cables at the pia (0.75), leaving out the nearest 20 cells (0.53), and leaving out the nearest 50 (0.67). Changing the reference does not: the guide tube gives −0.58 and no reference −0.81.

## 2. Ranked investigations

Ranked by value for the paper's claims against cost. Ranks 1 to 5 needed no simulation of the network.

| Rank | Question | Closing check | Status |
|---|---|---|---|
| 1 | Does passive noise reverse alpha/beta in general? | 60 geometries; 95% of one sign | Closed: depends on geometry |
| 2 | What produces the reversal? | One change at a time; `r_ab` above 0.5 | Closed for the passive seed-1 geometry: cables beyond the pia, and the 20 or more cells nearest the probe |
| 3 | What does a score mean? | Template profile without frequency; one area left out; chance | Closed. A random smooth profile is positive on both bands in about 25% of cases, so two positive correlations alone are weak evidence |
| 4 | Is superficial theta real? | Exact sign-flip test, 11 areas | Closed: 11 of 11 areas, +0.10 (SD 0.06) log10 units, p = 0.001 if areas are taken as independent. The passive model gives 0.00 to 0.06, depending on the setting |
| 5 | Which part of the mouse change matters? | Counts × inputs | Closed for the passive model: both, the inputs more |
| 6 | Does recurrence improve the map with correct cables and depth? | P21 R1: network minus self in SSIM, interval above zero with both operators; below zero with both: worsens; otherwise not determined | Running |
| 7 | Do both bands survive in the corrected network? | P21 R2: intervals of `r_ab` and `r_gm40` above zero with both operators | Running |
| 8 | Does the time step change the result? | P21 R3: rates within 10%, scores within 0.05; tested on the published circuit only | Running |
| 9 | Does the corrected network's alpha/beta profile need the reference? | Network `r_ab` without a reference: interval below zero → yes; above zero → no; spanning zero → not determined | Not started. P21 did not record it; five short runs |
| 10 | Which ablation, theta and mouse results survive the correction? | Their original rules, one geometry per seed, seven probes | Not started; about a day of GPU time. Needs HN, and only for results the paper keeps |

P21 R1, R2 and R4 use one setting: 1.75 mm, published cable lengths, pia at −0.60. The declared rules do not compare the network's alpha/beta with the passive one, so that comparison will be exploratory.

## 3. Not reducible under present constraints

- **Connectivity and firing rates from mouse.** No complete macaque set by layer and cell class was found for v6.1. The paper can show how much the choice matters, not remove it.
- **Absolute power and narrow peaks.** The published maps are normalised by column.
- **Animals.** The maps hold 11 areas and no variation between animals or sessions.
- **The exact depth scale of each recording.** The axis is a proportion, and thickness is not given with the maps. That its zero is the middle of layer 4 is inferred from the source, not checked in the data.
- **Dendrites as one unbranched cable.** Basal and oblique dendrites need reconstructed macaque cells, which would be a new model.
- **Superficial theta.** Slow feedback and somatic h-current did not produce it. The passive model's median over geometries reaches at most 0.06 of the recorded 0.10. With macaque counts at 1.75 mm, cables ended at −0.60 and the pial reference it is 0.00 to 0.03, from none to about 30%. The paper should report it as present in the data and not reproduced.

## 4. What this does to the central contribution

Proposed central statement:

> In a cortical column model with macaque cell densities, uncoupled synaptic noise seen through a softened point operator and a pial reference already gives the deep alpha/beta profile in every geometry tested, and the superficial gamma profile too, except in a 1.0 mm cortex with superficial dendrites ended at −0.60. With a finite line source the alpha/beta sign changes with geometry, depth scale and probe position. Matching the two gradients therefore does not by itself identify a recurrent or oscillatory mechanism.

This is narrower than the claim in v6.1 and better supported: it rests on 20 to 60 geometries per setting instead of one, and says which measurement choices the result depends on. It applies to this model. The last sentence needs only that a passive source can give both gradients in some admissible settings, which the point-operator results show.

A possible test in recordings, not tried here: compare the alpha/beta depth profile under references that can be recorded, such as a pial contact, a guide tube and a distant site. The model's "no reference" case cannot be obtained by re-referencing.

P21 decides whether the paper can add what recurrence contributes. If R1 and R2 both hold, that is the second result. If R1 is not determined, or shows a worse match, the paper should say so. If R2 fails, the motif is not shown to survive the correction in the network. If R0 or R3 fails, that is reported first.

Expected effect: three figures (1, 8 and 9) become one, with geometries and yardsticks; theta becomes one figure from the recordings and a short negative result; fewer claims, each with its conditions.

## 5. Proposed text, for HN's decision

A new text needs HN's word and a new pin (`tests/test_lansa_biorxiv_package.py`). Line numbers are those of `works/lansa/paper/main.tex`.

| Place in v6.1 | Now | Proposed |
|---|---|---|
| Abstract (28), Results (187) | "reverses α/β polarity …, proving passive sufficiency is operator-dependent and recurrent covariance is required" | "Under the line-source operator the sign of the passive alpha/beta profile varied with cable geometry and depth scale; under the softened point operator with a pial reference it was positive." What recurrence adds: after P21. |
| Table row (212), contrasts (329, 361) | `L0` values and "L0 − Baseline −1.053 ± 0.019" | State that they come from one geometry, whose spread is not in the interval; give the median and share positive over 60 geometries |
| Methods, depth axis | "−0.60 to +0.40 mm rel. L4" | "Recorded depths are proportions of cortical thickness (−0.60 to +0.40). The model uses the same numbers as millimetres, that is, a 1.0 mm cortex." If the depth results are added: "Passive results for 1.25 to 2.0 mm are given in the supplement." |
| Methods, cables | not stated | State where cables end, and that the cell-resolved model of v6.1 did not end them at the surface |
| Results, first score | SSIM without a yardstick | "The template's own depth profile, repeated at all frequencies, scores 0.53, and each area scores 0.79 on average against the others." |
| Mouse counts (425, 470) | "directly confirming the `A6` density-gradient prediction"; "directly isolates the species density contrast" | "With mouse counts the gamma profile reversed. The counts also set the number of inputs per cell, so this does not isolate the density gradient." |
| Theta (406) | the phase flip "drives a geometry-invariant sign reversal" | "PV and SST currents have opposite spatial profiles, and their relative phase differed between bands. The spiking test was inconclusive." |
| Main text | P-numbers, configuration names, verdict codes, theorem counts | Move to the supplement |
| Abstract | about 300 words and more than 20 statistics | At most 200 words and four numbers |

The mouse and theta sentences describe runs with the published cables. If rank 10 of section 2 is not done, the paper has to say so.

Order proposed for the Results: (1) the motif, and what a score means; (2) uncoupled sources over operators, references and geometries; (3) what recurrence adds; (4) which circuit features change it; (5) superficial theta.

## Limits of this check

The draws vary the model's geometry; they are not animals. A passive result shows that recurrence is not needed for a score, not that cortex works that way. The follow-up was chosen after P20 was known and has no closing rule. P20 used the mean rates of P5, because P8 did not store its own; the match to P8's stored maps (1.6e-6) uses 12 rates fitted to those maps. P21 moved from the GPU host to the Mac before any scored result, and its seven-probe average was added after P20 had shown how much one probe varies.
