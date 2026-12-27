# LANSA: what can still be resolved, what cannot, and what the paper should say

2026-12-26, for HN; network check (`P21`) added 2026-12-27. Text examined: v6.1 (`fc99b63e`). The manuscript is not changed; proposed text is in section 5.

Independent reviews rejected earlier drafts of this report because they claimed more than the stored results show. The second said that the reference decides the alpha/beta profile first, and that passive noise gives both gradients whenever the reference is superficial. Neither holds in general. This version replaces them.

## Result

`r_ab` is the match of the deep alpha/beta profile to the recordings, `r_gm40` that of the superficial gamma profile. "Passive" means uncoupled synaptic noise at the rates of P5. Results marked (e) are exploratory: chosen after the declared results were known.

1. **v6.1 is wrong to say in general that passive noise reverses the alpha/beta profile and that recurrence is therefore required.** With the line source and the pial reference, the published cables give a positive `r_ab` in 57% of 60 geometries. By the rule declared beforehand, the sign depends on geometry. v6.1 used one geometry.
2. **The sign depends on several choices at once.** Operator, reference, where the cables end, depth scale, and the cells nearest the probe each change it. No analysis here ranks them.
3. **With the softened point operator, macaque counts and a pial reference, passive noise gives a positive alpha/beta profile in every geometry tested.** Both gradients are present in every geometry with the published cables, and with cables ended at the pia in a cortex of 1.25 mm or more. At 1.0 mm with cables ended at −0.60 gamma fails (17% positive); ended at −0.70 it does not (e).
4. **Without a reference the passive alpha/beta profile is negative with macaque counts and in-degrees** (28 arms, highest median −0.21; 10 of them (e), and 4 repeat a setting on its first 20 draws). This is not general: with mouse counts or in-degrees, 7 of 12 arms have a positive median, up to +0.78. The P5 baseline network has +0.77 with the pial reference and −0.11 without, but 6 of its 16 sweep corners and some P4 arms stay positive without a reference.
5. **In the corrected network both gradients are present, but recurrence does not improve the map as scored.** With cables ended at the pia and a depth of 1.75 mm, `r_ab` and `r_gm40` are positive with both operators (declared rule R2, met). Recurrence did not raise the SSIM (R1: not determined; −0.01 with the line source, −0.07 with the point operator). It strengthens alpha/beta and weakens gamma (e). With the line source the passive alpha/beta profile is near zero and the network's is +0.81 (e).
   Two checks failed and limit this: P21 does not reproduce P18 (R0), and rates still change at the smallest time step (R3). Section 2a gives both.
6. **Two errors need correcting before upload.** In the cell-resolved model many dendrites extend above the brain surface, and depth proportions are used as millimetres.

**Recommendation: do not upload v6.1 as it stands.** Correct these points first. The weaker statement in v6.1, that the passive result depends on the operator, holds.

New work: `P20` (analytic, declared first; `docs/programme/SPEC_LANSA_P20_PASSIVE_GEOMETRY.md`), its follow-up (exploratory; `scripts/run_lansa_p20_followup.py`), and `P21` (`docs/programme/SPEC_LANSA_P21_CORRECTED_DEPTH_NETWORK.md`). P5 to P19 keep their records.

### What kind of result each one is

| Class | Results |
|---|---|
| Strict reproduction | P20 matches P8's functions at equal rates and, with 12 rates fitted to them, P8's stored seed-1 maps (P20 Q0). **Failed:** P21 R0, reproducing P18 (section 2a). |
| Justified correction | Cables ended at the pia; depth scaled to 1.75 mm (P20 Q3, P21). The published results stay as they were. |
| Exploratory recovery | Pia at −0.70; ending only superficial or only deep cables; P8's single cable seed for all geometries; the mean of seven probes (follow-up). In P21: the network against passive noise, and every score against V1 alone. |
| Falsified as a general claim | "Passive noise reverses alpha/beta" (P20 Q1, declared rule). "Recurrence is required" rested on it. |
| Negative results kept | P17c, the phase flip: `NULL_OR_INCONCLUSIVE`. P20 Q3: the declared survival rule fails (below). P11: superficial theta not reproduced; P21 R4: not shown either. P21 R1: no gain in SSIM from recurrence. |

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
| 10 | The time step was never tested. | P21 R3: from 0.2 to 0.05 ms the rates fall by up to 14%; the mean scores change by less than 0.04 | Rates not converged |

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
| 6 | Does recurrence improve the map with correct cables and depth? | P21 R1: network minus self in SSIM, interval above zero with both operators; below zero with both: worsens; otherwise not determined | Closed: not determined |
| 7 | Do both bands survive in the corrected network? | P21 R2: intervals of `r_ab` and `r_gm40` above zero with both operators | Closed: yes |
| 8 | Does the time step change the result? | P21 R3: rates within 10%, scores within 0.05; tested on the published circuit only | Closed: 0.1 ms passes, 0.05 ms fails on the rates |
| 9 | Does the corrected network's alpha/beta profile need the reference? | Network `r_ab` without a reference: interval below zero → yes; above zero → no; spanning zero → not determined | Not started. P21 did not record it; five short runs |
| 10 | Which ablation, theta and mouse results survive the correction? | Their original rules, one geometry per seed, seven probes | Not started; about a day of GPU time. Needs HN, and only for results the paper keeps |

P21 R1, R2 and R4 use one setting: 1.75 mm, published cable lengths, pia at −0.60.

### 2a. The network check, P21

Five seeds (1001 to 1005), each with its own wiring, geometry and input. Scores are for the mean of seven probes, pial reference, with 95% t intervals. Four rules were read on the same five seeds, without correction.

**R0 fails: P21 does not reproduce P18.** Of nine scores, six are within 0.05. For seed 1002 `r_gm40` is 0.30 lower and SSIM 0.08 lower; for seed 1003 `r_gm40` is 0.06 higher. By the declared rule nothing in P21 is compared with P18. The cause is not known. P18 ran on a GPU and P21 on a processor, and one probe's `r_gm40` is unstable in this circuit: changing only the time step moves it by up to 0.20 for the same seed, and two fewer calibration steps moved it by up to 0.12 within P18. `scripts/run_lansa_p21_r0_diagnostic.py` (e) will run P18's own code on the same processor; it has not run yet.

**R3 fails at 0.05 ms.** Against 0.2 ms, rates fall by up to 8% at 0.1 ms and by up to 14% at 0.05 ms (deep PV; superficial PV 12%). Mean scores change by at most 0.04, but the intervals of the `r_gm40` changes reach ±0.12. Rates of this circuit at 0.2 ms are therefore not converged. The corrected circuit was not tested.

**R1, R2, R4**, corrected circuit (local wiring, published cable lengths):

| Source | Line: `r_ab` | Line: `r_gm40` | Line: SSIM | Point: `r_ab` | Point: `r_gm40` | Point: SSIM |
|---|---|---|---|---|---|---|
| Network | 0.81 [0.73, 0.89] | 0.54 [0.51, 0.57] | 0.34 [0.30, 0.38] | 0.88 [0.82, 0.94] | 0.46 [0.42, 0.49] | 0.32 [0.28, 0.36] |
| Same currents, no cross terms (self) | −0.03 [−0.14, 0.09] | 0.80 [0.76, 0.83] | 0.35 [0.31, 0.38] | 0.46 [0.38, 0.54] | 0.63 [0.58, 0.68] | 0.39 [0.38, 0.40] |
| Passive noise at the same rates | 0.02 [−0.09, 0.13] | 0.71 [0.67, 0.75] | 0.34 [0.30, 0.37] | 0.51 [0.46, 0.55] | 0.55 [0.52, 0.58] | 0.37 [0.37, 0.38] |

- **R1, not determined.** Network minus self in SSIM: −0.01 [−0.07, 0.06] with the line source and −0.07 [−0.11, −0.03] with the point operator.
- **R2, met.** Both bands are positive with both operators.
- **R4, not shown.** Superficial theta is 0.00 [−0.12, 0.12] log10 units with the line source and the same with the point operator; the recordings have +0.10. The interval includes +0.10, so five seeds do not exclude it.

Exploratory:

- **Recurrence trades gamma for alpha/beta.** Network minus passive is +0.79 (line) and +0.37 (point) in `r_ab`, −0.17 and −0.10 in `r_gm40`; all four intervals exclude zero. With scaled cable lengths the signs are the same. With unrestricted wiring the gamma loss is absent under the point operator with published lengths (+0.03 [−0.02, 0.08]).
- **Against V1 alone recurrence does improve the corrected map with local wiring**: SSIM is higher than self by 0.31 [0.25, 0.37] and 0.09 [0.07, 0.12], and higher than passive by 0.26 and 0.04. With unrestricted wiring there is no gain under the point operator. The circuit is a V1 circuit and the template averages 11 areas, so the choice of target decides this answer.
- **Ending the cables without correcting the depth removes the network's gamma**: `r_gm40` 0.05 [−0.04, 0.13] with the line source and −0.11 [−0.19, −0.03] with the point operator, as in the passive model at 1.0 mm. Both corrections are needed together.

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

Second statement, from P21 (exploratory for the comparison with passive noise, five seeds):

> With dendrites ended at the pia and a 1.75 mm cortex, the recurrent network keeps both gradients under both operators. Compared with uncoupled noise at the same rates it strengthens the alpha/beta profile and weakens the gamma profile, and it does not improve the overall match to the 11-area template.

So the paper cannot say that recurrence is required, nor that it improves the match to the template. What it can say is where recurrence shows: with the line source, the alpha/beta profile. Whether the match to V1 itself improves is worth one declared test on new seeds, because the exploratory result there is positive.

Expected effect: three figures (1, 8 and 9) become one, with geometries and yardsticks; theta becomes one figure from the recordings and a short negative result; fewer claims, each with its conditions.

## 5. Proposed text, for HN's decision

A new text needs HN's word and a new pin (`tests/test_lansa_biorxiv_package.py`). Line numbers are those of `works/lansa/paper/main.tex`.

| Place in v6.1 | Now | Proposed |
|---|---|---|
| Abstract (28), Results (187) | "reverses α/β polarity …, proving passive sufficiency is operator-dependent and recurrent covariance is required" | "Under the line-source operator the sign of the passive alpha/beta profile varied with cable geometry and depth scale; under the softened point operator with a pial reference it was positive." Then: "In a corrected geometry the recurrent network kept both gradients under both operators; it strengthened alpha/beta, weakened gamma, and did not improve the overall match." |
| Table row (212), contrasts (329, 361) | `L0` values and "L0 − Baseline −1.053 ± 0.019" | State that they come from one geometry, whose spread is not in the interval; give the median and share positive over 60 geometries |
| Methods, depth axis | "−0.60 to +0.40 mm rel. L4" | "Recorded depths are proportions of cortical thickness (−0.60 to +0.40). The model uses the same numbers as millimetres, that is, a 1.0 mm cortex." If the depth results are added: "Passive results for 1.25 to 2.0 mm are given in the supplement." |
| Methods, cables | not stated | State where cables end, and that the cell-resolved model of v6.1 did not end them at the surface |
| Methods, integration | no convergence test | "Rates fall by up to 14% when the time step is reduced from 0.2 to 0.05 ms; mean map scores change by less than 0.04 (published circuit, five seeds)." |
| Results, first score | SSIM without a yardstick | "The template's own depth profile, repeated at all frequencies, scores 0.53, and each area scores 0.79 on average against the others." |
| Mouse counts (425, 470) | "directly confirming the `A6` density-gradient prediction"; "directly isolates the species density contrast" | "With mouse counts the gamma profile reversed. The counts also set the number of inputs per cell, so this does not isolate the density gradient." |
| Theta (406) | the phase flip "drives a geometry-invariant sign reversal" | "PV and SST currents have opposite spatial profiles, and their relative phase differed between bands. The spiking test was inconclusive." |
| Main text | P-numbers, configuration names, verdict codes, theorem counts | Move to the supplement |
| Abstract | about 300 words and more than 20 statistics | At most 200 words and four numbers |

The mouse and theta sentences describe runs with the published cables. If rank 10 of section 2 is not done, the paper has to say so.

Order proposed for the Results: (1) the motif, and what a score means; (2) uncoupled sources over operators, references and geometries; (3) what recurrence adds; (4) which circuit features change it; (5) superficial theta.

## Limits of this check

The draws vary the model's geometry; they are not animals. A passive result shows that recurrence is not needed for a score, not that cortex works that way. The follow-up was chosen after P20 was known and has no closing rule. P20 used the mean rates of P5, because P8 did not store its own; the match to P8's stored maps (1.6e-6) uses 12 rates fitted to those maps. P21 moved from the GPU host to the Mac before any scored result, and its seven-probe average was added after P20 had shown how much one probe varies. The Mac crashed during seed 1003, which was run again on a newer system version with equal values (`results/lansa_divergence/p21/RUN_NOTES.md`).
