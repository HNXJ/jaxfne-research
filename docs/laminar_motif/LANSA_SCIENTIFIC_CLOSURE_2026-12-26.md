# LANSA: what can still be resolved, what cannot, and what the paper should say

2026-12-26, for HN. Text examined: the reviewed v6.1 (`fc99b63e`). The manuscript is not changed; proposed text is in section 5.

## Result

One central claim of v6.1 does not hold. The paper says that passive synaptic noise reverses the alpha/beta depth profile under the line-source operator and that recurrent covariance is therefore *required* (abstract, P3, Table 1, Figure 8). That reversal comes from one random geometry in which most superficial dendrites extend above the brain surface. Across 60 geometries the sign of the profile is not fixed (positive in 57%). With dendrites ended at the pia it is positive in all 60.

Two more facts change how every score reads. The recorded depth axis is a proportion of cortical thickness, and the model reads it as millimetres. A map with no frequency dependence at all scores SSIM 0.526 against the template, more than any model in the paper (0.436 at best).

What stands: uncoupled sources give much of the motif when seen through the softened point operator, and superficial theta is a real property of the recordings.

New work: `LANSA-P20` (analytic, done; `docs/programme/SPEC_LANSA_P20_PASSIVE_GEOMETRY.md`) and `LANSA-P21` (network check with corrected cables and depth, running; `docs/programme/SPEC_LANSA_P21_CORRECTED_DEPTH_NETWORK.md`). Rules were declared before the results. P5 to P19 keep their records.

## 1. Deficiencies that can be resolved scientifically

| # | Deficiency | Evidence | Kind |
|---|---|---|---|
| 1 | Cables pass through the brain surface. In the published geometry 85% of superficial and 41% of deep cables end above the pia; 61% and 23% pass the reference contact. | P20 Q2. Ending them at the pia changes passive `r_ab` from −0.13 to +0.75 in the same geometry. P6 to P19 use the same cables. | Error in the forward model; justified correction |
| 2 | One geometry stands for all. The three seeds of P5 to P8 share one wiring and geometry, so their intervals leave out that variation. | P20 Q1: passive `r_ab` has median 0.05, 5–95% range −0.25 to 0.44, over 60 geometries. | Missing source of uncertainty |
| 3 | Depth units. The recorded axis (−0.6 to +0.4) is a proportion of thickness; the code and v6.1 use mm. Macaque V1 is about 1.75 mm thick. | P20 Q3: at 1.75 mm, line source, passive `r_ab` has median 0.00 (positive in 53%); with cable lengths scaled too, 0.27 (90%). | Unit error; justified correction |
| 4 | The score is weak evidence. | P20 Q5: a map without frequency dependence gets SSIM 0.526, `r_ab` 0.40, `r_gm40` 0.76. Each area against the other ten averages 0.79 (lowest V1, 0.41). Two random smooth profiles are both positive in 25% of draws. | Missing baseline |
| 5 | V1 model, 11-area template. V1's own gamma profile does not resemble the other areas' (`r_gm40` −0.05). | P20 Q5. | Mismatch of model and target |
| 6 | "Mouse counts invert gamma" mixes two changes. Counts set both the number of sources and the number of inputs per cell. | P20 Q6 (passive, 20 draws, capped cables): the inputs have the larger main effect on `r_gm40` in all four settings (0.32 to 0.57 against 0.20 to 0.33). With the line source at the published depth each change alone makes the median negative; at 1.75 mm neither does, and both together do (−0.28). | Confound |
| 7 | "Phase flip" is stated as shown. The baseline spiking contrast includes zero and the declared joint verdict is `NULL_OR_INCONCLUSIVE`. | P17c. | Overclaim |
| 8 | The time step (0.2 ms, Euler) was never tested for convergence. | P21 R3. | Missing numerical check |

## 2. Ranked investigations

| Rank | Question | Closing check | Cost | Status |
|---|---|---|---|---|
| 1 | Does passive noise reverse alpha/beta in general? | 60 geometries: negative in 95% → general; positive in 95% → one geometry | minutes | Closed: depends on geometry |
| 2 | What produced the reversal? | One change at a time; `r_ab` > 0.5 identifies a cause | minutes | Closed: cables above the pia. Leaving out the 20 nearest cells gives 0.53, so a few nearby cells carry it |
| 3 | What does a score mean? | Map without frequency dependence; leave one area out; chance | minutes | Closed: SSIM alone does not show the motif |
| 4 | Is superficial theta real? | Exact sign-flip test over 11 areas | seconds | Closed: present in 11 of 11, contrast +0.10 (SD 0.06) log10 units, p = 0.001. The passive model gives 0.00 as published and +0.03 to +0.04 with capped cables |
| 5 | Which part of the mouse change matters? | Counts × inputs, two depths, two operators | minutes | Closed for the passive model: both, the inputs more |
| 6 | Does recurrence still improve the map once cables and depth are right? | P21 R1: network minus self, interval above zero with both operators | about 3 h on the Mac, 25 min on a GPU | Running |
| 7 | Do both bands survive in the corrected network? | P21 R2: both intervals above zero with both operators | same runs | Running |
| 8 | Does the time step change the result? | P21 R3: rates within 10%, scores within 0.05 at 0.1 and 0.05 ms | same runs | Running |
| 9 | Do the ablations (P7, P8), theta (P17) and mouse (P19) results survive the correction? | The original closing rules, with corrected cables and one geometry per seed | about a day of GPU time | Not started. Needs HN, and only the ablations the paper keeps |

The passive result for depth in mm (P20 Q3) does not meet its declared rule in full. With the line source and published lengths both medians are above zero, `r_ab` only just, but SSIM falls by 0.051 where 0.05 was allowed. With the point operator SSIM rises instead, from 0.21 to 0.37.

In three matched geometries with the published cables, the network has a higher `r_ab` than passive noise (0.92 to 0.96 against −0.20 to 0.09), a higher SSIM (by 0.05 to 0.11) and a lower `r_gm40` (0.27 to 0.44 against 0.49 to 0.63). This is a description, not a test. P21 repeats it with corrected cables.

## 3. Not reducible under present constraints

- **Mouse connectivity in a macaque column.** No complete macaque connection matrix by layer and cell class exists. The paper can state the effect of the choice, not remove it.
- **Firing rates by layer and class** come from mouse recordings, for the same reason.
- **Absolute power and narrow spectral peaks.** The published maps are normalised by column, so absolute power cannot be tested against them.
- **Eleven areas.** The maps carry no variation between animals or sessions, so uncertainty over animals cannot be given.
- **Dendrites as one unbranched cable.** Such a cable cannot hold basal and oblique dendrites. Reconstructed macaque cells would be a new model.
- **Superficial theta.** Slow feedback and somatic h-current did not produce it. The model lacks the inputs (thalamic, feedback, dendritic h-current gradients) that would need testing next. The paper should report it as unexplained.

## 4. What this does to the central contribution

v6.1 argues: passive sources go far, and recurrence is required to finish. The evidence supports a different and more useful statement:

> Laminar power maps of the kind used to define the spectrolaminar motif do not by themselves identify recurrent or oscillatory dynamics. Uncoupled synaptic noise with realistic cell densities gives both gradients through one common operator, and the outcome depends on where dendrites end, on the reference and on the placement of the probe as much as on the network.

This is stronger for three reasons. It is a claim about how recordings are read, so it reaches beyond this model. It has a control that anyone can compute (the map without frequency dependence and the passive draws). It explains why published models disagree, including P8 and P10 in this repository. P21 decides whether a second sentence can follow: what recurrence adds once geometry is right.

Expected effect by part: fewer claims, with each supported; one figure in place of three (Figures 1, 8 and 9 become "what uncoupled sources give, over 60 geometries, with score baselines"); theta as one empirical figure and a short negative result.

## 5. Proposed text, for HN's decision

A new text needs HN's word and a new pin (`tests/test_lansa_biorxiv_package.py`). **Recommendation: do not upload v6.1 as it stands.** The claims in the table's first two rows would be wrong in public.

| Place in v6.1 | Now | Proposed |
|---|---|---|
| Abstract, P3, Results 2, Table 1, Fig. 8 | "proving passive sufficiency is operator-dependent and recurrent covariance is required" | "In one geometry with cables extending above the pia, passive noise reversed the alpha/beta profile. Across 60 geometries the sign varied; with cables ended at the pia it was positive in all of them." |
| Methods, depth axis | "−0.60 to +0.40 mm rel. L4" | "−0.60 to +0.40 of cortical thickness, zero in the middle of layer 4" |
| Results, first score | SSIM without baseline | Add: map without frequency dependence 0.53; each area against the others 0.79 on average (V1 0.41) |
| Section on mouse counts | "directly confirming the density-gradient prediction" | "Mouse counts reversed the gamma profile. The counts also set the number of inputs per cell, and in the passive model that part has the larger effect." |
| Abstract, P6, Discussion on theta | "whose firing-phase flip … is partially mediated by" | "PV and SST currents have opposite spatial profiles. Their relative phase differed between bands in the currents; the spiking test was inconclusive." |
| Main text | P-numbers, configuration names, verdict codes, theorem counts | Move to the supplement |
| Abstract | about 300 words, more than 20 statistics | At most 200 words, four numbers: 60 geometries, the score baseline, theta in 11 areas, the recurrence contrast from P21 |

Order proposed for the Results: (1) the motif and what a score means; (2) uncoupled sources over geometries; (3) what recurrence adds with correct geometry; (4) which circuit features change it; (5) superficial theta, present in all areas and unexplained by the model.

## Limits of this check

The draws vary the model's geometry; they are not animals. A positive passive result shows that recurrence is not needed for the score, not that cortex works that way. Ending cables at the pia is the smallest correction; real superficial cells spread their dendrites sideways there. P20 used mean rates from P5 (seed 1 rates of P8 were not stored; they were recovered from its maps for the control, error 1.6e-6). P21 moved from the GPU host to the Mac before any of its scored results, and its seven-probe average was added after P20 had shown how much one probe varies.
