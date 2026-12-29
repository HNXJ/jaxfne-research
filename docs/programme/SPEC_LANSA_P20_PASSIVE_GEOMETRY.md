# LANSA P20: does the passive control reverse, and does the depth axis carry the right units?

Declared 2026-12-26, before any draw other than the seed-1 positive control. Analytic only: no network is simulated,
no locked or retired seed is used, and no earlier result, criterion or manuscript file changes. Request: HN,
2026-12-26 (scientific closure of LANSA, starting from existing results and inexpensive diagnostics).

## Why

1. P8 reports that uncoupled synaptic shot noise, seen through the finite line-source operator, reverses the
   alpha/beta depth profile (`r_ab` -0.134), and the manuscript concludes that recurrent covariance is required.
   P10, with the same operator and the same uncoupled sources, reports `r_ab` +0.721. Both cannot hold in general.
2. P8 places every seed in one geometry (`build_p6_spec(seed=1)`), so its interval carries no geometry variation.
3. P8 cables start at the soma and run up by their full length. Many end above the pia (-0.60) and pass the pial
   reference contact (-0.70). P10 shortens superficial cables at the pia.
4. The empirical depth axis (-0.6 to +0.4) is a proportion of cortical thickness (source: comment in the original
   analysis pipeline, recorded in `docs/laminar_motif/EPH1_SPEC_DRAFT_2026-12-02.md`, section 4; the preprint says the
   same). The LANSA code and manuscript read it as millimetres. Macaque V1 is 1.5 to 2.0 mm thick (1.75 used there).

## Quantities

`r_ab`, `r_gm40`, `ssim_100` as in P7 to P19 (`compute_spectral_map_metrics`).
Theta contrast `D_theta = log10[(sup/deep) of theta 4-8 Hz] - log10[(sup/deep) of alpha/beta 10-30 Hz]`, on
column-normalised power, sup < -0.175, deep > +0.175. A positive value means theta is more superficial.

## Questions and closing rules

| id | question | rule |
|---|---|---|
| Q0 | Does the new engine reproduce P8? | At equal rates, P8's own functions are matched below 1e-4 for both operators; the stored seed-1 maps are matched below 1e-4 with one set of 12 rates. Otherwise nothing below is reported. |
| Q1 | Is the passive reversal general? | 60 geometry draws (seeds 1 to 60), P8 convention, line-source operator. `r_ab` < 0 in at least 95%: general. `r_ab` > 0 in at least 95%: the reversal belongs to one geometry. Otherwise: depends on geometry. |
| Q2 | What produces the seed-1 reversal? | Same geometry, one change at a time: cables shortened at the pia; no reference; guide-tube reference; the nearest 1, 2, 5, 10, 20, 50 cells left out. A change that makes `r_ab` > 0.5 identifies a cause. |
| Q3 | Does the passive result survive correct units? | Thickness 1.75 mm, cables shortened at the pia, 60 draws, cable lengths as published and also scaled with thickness; 1.0, 1.25, 1.5, 2.0 mm with 20 draws. Survives if the median `r_ab` and `r_gm40` are positive and the median `ssim_100` is within 0.05 of the 1.0 mm value. |
| Q4 | Does recurrence improve the fit over the passive control in the same geometry? | Passive control at geometry seeds 1001, 1002, 1003 against the stored P18 `S1_PerSeedWiring_n8` network scores. Three pairs: described, not tested. |
| Q5 | What do the scores mean? | (a) each area against the mean of the other ten; (b) a map without any frequency dependence; (c) the share of random smooth depth profiles that are positive on both bands, length scales 0.1, 0.2, 0.3. |
| Q6 | Why does gamma invert with mouse counts? | Counts x in-degree, each macaque or mouse, 20 draws, both operators, both thicknesses. The factor with the larger main effect on `r_gm40` is named; if each alone flips the median sign both are. |
| Q7 | Is superficial theta an empirical effect, and does the passive model have it? | `D_theta` per area (11 areas, mean, SD, exact sign-flip test); the same quantity in the Q1 and Q3 draws. |

Draws describe the model's geometry variation; they are not samples of animals. Q5 to Q7 use the published maps only.
A positive passive result shows that recurrence is not needed for the score. It does not show that cortex works so.

Rates: P5 baseline means (the ones P10 used). P8 did not store its own; they are recovered from its stored maps, which
are linear in the rates, and used only for Q0.

## Not in scope

Network simulations. If Q1 to Q3 change a conclusion, the matching network runs (same circuit, corrected depth scale
and pia) are proposed to HN with their cost, not started here.
