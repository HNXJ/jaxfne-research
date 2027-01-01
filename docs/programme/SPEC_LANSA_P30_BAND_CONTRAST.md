# LANSA P30: a common depth profile and a difference between the bands

Declared 2026-12-30, before any scored P30 run. Seeds 1901 to 1908, not used before for LANSA; no others are scored.

The scores `r_ab` and `r_gm40` compare one band at a time with the template. A straight line over depth correlates 0.97 with the alpha/beta template, so `r_ab` mostly asks whether power rises with depth, and anything that tilts power of
every frequency (a reference, the brain surface, the number of cells per layer) moves both scores. What the motif claims is a difference between the bands. An exploratory analysis of the stored maps of P27 and P28, made after their scores
were seen (`scripts/explore_lansa_p28_band_contrast.py`), gave for the difference of the two profiles: base 0.74 to 0.85 with and without a reference and with and without cerebrospinal fluid; equal cell numbers 0.72 to 0.82; without a
reference in the uniform medium, dendrites alike 0.12 and 0.18, inhibitory types alike 0.36 and 0.36, mouse counts -0.04 and -0.07 (line, point). This plan tests that on new seeds.

## Scores

For each probe the logarithm (base 10) of power is averaged over 10 to 30 Hz and over 40 to 100 Hz at every depth, then over the seven probes. A depth factor shared by all frequencies adds the same amount to both bands and cancels in
their difference; dividing a frequency by its maximum over depth, as in the template, adds a constant and changes nothing.

- `contrast`: Pearson correlation over the 21 depths of (alpha/beta minus gamma) between model and template.
- `slope`: least-squares slope over depth of that difference, in log10 units per cortical thickness (template: 0.31). It gives the size that a correlation hides.
- `tilt`: the same slope for the mean of the two bands, that is of the profile they share. The template has relative power only, so it has no counterpart for this.
- Also stored: the slopes of each band, `contrast_rel` (the difference of relative power, as in the exploratory analysis), `r_ab` and `r_gm40`.

With these scores the stored maps gave (exploratory; line and point source): base 0.74 to 0.93, slope 0.15 to 0.33; equal cell numbers 0.75 to 0.95, slope 0.15 to 0.40; without a reference in the uniform medium, dendrites alike 0.28, inhibitory
types alike 0.30 and 0.22, mouse counts -0.01 and -0.14.

## Runs

base, same_dendrites (view of base), one_type, mouse as in P25 and P28; equal_counts as in P27; 0.2 ms; simulation, dendrites, probes and electrode models as in P28. Media uniform and csf; references none, pia and shank, that is six views.
The same currents are also scored with the power of single cells only (`self`, no cross-power between cells).

## Rules

| id | question | rule |
|---|---|---|
| V1 | Does base have the difference between the bands? | in each of the six views: "present" if the 95% t intervals of `contrast` and of `slope` are above zero with both electrode models, else "not shown" |
| V2 | Do equal cell numbers leave it as it is? | equal_counts minus base, in each view, for `contrast` and for `slope`: "within the limit" if the 90% interval lies within 0.10 with both electrode models (for `slope` 0.10 is a third of the template's); "changed" if the 95% intervals exclude zero on the same side with both; both may hold; else "not settled" |
| V3 | Which changes lower it? | same_dendrites, one_type and mouse minus base, `contrast`, for none and shank in both media (12 tests, line source, Holm): "lowered" if the corrected p is below 0.05 and the 95% interval is below zero with both electrode models, else "not shown". Read only where V1 is present, else "no difference to lower" |
| V4 | Do equal cell numbers change the shared profile? | equal_counts minus base, `tilt`, in each view (six tests, line source, Holm): "steeper" (more power with depth) or "flatter" if the corrected p is below 0.05 and the 95% intervals lie on that side with both electrode models, else "not shown" |

Reported without a rule: pia in V3, the changes of `slope` in V3, `self` and network minus `self`, and all other scores of every circuit.

What the paper will say:

- V1: the difference between the bands is present in the views named; "in all views tested" only if all six are. It does not say that the difference is the same in all. If no view shows it, the paper says that the model does not show the motif as a
  difference between bands, and the title and abstract are changed.
- V2: "within the limit" for both scores: cell numbers change the difference by less than the limit, in the views named. "Changed and within the limit": a small change, with its size. "Changed" or "not settled": the paper says so and does not call the
  difference unaffected.
- V2 and V4 together: only where V2 is within the limit for both scores and V4 is "steeper" or "flatter" does the paper say that cell numbers act on the profile that the bands share and not on their difference.
- V3: each change is named with the views in which it lowers the match of the difference, and with the change of `slope`. "Not shown" is not reported as absence.
- `self`: by view; where it is present, the difference does not need cross-power between cells there, and network minus `self` is given.
- The exploratory analysis is reported as such; the numbers in the main text are those of P30.

No seed is repeated, dropped or added after its scores are seen.

Changes before any scored run, after an outside review: logarithms, so that a shared depth factor cancels; `slope` in V1 and V2; V4; wording for each outcome.

Limits: as in P28. The template is a mean over areas of relative power, so its logarithm is not the mean of the areas' logarithms.
