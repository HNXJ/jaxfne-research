# LANSA P28: reference, brain surface and the effects on gamma

Declared 2026-12-30, after P27 and before any scored P28 run. Seeds 1701 to 1708, not used before for LANSA; no others are scored.

P27 scored the unchanged network with other references. `r_ab` (line, point) was 0.84 and 0.90 with a reference above the pia, -0.02 and 0.09 with none, -0.74 and -0.78 with one below the cortex,
-0.15 and -0.10 with the mean of the contacts, and -0.29 and -0.27 for the CSD. `r_gm40` was positive in all of these but the mean of the contacts (0.00 and -0.18).

The recordings behind the template show part of this. Mendoza-Halliday et al. 2024 (doi 10.1038/s41593-023-01554-7) recorded against a reinforcement tube in metallic contact with the entire length of the probe; with bipolar
derivation or CSD, relative power peaked in superficial layers at all frequencies (their Extended Data Fig. 9). Questions:

1. Does the network have both gradients with a reference like the one of the recordings, and with a more realistic brain surface?
2. Does it lose the alpha/beta gradient, and keep that of gamma, with bipolar derivation and CSD, as the recordings do?
3. All effects on gamma were measured with the pial reference. Do the five main ones hold with other references?

## Runs

The circuits of P25 at 0.2 ms: base, one_type, kinetics_charge, mouse, both_kept, layer_lost, and base seen with the same dendrites in all layers (`same_dendrites`). Simulation, dendrites, probes, electrode models and scores are those of P27.
Every circuit is scored in four media, from the same currents (tissue 0.30 S/m, plane at the pia):

| medium | above the pia |
|---|---|
| uniform | the same conductor, as before |
| csf | cerebrospinal fluid, 1.79 S/m (Baumann et al. 1997, doi 10.1109/10.554770), without an upper end |
| layer | 1 mm of this fluid under an insulator |
| insulator | an insulator |

The potential is computed with images of the sources in the planes (for `layer` a series of 13 reflections). The electrode models are applied to an image as to its source.

| reference | potential |
|---|---|
| pia, guide, deep, none, mean, csd | as in P27 |
| shank | minus the mean potential along the probe from the lowest contact to 1 mm above the pia, sampled at the contact spacing or finer |
| bipolar | differences of neighbouring contacts, compared with the template at the midpoints |

In `insulator` only none, mean, csd, bipolar and deep exist.

## Rules

A gradient counts as "present" if the 95% t interval of its score lies above zero with both electrode models, as "with one electrode model" if this holds for one of them, else "not shown"; as "reversed" if both intervals lie below zero.

| id | question | rule |
|---|---|---|
| S1 | Which gradients does base have, in each medium? | the four words above, for none, pia and shank |
| S2 | Does the surface raise `r_ab` without a reference? | csf and layer minus uniform, `none`, base: raised if the 95% interval is above zero with both electrode models |
| S3 | Do the five effects on `r_gm40` hold with other references? | same_dendrites, one_type, kinetics_charge, mouse (minus base), layer_lost (minus both_kept), for none and shank in uniform, csf and layer: holds if the 95% interval is below zero with both electrode models and the Holm-corrected p (five tests per medium and reference, line source) is below 0.05. Read only where S1 finds gamma present in base, else "no gradient to lower" |
| S4 | Does base show the split of the recordings? | shown if, for bipolar and for csd in the uniform medium, `r_gm40` is present and `r_ab` is not shown or reversed |

Reported without a rule: all other media, references and scores, the depth of the highest power, both gradients of every circuit, rates and drive.

What the paper will say: a gradient is claimed only together with the references and media in which it is present. If alpha/beta is not present with `shank`, the paper says that the model does not give this gradient with the
reference that the recordings are reported to have used. If it is present with a reference above the pia or with a boundary only, the paper says so and calls it a gradient of the referenced potential, not of the sources. "Not shown" is not
reported as absence. If S4 is not shown, the paper says that the model misses this property of the recordings. Effects that do not hold are named. Title, abstract and conclusions are changed to fit. The other factors that changed
gamma in P23 and P24 were measured with the pial reference only, and the paper says so. No seed is repeated, dropped or added after its scores are seen.

Limits: the planes are flat, the tissue is isotropic, and the insulator stands for dura and bone, which conduct a little. The tube is taken as an average of the potential without its own effect on the field; its true weighting along the probe
is not known, and it also touched tissue that is not modelled. The reference of the recordings of Mulvey et al. was not found. The media change only the computed field, not the ephaptic input to the cells.

Changes before any scored run, after an outside review of the plan and code and a search of the literature: kinetics_charge, the media `layer` and `insulator`, the references shank and bipolar, S4, the wording for each outcome, and two tests.
