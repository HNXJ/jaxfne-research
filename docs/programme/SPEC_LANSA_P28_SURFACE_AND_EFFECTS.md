# LANSA P28: does a conductive brain surface restore the alpha/beta gradient, and do the gamma effects hold without a pial reference?

Declared 2026-12-30, after P27 and before any scored P28 run. Seeds 1701 to 1708, not used before for LANSA; no others are scored.

P27 found that the alpha/beta gradient of the network needs a reference above the pia: `r_ab` was 0.84 and 0.90 (line, point) with the pial reference, -0.02 and 0.09 with none, and -0.74 and -0.78 with a
reference below the cortex. Gamma was positive with each of these. Two questions follow.

1. The model tissue is homogeneous and has no boundary. Cerebrospinal fluid conducts about six times better than cortex, which lowers potentials near the surface, as a reference there does. Does such a boundary
   give the alpha/beta gradient without a reference?
2. All effects on gamma were measured with the pial reference. Do they hold without it?

## Runs

The circuits of P25 except `kinetics_charge`, at 0.2 ms: base, one_type, mouse, both_kept, layer_lost, and base seen with the same dendrites in all layers (`same_dendrites`). Simulation, dendrites, probes, electrode
models, references and scores are those of P27.

Every circuit is scored in two media, from the same currents:

| medium | definition |
|---|---|
| uniform | homogeneous conductor, 0.30 S/m, as before |
| csf | plane at the pia; fluid of 1.79 S/m above it, without an upper end. In the tissue each source has an image of strength k = (0.30 - 1.79)/(0.30 + 1.79) = -0.713 at the mirrored depth; in the fluid the potential of a source is multiplied by 1 + k |

The electrode models are applied to the image as to the source. The references `pia` (-0.70) and `guide` (-0.80) then lie in the fluid.

## Rules

A gradient counts as present if the 95% t interval lies above zero with both electrode models.

| id | question | rule |
|---|---|---|
| S1 | Are the gradients of base present in the csf medium without a reference, and with the pial one? | present, for `none` and for `pia`, each gradient on its own |
| S2 | Does the csf medium raise `r_ab` without a reference? | csf minus uniform, `none`, base: raised if the 95% interval is above zero with both electrode models |
| S3 | Do the effects on `r_gm40` hold without a reference? | for each medium, the four effects same_dendrites, one_type, mouse (minus base) and layer_lost (minus both_kept): holds if the 95% interval is below zero with both electrode models and the Holm-corrected p (four tests per medium, line source) is below 0.05 |

S1 with `pia` repeats a known result in a new medium. Reported without a rule: all other references and scores, the depth of the highest power, both gradients of every circuit, rates and drive.

If alpha/beta is not present without a reference in either medium, the paper says that the alpha/beta gradient of this model comes from the reference and not from the sources alone, and the title, abstract and conclusions
are changed to fit. If it is present only with the boundary, the paper says so, and that this boundary is idealised. Effects that do not hold without a reference are named in the abstract or the limits.
No seed is repeated, dropped or added after its scores are seen.

Limits: the fluid has no upper end, while the real layer is thin and lies under bone and dura, which conduct poorly; the plane is flat; tissue is isotropic; the probe and its guide tube are not modelled. The boundary changes only the
computed field, not the ephaptic input to the cells.
