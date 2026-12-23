# OPEN-80 closed: delay-free transfer function (defect D-1)

**Defect.** The first LANSA manuscript wrote `H(ω) = (iωI − J)^{-1}` (`sections/methods.tex:73`), which leaves out the
2 ms synaptic delay of the reference circuit. The owner ruled on 2026-11-29 that the formula must be replaced or labelled
as an approximation.

**Closed by LANSA v6**, the current manuscript (HN, 2026-12-22). In `paper/jomission_lansa_v6/main.tex:166-175`:

- The circuit response is `R(ω) = [iωI − A(ω)]^{-1}`, with a frequency-dependent `A(ω)` defined as "the effective Jacobian
  including delays".
- The linearized relation is described as "an organizing framework rather than an exact generative identity for the
  nonlinear spiking network".

No delay-free form remains in the main text or supplement of a current manuscript under `paper/`.

**Not changed.** The first manuscript keeps the old formula in `paper/_archive/jomission_lansa/`, because archived versions
stay byte-identical. Do not reuse that equation from it.
