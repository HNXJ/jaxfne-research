# Zhang et al. 2025, spatial prediction in visual cortex: unscored draft

Paper: Zhang Q, Grødem S, Gracias A, Lensjø KK, Fyhn M, Stringer C, Pachitariu M (2025), "Spatial predictive coding in visual cortical neurons", bioRxiv, doi:10.1101/2025.09.17.676794 (preprint, not peer reviewed).

**Parked (HN 2026-12-27, answer given in another session and relayed).** The omission rule covers this paper. Nothing runs or is tuned until the blind omission test is done, and the questions on the criteria (items 1 and 2 below) wait with it.

**Status: draft, not scored, not to be run.** 0 of 31 panels have a verdict. Nothing here is a replication result.

The paper reports experiments and publishes no model. The model here is therefore new: an AdEx sheet with a baseline and four candidate mechanisms (synaptic depression, a slow H state, ephaptic coupling, H state plus ephaptic coupling). That is why the work sits in this repository and not in jaxfne.

`original/` holds the files as they were written in jaxfne on 2026-12-18, byte for byte. Where each came from, and what the move breaks: [PROVENANCE.md](PROVENANCE.md).

## Open before any run

1. **Was criteria v2 approved?** The files disagree.
   - `original/RESULT_P3.md`: v2 "approved by Hamm 2026-12-18", quoting "approve v2 and run it". `original/README.md` also lists v2 as approved.
   - `original/PREREG_P3_v2.md`: its title and status line say "not yet approved for scoring". The commit that pinned it (`1ab3751b`) says "v2 not approved for scoring". The approval may have come after that commit; no file settles it.
2. **Criteria v3 is only proposed; the owner decides.** It asks for a decision on three changes: network size (400 neurons, not 4,000), how the four-region p-value lists count, and dropping the effect-size rule. It also changes more than it asks about:
   - the time windows used for several panels, the anesthesia panels, and the calibration rule (its items 4 to 6);
   - the number of test trials. Its item 7 says 6 per condition is "unchanged from v2", but v2 section 5 says 60 test trials with the manipulations interleaved.
3. **Omission rule.** `AGENTS.md`: "no omission outcome informs substrate construction or appears in Pages before blind omission". Three facts bear on it:
   - The paper has panels where a gray screen replaces an expected image (2D, 2E, 2G, 2H, 3F, 3G). The criteria contain published p-values for three of them (2E, 2H, 3G).
   - The calibration step in `original/run_scoring.py` uses the model's own response in that gray-screen condition to choose the mechanism strengths. It treats that response as spontaneous rate, and v3 calls the rule "outcome-blind".
   - The smoke mode simulates the same condition, and `original/RESULT_P3.md` reports one smoke run.

   As written, the calibration step appears to conflict with the rule. The owner decided on 2026-12-27 that the rule covers this paper. Until the blind omission test is done: no run, no tuning, and no use of this model or its parameters in another model.
4. **Transcribed values.** v1 has the Figure 1E p-values wrong; v2 corrects them. `original/SOURCE_P1.md` asks for a second reader to check every value against the PDF before scoring. These files hold no record of that check.
5. **Code.** Scoring is not written: `score_mice` in `original/run_scoring.py` raises `NotImplementedError`. Its panel table is also incomplete: 2G, 2H, 5G, 5H and S2B have no comparisons, 2E has one p-value of twelve, 1H and 2B have one of eight, and S2A names a condition that does not exist (`nov_anes`). The status list in `original/RESULT_P3.md` is older than the code: it calls the static paradigms and the calibration grid missing, and both exist.

`original/results.json` is the output of an earlier, simpler model (`original/spatial_predictive_zhang2025.py`) on a summary measure. It has the standard, novel and trained-control conditions, no omission condition, and it is not a panel score.
