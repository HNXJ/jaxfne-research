# Zhang et al. 2025, spatial prediction in visual cortex: unscored draft

Paper: Zhang Q, Grødem S, Gracias A, Lensjø KK, Fyhn M, Stringer C, Pachitariu M (2025), "Spatial predictive coding in visual cortical neurons", bioRxiv, doi:10.1101/2025.09.17.676794 (preprint, not peer reviewed).

**Status: draft, not scored, not running.** 0 of 31 panels have a verdict. Nothing here is a replication result.

The paper reports experiments and publishes no model. The model here is therefore new: an AdEx sheet with four candidate mechanisms and a baseline (synaptic depression, a slow H state, ephaptic coupling, H state plus ephaptic coupling). That is why the work sits in this repository and not in jaxfne.

`original/` holds the files as they were written in jaxfne on 2026-12-18, byte for byte. Where each came from, and what does not work after the move: [PROVENANCE.md](PROVENANCE.md).

## Open before any run

1. **Was criteria v2 approved?** The files disagree.
   - `original/RESULT_P3.md`: v2 "approved by Hamm 2026-12-18", quoting "approve v2 and run it". `original/README.md` also lists v2 as approved.
   - `original/PREREG_P3_v2.md`: its title and status line say "not yet approved for scoring". The commit that pinned it (`1ab3751b`) says "v2 not approved for scoring". The approval may have come after that commit; no file settles it.
2. **Criteria v3 is only proposed.** It changes the network size, how the four-region p-value lists count, and the effect-size rule. The owner accepts or rejects each change.
3. **Omission rule.** `AGENTS.md`: "no omission outcome informs substrate construction or appears in Pages before blind omission". The paper has panels where a gray screen replaces an expected image (2D, 2E, 2G, 2H, 3F, 3G), the criteria contain published p-values for three of them (2E, 2H, 3G), and the runner simulates those conditions. Whether that breaks the rule for this repository's own omission work is not clear-cut. The owner decides; until then no run, no tuning, and no use of this model in another substrate.
4. **Transcribed values.** v1 has the Figure 1E p-values wrong; v2 corrects them. `original/SOURCE_P1.md` asks for a second reader to check every value against the PDF before scoring. These files hold no record of that check.
5. **Code.** The per-panel scorer is not written: `score_mice` in `original/run_scoring.py` raises `NotImplementedError`. The rest of the open technical list is in `original/PORT_SPEC.md` section 5 and `original/RESULT_P3.md`.

`original/results.json` is the output of an earlier, simpler model (`original/spatial_predictive_zhang2025.py`) on a summary measure. It has the standard, novel and trained-control conditions, no omission condition, and it is not a panel score.
