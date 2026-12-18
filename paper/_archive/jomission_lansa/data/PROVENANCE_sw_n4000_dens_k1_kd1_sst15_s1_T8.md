# Provenance: sw_n4000_dens_k1_kd1_sst15_s1_T8 (recorded 2026-11-28)

Status legend: observed = checked by hash, by reading a source in this record, or by re-running the command given in section 2; inferred = reasoning from observed items.

## 1. Artifact chain

| Item | Path | sha256 | Status |
|---|---|---|---|
| Run record | results/laminar_e2/sw_n4000_dens_k1_kd1_sst15_s1_T8.json | a17869ecf68c41790821010e8779cccff0fa5e3783cb08807c9c0678393d34f0 | observed; manifest line 211 |
| Sample arrays | results/laminar_e2/sw_n4000_dens_k1_kd1_sst15_s1_T8.npz | b46bffb77e27048159681077cd8dd605781b038faae3d29f3a7a7fd43e83b152 | observed; 3738611 bytes, 22 members; stored with Git LFS in this branch; manifest line 268 |
| Details JSON, used | results/viz/paper_w3/sw_n4000_dens_k1_kd1_sst15_s1_T8_details.json | 9b4f66ec4f3376f740df9f4d3f4a09146f3983c4c9aa7ff3d99c9510f02a9ca0 | observed; manifest line 212; reproduced byte-exact by the producer at 536c401 (section 2) |
| Details Markdown, used | not tracked in this branch | 4decaaa8f760c3b045cfc479ec8bd07a32b5bf2a774c92145a95569e62ad5483 | observed; reproduced byte-exact by the producer at 536c401 (section 2); not in manifest |
| Details JSON, rejected | committed at 21b2697 | e3a7b697ac8d0a67901b03d7b8272f743a8600b81429547006dd20da122c2041 (git blob d9d2d078...) | observed; CRLF on 1075 lines; not reproduced by the producers at 536c401 or 21b2697; replaced in this branch by the used copy |
| Details Markdown, rejected | tracked at 21b2697 and in the parent working copy | 7e2a515aa5fca8fe1e0fb24dfd2623c7831a9c2a674bcb54aeb726ff9a717615 | observed; not in manifest; not reproduced by the producers at 536c401 or 21b2697; the file tracked with the rejected JSON |
| Details JSON, HEAD producer | regenerated at 21b2697 | b57ef68db75bb21a7b15dd0c5740e2e14768fd856c820a557a912704eee33d28 | observed; reproduced byte-exact by the producer at 21b2697; not in manifest; differs from the used copy in the notes line only (observed earlier) |
| Details Markdown, HEAD producer | regenerated at 21b2697 | 2ad8085bbc347737b087dc65ac199cedf8eea999456ec67e7099b7c3d7b07058 | observed; reproduced byte-exact by the producer at 21b2697; not in manifest |

The used JSON is the only candidate that matches the manifest. It replaces the rejected bytes at the same path, so the manifest is unchanged. Git history keeps the rejected bytes.

## 2. Producer and inputs

- Run: scripts/run_e2_stack.py at commit 5992eb736979e731aba788892346761926393cfc (run record `git_sha`), JaxFNE 0.5.9 (run record `jaxfne_version`). The recorded `jaxfne_file` is a macOS temporary path, so the run host was a Mac (observed from the record).
- Run record gaps: `jaxfne_source` not recorded; `git_dirty` not recorded (observed from the record).
- Writer: the `np.savez_compressed` call that writes the sample arrays is identical at 5992eb7 (run_e2_stack.py lines 92-93) and at HEAD (lines 107-108) (observed).
- Other writer changes between 5992eb7 and HEAD: the JAXFNE_EDGE_DELIVERY runtime option, the sst time-constant source (`mods.get("sst")` replaced by `cs.sst_taus(lay, sizes)`), and the git dirty flag and JaxFNE source fields (observed from `git diff 5992eb7 HEAD -- scripts/run_e2_stack.py`). These are not checked against this run's output (inferred: they may not affect this run if the sst value is uniform).
- Analysis: scripts/e2_paper_block.py reads the run record and the sample arrays (line 105) and writes the details JSON and Markdown.
- RWS code: scripts/e2_motif_figure.py `rws()` and its constants are unchanged between 5992eb7 and HEAD. The only change in that file in that range is the shuffle p-value helper `p_ge` (observed from the diff). The `p_ge` change can alter a p value only when a null value equals the observed contrast within rounding.
- Reproduction (observed 2026-11-28): in a clone of the parent checked out at a commit, run `python scripts/e2_paper_block.py sw_n4000_dens_k1_kd1_sst15_s1_T8 --results-dir <parent>/results/laminar_e2 --out-dir <dir>` with OMP, OPENBLAS and MKL threads set to 1 and MPLBACKEND=Agg. At 536c401 the outputs are JSON 9b4f66ec... and Markdown 4decaaa8.... At 21b2697 they are JSON b57ef68d... and Markdown 2ad8085b.... Both runs exit 0.
- The arrays were not regenerated (section 5, O2).

## 3. Attribution of the RWS constants

- Delay 6 ms and coefficient 1.65 are the RWS values of Mazzoni A, Lindén H, Cuntz H, Lansner A, Panzeri S, Einevoll GT (2015). Computing the local field potential (LFP) from integrate-and-fire network models. PLoS Comput Biol 11(12): e1004584 (observed by reading the PMC full text, PMC4682791, in two independent reads on 2026-11-28).
- The paper states the RWS form as a delayed AMPA term minus a scaled GABA term (Eq. 4, Results "New class of LFP proxies"), with the AMPA delay 6 ms and the GABA delay 0. It states that alpha is set to the average over depths of the optimal weighted-sum values, 1.65, and that the excitatory population sets the proxy (observed).
- The code uses magnitudes of conductance-based currents, `|g (V_ref - E_rev)|` (scripts/e2_motif_figure.py lines 60-74). The paper's Eq. 4 has no absolute-value bars. The paper states that "the magnitude of the AMPA currents locally sums with the magnitude of the GABA return currents" (observed). The magnitude form is therefore a reading of the paper's convention, not a copy of its equation (inferred).
- The paper's per-depth fitted values and its figures were not checked against the code or the record (observed).
- The table rows in tables/sw_n4000_dens_k1_kd1_sst15_s1_T8_details.tex (lines 175-176) carry the record's source label "Mazzoni et al. 2015 (e2_motif_figure.py; plan section 0)". That label is a citation. The checked content is Methods line 110 and this section.

## 4. Date correction

The manifest entries for this record were set in commit 536c401 (observed: committed 2026-11-19T11:31:37-06:00, message "LANSA stage 10 round 2"). Commit messages 20e2742 and 5d3bed7 give 2026-11-11 for those entries. This record is the correction. No history was rewritten.

## 5. Open items

| ID | Item | Decision owner |
|---|---|---|
| O1 | The producer at 21b2697 writes JSON sha b57ef68d..., not the manifest JSON sha 9b4f66ec.... Rerunning the producer at 21b2697 fails the manifest. The notes line differs: the manifest JSON predates the owner ruling of 2026-11-24 on the JaxFNE minimum version; the 21b2697 JSON carries it. Repair options: keep the used JSON (current state), or update the manifest to the 21b2697 JSON. | Owner |
| O2 | The sample arrays were not regenerated. A regeneration needs JaxFNE 0.5.9 and the 5992eb7 runner; the original run host was a Mac (observed from the run record). The reproduction in section 2 uses the stored arrays, so it shows equivalence for the JSON's content, not that the arrays come from a fresh run. | Engineering |
| O3 | Resolved by owner decision on 2026-11-28: the sample arrays are stored with Git LFS and listed at manifest line 268. | Owner |
| O4 | The used Markdown (4decaaa8...) is not tracked in this branch. The Markdown tracked at 21b2697 (7e2a515a...) belongs to the rejected pair and is not in the manifest. | Engineering |
