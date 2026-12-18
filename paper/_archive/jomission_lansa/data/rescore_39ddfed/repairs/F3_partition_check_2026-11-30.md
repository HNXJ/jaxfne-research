# F3 receipt: record partition in INTEGRITY_AUDIT.md §3 (2026-11-30)

Checked against: `data/sources_sha256.txt` (281 lines, 281 distinct paths) and `data/rescore_39ddfed/retrace/*.json`
(34 files, `records_read[]`: path, sha256, in_manifest). Commit of the check: f31c471 + F5 (bdcd894). Read-only.

## Counts

| Quantity | Audit §3 | Mechanical result | Basis |
|---|---|---|---|
| Distinct record path strings read | 353 | 353 | `jq` over `records_read[].path`, `sort -u` |
| Path strings with `in_manifest` true | 218 | 218 | row flags |
| Path strings with `in_manifest` false | 136 | 136 | row flags |
| Path strings flagged both ways | not stated | 1 (`results/laminar_e2/t1_kd1_n4000_s1_T8_verdict.json`) | one row sha 54bf85…, one row "not computed" |
| 218 + 136 | 354 | 354 vs 353 distinct | the one both-way path is counted twice |
| Exact-string membership in manifest | not stated | 171 in, 182 not | `comm` on byte-sorted lists |
| Membership after stripping `/home/hamm/workspace/dev/jomission-lansa/` and the scratchpad prefix | not stated | 305 distinct files: 172 in, 133 not | 52 absolute-path reads are aliases of repo-relative paths |
| Hash mismatches, manifest vs read, where both present | not checked per record | 0 | normalized join on path |
| Read rows with sha "not computed" | not stated | 1 file | the both-way path above |

## Reading

- The audit's 353 is the count of distinct path strings. The same files are read under two spellings (absolute
  path into the sibling `jomission-lansa` checkout, and repo-relative), so 353 strings are 305 files.
- The audit's 218/136 split is the sum of row flags. Against exact path strings the flags do not reproduce: 47
  flagged-true strings are absent from the manifest by exact string. After normalization the flags agree with
  membership on every row except one (the both-way verdict file, flagged false although it is in the manifest).
  Membership of the 305 files is 172 in, 133 not.
- Every hash that can be compared agrees with the manifest. This is the only part of the audit's pinning claim that
  the mechanical check supports, and it covers only the reads that carry a sha.
- Manuscript text: `grep` of `paper/jomission_lansa/sections`, `tables`, `backmatter`, `supplement`, `main.tex` finds
  none of 218, 136 or 353. The partition is in the audit record only; no sentence of the manuscript depends on it.

## Status

- Audit §3 numbers: not reproduced as stated. Corrected numbers above. Audit file not edited here (a record; a correction
  is additive, per the artifacts rule). Owner or a follow-up writer decides whether §3 gets a correction note.
- C4.3 (cited records hashed or stated unavailable): the 133 normalized files not in the manifest remain unhashed in
  the manifest; the text does not state this per record. Not repaired here.

## Commands (reproduce)

```
jq -r '.records_read[]? | [.path,.sha256,(.in_manifest|tostring)] | @tsv' retrace/*.json | sort -u   # 355 rows
cut -f1 rows | sort -u | wc -l                                                                     # 353
awk -F'\t' '$3=="true"{print $1}' rows | sort -u | wc -l                                           # 218
awk -F'\t' '$3=="false"{print $1}' rows | sort -u | wc -l                                          # 136
sed -E 's#^/home/hamm/workspace/dev/jomission-lansa/##; s#^/tmp/claude-1000/[^/]+/[^/]+/scratchpad/score_39ddfed/##' rows | sort -u   # 305 files
awk '{print $2"\t"$1}' data/sources_sha256.txt | sort -u                                           # manifest, 281
```
(`LC_ALL=C` for every `sort` and `comm`.)
