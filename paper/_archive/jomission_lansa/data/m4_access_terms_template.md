# M4 access terms: template (owner decision; no rights are asserted here)

Status: TEMPLATE. Every field marked [OWNER] is blank until the owner decides. No archive is published and no DOI is
created by this file. Candidate commit and archive contents are recorded in `m4_archive_manifest.tsv`.

## 1. Classes of material

| Class | Contents | Proposed treatment | Rights |
|---|---|---|---|
| A. Repository derivatives | 281 hash-manifest files, 33 LFS objects, 25 code files at commit-pinned blobs (`code_provenance.tsv`) | Proposed for archive, content-addressed (manifest) | [OWNER] |
| B. Observed LANSA maps | `docs/laminar_motif/data/lansa_density_X.json`, `docs/laminar_motif/data/lansa_lfp_Y.json` (tracked; not in the hash manifest) | Excluded from the archive; not redistributed | [OWNER] |
| C. Published source data | LANSA preprint data as cited (Mulvey 2024) | Cited, not redistributed by this package | [OWNER] |
| D. Raw recordings | Not in this repository | Not in scope | UNKNOWN |

Rule applied: a file is proposed only when its class is A. Class B is never copied into an archive without an owner
decision on its access terms.

## 2. Fields the owner must complete

- Access statement for class A (who may obtain the files, and under what terms): [OWNER]
- Access statement for class B (if any access is granted, and to whom): [OWNER]
- Archive location for class A (repository, version, immutable identifier): [OWNER]
- DOI for the archived version (owner-reserved; none exists): [OWNER]
- Concept DOI and version for JaxFNE (0.5.8 and 0.5.9; see `m4_dependencies.md`): [OWNER]

## 3. Checks that must pass before the owner signs off

1. `sha256sum -c` of the 281-file hash manifest, run in a clone at the archived commit with LFS content: PASS at
   341ca43 (see the rescore report).
2. Every LFS object in the archive set downloads from the archive location and its content hash equals its LFS oid.
3. Every code row's commit is an ancestor of the archived branch tip and its blob SHA-1 matches the tree.
4. Class B files are absent from the archive and from any mirror of it.
