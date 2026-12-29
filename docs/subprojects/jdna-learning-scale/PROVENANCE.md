# Provenance

Moved on 2026-12-26 from [HNXJ/jaxfne](https://github.com/HNXJ/jaxfne), folder `artifacts/etudes/jdna/fractal/learning_scale/`, at commit `9c9d3ca1`, the last commit of the study there.
Every file moved then, except this one, `README.md` and the storyboard `slides/main.md`, is a byte-for-byte copy. Tests 10 to 14 were written here: `SPEC_DEPTH.md`, `RESULTS_DEPTH.md`, `depth.py`,
`protect.py`, `deep.py`, `many.py`, `genomes/HG45.json`, `genomes/HK57.json`, `genomes/HK57E.json`, `data/depth_test*` and `exploratory/`; their commit ids are commits of this repository unless the text says jaxfne. All commit ids in `SPEC.md`, `RESULTS.md` and the other files of `data/` are commits of jaxfne, not of this repository.
Paths in the text such as `../SPEC.md` or `artifacts/etudes/jdna/fractal/SPEC.md` mean the older folder of the fractal compiler, which stays in jaxfne.

## Which commit fixed the rules, and which one holds the result

| Step | Rules fixed | Result recorded |
|---|---|---|
| Stage 1 | `aa54a1d3` (spec), `4756bbbb` (code and amendments), 2026-12-23 | `a69f0939` |
| Added controls, check of the strict score, stage 2 | `a69f0939`, 2026-12-23 | `cbb05654`, `d237bb9a` |
| Three learned levels | `d237bb9a`, 2026-12-24 | `7ffa2921` |
| Tests 1 to 3 | `8202d601`, 2026-12-24 | `af59937e` |
| Test 4 | `9bb3b0ff`, 2026-12-24 | `64eae78d` |
| Test 5 | `cf727992`, 2026-12-25 | `3064174d` |
| Test 6 | `47432607`, 2026-12-25 | `72b09713` |
| Test 7 | `92408682`, 2026-12-25 | `9272cc34` |
| Test 8 | `9272cc34`, 2026-12-25 | `3353a884`, text `ad196eba` |
| Test 9 | `9986258b`, 2026-12-25; notes during the runs `7c0d9c6c`, `97dbbc74` | `39cef815`, text `4f85c606` |
| Test 9, secondary reading | `7c0d9c6c`; program `370fb980` | `9c9d3ca1` |

The next five steps have their commits in this repository:

| Step | Rules fixed | Result recorded |
|---|---|---|
| Test 10 | `db407f4b`, 2026-12-27 | `b4d48f7a`, completed `b266456f` |
| Test 11 | `0dd88eda`, 2026-12-27 | `25100ab6`, corrected `2a18ccb8` |
| Test 12 | `22a25ef0`, 2026-12-27; amendment `f814eda6`, before any readout after learning | `dc254689` |
| Test 13 | `6de0d2ba`, 2026-12-27 | `5680e687`, corrected after the recomputation in the next commit of `RESULTS_DEPTH.md` |
| Test 14 | `fa46de52`, 2026-12-28; after an outside review `95987fae`, before any run | `3ce9aafb`, wording corrected after the recomputation in the next commit of `RESULTS_DEPTH.md` |

The learning rule with a resting weight (`instar_rate`, `instar_gate`) entered the simulator in jaxfne `f9077345`, was corrected after review in `6c13df73`, and is in jaxfne `dev`; it is off by default.

## Running the programs

New runs are started inside jaxfne, where the programs find their simulator and record its commit: check out jaxfne `9c9d3ca1`, set `JDNA_CONTEST_CODE` to
`docs/subprojects/jdna-contest/code` of this repository (the unchanged benchmark of the first contest), and run in `artifacts/etudes/jdna/fractal/learning_scale/`:

```
python resting.py run paired 62 --out <folder outside the checkout>/paired_62.json      # one network of test 9, about 5 GB of GPU memory
```

An output file inside the checkout counts as an uncommitted change and blocks the next run.

`depth.py`, `protect.py`, `deep.py` and `many.py` (tests 10 to 14) run in this folder, with `PYTHONPATH` set to a jaxfne checkout at `9c9d3ca1` and `JDNA_CONTEST_CODE` as above.

`resting.py run` stops with an error in this folder, because it asks git about the simulator's sources.
The steps that only read stored runs (`resting.py verdict`, `resting.py secondary`) and the small model (`surrogate.py`) do not ask git; for them set `PYTHONPATH` to a checkout of
jaxfne `dev`, and `JDNA_CONTEST_CODE` as above. The programs add the folder five levels above themselves to the import path, so a clone directly under the root of the disk can fail with an `IndexError`.
