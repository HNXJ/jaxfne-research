# Provenance

Moved on 2026-12-26 from [HNXJ/jaxfne](https://github.com/HNXJ/jaxfne), folder `artifacts/etudes/jdna/fractal/learning_scale/`, at commit `9c9d3ca1` (branch `_temp_jdna_learning_scale`).
Every file except this one and `README.md` is a byte-for-byte copy. All commit ids in `SPEC.md`, `RESULTS.md` and `data/` are commits of jaxfne, not of this repository.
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

The learning rule with a resting weight (`instar_rate`, `instar_gate`) entered the simulator in jaxfne `6c13df73` and is in jaxfne `dev`; it is off by default.

## Running the programs here

They need a jaxfne source that contains `6c13df73`, and the unchanged benchmark of the first contest, which is in this repository:

```
export PYTHONPATH=<checkout of jaxfne dev>
export JDNA_CONTEST_CODE=<this repository>/docs/subprojects/jdna-contest/code
python resting.py run paired 62 --out paired_62.json      # one network of test 9, about 5 GB of GPU memory
```

The programs also add a folder above their own to the import path, which was the root of jaxfne at their old place. Here that folder holds no jaxfne, so `PYTHONPATH` decides.
A run records the commit of the repository it is started from; for new runs from here that is a commit of jaxfne-research, so note the commit of jaxfne as well.
