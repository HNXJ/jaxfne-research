# Provenance

Moved on 2026-12-25 from the public repository `HNXJ/jaxfne`, branch `_temp_zhang2025-lane`, tip `fb98a3476b22d4d2490650b0c367d5457e34cc55`, base `cccb0b21`. The branch was never merged into jaxfne `dev`. The files in `original/` are unchanged copies from that tip.

## Original commits, oldest first (all 2026-12-18)

| Commit | Message |
|---|---|
| `1e0aa0db853dc1e214f790040020154f777faacb` | wip(zhang2025): paper-lane draft (SOURCE, PORT_SPEC, PREREG v1 for owner review); summary model kept as preliminary |
| `1ab3751b02dbf0a8e9cdc48044907c5d866f7874` | zhang2025: pin PREREG v1 (approved by Hamm) and v2 (1E transcription correction); v2 not approved for scoring |
| `a44928038109b8eb703c70cdf305526c590ffae3` | wip(zhang2025): lane model + runner (smoke ok), RESULT_P3 status: not scored |
| `4e2aced52c68fc6f7498bc128d4db52273e87d11` | wip(zhang2025): runner with static paradigms and calibration; PREREG v3 proposed (not approved) |
| `fb98a3476b22d4d2490650b0c367d5457e34cc55` | seal(zhang2025): lane checkpoint, status and next steps; not scored |

## Files

Check with `sha256sum` inside `original/`. The jaxfne folder `L` is `artifacts/etudes/papers/zhang2025_spatial_predictive`.

| File | Path in jaxfne | sha256 |
|---|---|---|
| `PORT_SPEC.md` | `L/` | `205051a2cfbabf7c8775c2dc1729bab1f1cd83c831932df42921c90c2f4ca014` |
| `PREREG_P3.md` | `L/` | `299190258213feee2acee3deb6448708453c215f5f0cbb2854db796b84f938d5` |
| `PREREG_P3_v2.md` | `L/` | `d4e14744b2757f6749eb3563b464ef595574ace293f2903b0c002e780358a8f5` |
| `PREREG_P3_v3_PROPOSED.md` | `L/` | `9d08bb5a75c0e780967b3b7c242cbc5b43357e509b9d95f0af253aece66ffd27` |
| `README.md` | `L/` | `778a344ae0fc772945715d8879ff1266853427ea3ccdf6aa329a1c13fd8ebf1f` |
| `RESULT_P3.md` | `L/` | `daeeb0a3ca3a1488d21506303f1da1b95965226bfbdcfb1970bba05a30d9c360` |
| `SOURCE_P1.md` | `L/` | `3b5691b21c3dd03e2c4c47761306e041ad5c075ae3ade176a3b70407a340a042` |
| `run_scoring.py` | `L/` | `b91921b7e0797c62c0e040831bfbab6ecbf619b1d0d20d3805e3967129f79aeb` |
| `run_zhang2025.py` | `L/` | `4f4edf877c46945af2aaf52cdc6fb023319e5ddc639b4d189d39b357aeb83905` |
| `results.json` | `artifacts/runs/replications/zhang2025_spatial_predictive/` | `9e96a5f8305bfbcb9055bc1690417d30d87a3fdb237bb51201f22bf99cee4e69` |
| `spatial_predictive_zhang2025.py` | `scripts/replications/` | `8648dcb39914693ebc5739ee3b25824dcbb7c2eb80f1c38a9913890b8334e56d` |

The branch also changed one shared jaxfne file, `scripts/record_hashes.json`: two entries pinning criteria v1 and v2. Those hashes match the table above. The change was not copied.

## What the move breaks

- The three scripts were written for the jaxfne tree: they find the repository root from their own location. Do not run them from here. They would import whatever source copy of jaxfne is on the path and write their output into the wrong folder. They are kept as a record; a run needs adapted copies, as new files.
- Paths inside the original documents are jaxfne paths.
- `calibration.json`, named in `original/README.md` as an output of the calibration step, was never committed.
