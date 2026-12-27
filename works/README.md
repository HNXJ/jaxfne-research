# `works/` — Canonical Single-Version Portfolio

Every work lives in one folder (`works/<work>/`) containing `paper/`, `info/`, `data/`, and `README.md`.
**Policy (2026-12-25):** Strictly **ONE version per work**. All 22 stacked historical drafts formerly in `paper/_archive/` and duplicate `v6/` / `biorxiv/upload/` folders were removed (recoverable from git history before this commit).

| Work | Series | Status | Latest Score |
| --- | :---: | --- | --- |
| [`lansa/`](lansa/README.md) | `S1` | Reviewed v6.1 (`fc99b63e`), HN's choice for bioRxiv (2026-12-25) | Historical v6: qualified (`a540020a` / `v6.1` at `fc99b63e`) |
| [`lansa-scz/`](lansa-scz/README.md) | `S2` | QUALIFIED (`jaxfne==0.5.19` 10-seed verified, 10 pp.) | **94/100** (critic `b39c1cce` `VERDICT: ACCEPT`; `10/10` unanimous, repeat `max_rel_diff = 0.0`) |
| [`propofol/`](propofol/README.md) | `S3` | v8 QUALIFIED DRAFT (`jaxfne==0.5.19` 10-seed CPU verified, `PROPOFOL-SESSION-CI` done, 24 pp., Figs. 1-17) | **86/100** manuscript (`968e0b39` `ACCEPT`; `R1-R4` external data blocked); **96/100** `PROPOFOL-SESSION-CI` (`8c7cfd12` `ACCEPT`; `n_eff=15` `EC_50` `[2.585, 8.000]`, session-cluster `[4.253, 5.836]`, `n=15` PAC null `0/5` Holm) |
| [`fixation-glo/`](fixation-glo/README.md) | `S4a` | FROZEN (`2f8b1ac9`, 25/25 SHA-256 manifest, 15 pp.) | Unscored post-freeze (stale pre-overhaul: 77.3 at `0eb0d40`) |
| [`fixation-oglo/`](fixation-oglo/README.md) | `S4b` | ACTIVE (BLIND FIREWALL) · R1-R6 SEALED (`76734053`) · `jaxfne==0.5.19` 10-seed CPU verified | **98/100** (critic `a2a6a073` `VERDICT: ACCEPT` on `0.5.19` 10-seed/PDF/style qual; `10/10` positive, repeat `max_rel_diff = 0.0`, `0` Type-3 fonts; 50/50 Lean 4.28.0 theorems; Unified Parity v5 passes all 4 tasks) |
| [`agsdr/`](agsdr/README.md) | `S7` | QUALIFIED (`jaxfne==0.5.19` 10-seed CPU verified, 14/14 figure paths fixed) | **84/100** (critic `968e0b39` `VERDICT: ACCEPT`; repeat `max_rel_diff = 0.0`; `0/5` Beat-All negative preserved) |
| [`biophys-oed/`](biophys-oed/README.md) | `S6` | ACTIVE (`jaxfne==0.5.19` 10-seed CPU verified; `2×2` CRN inverse bias diagnosis v1 done; no standalone manuscript yet) | **97/100** (`df781b9d` `ACCEPT`, `0.5.19` 10-seed CPU, `max_rel_diff = 0.0`, `10/10` LM > MNE, perm nullity `0.0`, `Raw` motor/cognitive `lm_e_r2 < 0` preserved); **98/100** (`095f0657` `ACCEPT`, `OED_LinearUnbiased` `lm_e_r2` `+0.9611 / +0.8956 / +0.9790`, `0/10` bound hits, quadratic `eeg_psd` bias root cause) |
| [`integrated/`](integrated/README.md) | `S8` | ACTIVE (Rounds 1–5 sealed at `1f5716c2`; `jdna-learn` Stage 0 spec added; `jaxfne==0.5.19` 10-seed CPU verified; Contest 4F `gcd`-aligned `E→PV` done; no standalone manuscript yet) | **97/100** (`df781b9d` `ACCEPT`, `0.5.19` 10-seed CPU); **89/100** Contest 4F (`1a4303be` `ACCEPT`, `winner=None` / `K4 +0.494 Hz` / `K3 1.671` / `gcd` drop discovery); Contest 3F `F2/F3` 10/10 4-seed public / `F2` 8/10 hidden, Contest 4E Gate 7 passed first time, dendritic v4 10/10 |
