#!/usr/bin/env python3
"""Two-stage exporter and DANDI certificate freezer for works/<work>/data/.

Stage 1 (--stage simulate):
    Runs inside the jaxfne==0.5.19 environment (e.g. jomission0519gpu) with
    JAX_PLATFORMS=cpu. Generates compact, deterministic SYNTHETIC simulation
    arrays for all 8 JaxFNE-Research works using authentic jaxfne==0.5.19
    primitives and writes <staging-dir>/<work>.npz + <work>_meta.json.

Stage 2 (--stage certify):
    Runs inside the jnwb environment (with pynwb, nwbinspector, dandi).
    Converts each staged simulation into a DANDI-compliant NWB 2 file, writes
    works/<work>/data/<work>_sim_0519.nwb via jnwb.write_nwb(..., verify=True),
    validates all 6 layers via jnwb.validate_nwb(), verifies jnwb.read_nwb(),
    emits works/<work>/data/<work>_nwb_dandi_certificate.json, updates
    works/<work>/data/DATA_MANIFEST.json additively with "nwb_dandi_freeze",
    and writes works/NWB_DANDI_FREEZE_MANIFEST.json.

Strict boundaries:
- Zero access to /mnt/f/nwb-omission or any empirical omission dataset.
- Zero use of locked/retired seeds (1377, 2026, 4027..4034).
- Zero edits to works/*/paper/, results/, or HNXJ/jnwb.
- Initials only ("HN") in all metadata and certificates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SEEDS = frozenset({1377, 2026, *range(4027, 4035)})
EXPECTED_LAYERS = ("read", "pynwb_schema", "pynwb_core", "integrity", "nwbinspector", "dandi")
MAX_NWB_BYTES = 512 * 1024
SESSION_START_UTC = datetime(2026, 12, 25, 0, 0, 0, tzinfo=timezone.utc)

WORKS_SPEC: tuple[dict[str, Any], ...] = (
    {
        "work": "lansa",
        "series": "S1",
        "seed": 1001,
        "species": "Macaca mulatta",
        "kind": "adex_column",
        "n_e": 24,
        "n_pv": 4,
        "n_som": 2,
        "n_steps": 500,
        "dt_ms": 0.5,
        "i_drive_pA": 260.0,
        "inh_scale": 1.0,
        "description": "SYNTHETIC: JaxFNE 0.5.19 laminar AdEx column (LANSA S1) proxy simulation.",
    },
    {
        "work": "lansa-scz",
        "series": "S2",
        "seed": 1001,
        "species": "Macaca mulatta",
        "kind": "adex_column",
        "n_e": 24,
        "n_pv": 4,
        "n_som": 2,
        "n_steps": 500,
        "dt_ms": 0.5,
        "i_drive_pA": 260.0,
        "inh_scale": 0.55,
        "description": "SYNTHETIC: JaxFNE 0.5.19 disinhibited AdEx column (LANSA-SCZ S2) proxy simulation.",
    },
    {
        "work": "propofol",
        "series": "S3",
        "seed": 3001,
        "species": "Macaca mulatta",
        "kind": "jansen_rit_pkpd",
        "n_steps": 1000,
        "dt_ms": 2.0,
        "description": "SYNTHETIC: JaxFNE 0.5.19 Jansen-Rit cortical neural-mass + effect-site PK/PD proxy (Propofol S3).",
    },
    {
        "work": "fixation-glo",
        "series": "S4a",
        "seed": 2018,
        "species": "Macaca mulatta",
        "kind": "adex_trials",
        "n_e": 18,
        "n_pv": 6,
        "n_som": 0,
        "n_steps": 800,
        "dt_ms": 0.5,
        "i_drive_pA": 240.0,
        "trial_conditions": ["fixation", "standard", "standard", "deviant"],
        "description": "SYNTHETIC: JaxFNE 0.5.19 trial-structured AdEx oddball proxy (Fixation-GLO S4a, dev seed).",
    },
    {
        "work": "fixation-oglo",
        "series": "S4b",
        "seed": 4018,
        "species": "Macaca mulatta",
        "kind": "adex_trials",
        "n_e": 18,
        "n_pv": 6,
        "n_som": 0,
        "n_steps": 800,
        "dt_ms": 0.5,
        "i_drive_pA": 240.0,
        "trial_conditions": ["fixation", "standard", "standard", "omission"],
        "description": "SYNTHETIC: JaxFNE 0.5.19 trial-structured AdEx omission proxy (Fixation-OGLO S4b, dev seed).",
    },
    {
        "work": "biophys-oed",
        "series": "S6",
        "seed": 5001,
        "species": "Mus musculus",
        "kind": "adex_oed",
        "n_units": 4,
        "n_steps": 600,
        "dt_ms": 0.5,
        "description": "SYNTHETIC: JaxFNE 0.5.19 single-neuron AdEx ramp+step OED protocol probe (Biophys-OED S6).",
    },
    {
        "work": "agsdr",
        "series": "S7",
        "seed": 7001,
        "species": "Mus musculus",
        "kind": "adex_column",
        "n_e": 16,
        "n_pv": 4,
        "n_som": 0,
        "n_steps": 500,
        "dt_ms": 0.5,
        "i_drive_pA": 250.0,
        "inh_scale": 1.0,
        "description": "SYNTHETIC: JaxFNE 0.5.19 E/I AdEx optimization probe (AGSDR S7).",
    },
    {
        "work": "integrated",
        "series": "S8",
        "seed": 9121,
        "species": "Macaca mulatta",
        "kind": "integrated_multiscale",
        "n_e": 16,
        "n_pv": 4,
        "n_som": 0,
        "n_steps": 500,
        "dt_ms": 0.5,
        "i_drive_pA": 250.0,
        "description": "SYNTHETIC: JaxFNE 0.5.19 multiscale AdEx + Jansen-Rit proxy (Integrated S8).",
    },
)


def _check_seed_allowed(seed: int, work: str) -> None:
    if seed in FORBIDDEN_SEEDS:
        raise ValueError(f"forbidden/locked/retired seed {seed} specified for work {work!r}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _deterministic_identifier(spec: dict[str, Any], jaxfne_version: str) -> str:
    raw = f"jaxfne-research:{spec['work']}:{spec['series']}:jaxfne=={jaxfne_version}:seed={spec['seed']}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _build_sparse_ei_edges(
    rng: np.random.Generator,
    n_e: int,
    n_inh: int,
    inh_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_tot = n_e + n_inh
    pre_list: list[int] = []
    post_list: list[int] = []
    w_list: list[float] = []
    r_list: list[int] = []
    d_list: list[int] = []
    for i in range(n_tot):
        targets = rng.choice(n_tot, size=min(4, n_tot - 1), replace=False)
        for j in targets:
            if j == i:
                continue
            pre_list.append(int(i))
            post_list.append(int(j))
            if i < n_e:
                w_list.append(float(rng.uniform(0.8, 1.8)))
                r_list.append(0)  # AMPA-like
            else:
                w_list.append(float(inh_scale * rng.uniform(2.5, 4.5)))
                r_list.append(1)  # GABA_A-like
            d_list.append(int(rng.integers(2, 6)))
    return (
        np.asarray(pre_list, dtype=np.int32),
        np.asarray(post_list, dtype=np.int32),
        np.asarray(w_list, dtype=np.float32),
        np.asarray(r_list, dtype=np.int32),
        np.asarray(d_list, dtype=np.int32),
    )


def _extract_spike_times(spikes: np.ndarray, dt_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """Flatten (n_steps, n_units) boolean/int spike raster into ragged (values_s, index)."""
    spikes_bool = np.asarray(spikes) > 0
    n_units = int(spikes_bool.shape[1])
    dt_s = float(dt_ms) * 1e-3
    times_list: list[np.ndarray] = []
    idx_list: list[int] = []
    running = 0
    for u in range(n_units):
        t_s = np.nonzero(spikes_bool[:, u])[0].astype(np.float64) * dt_s
        times_list.append(t_s)
        running += int(t_s.size)
        idx_list.append(running)
    values = np.concatenate(times_list) if times_list and running > 0 else np.zeros((0,), dtype=np.float64)
    return values, np.asarray(idx_list, dtype=np.int64)


def _run_adex_network(
    spec: dict[str, Any],
    *,
    i_ext_pA: np.ndarray,
    inh_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    import jax
    import jax.numpy as jnp
    from jaxfne.emitters_adex import make_adex_params, simulate_adex

    n_e = int(spec["n_e"])
    n_pv = int(spec["n_pv"])
    n_som = int(spec["n_som"])
    labels = ["E"] * n_e + ["PV"] * n_pv + ["SOM"] * n_som
    n_tot = len(labels)
    params = make_adex_params(labels)

    rng = np.random.default_rng(int(spec["seed"]))
    pre, post, w_nS, rec, delay = _build_sparse_ei_edges(rng, n_e, n_pv + n_som, inh_scale=inh_scale)
    v0 = np.full((n_tot,), -65.0, dtype=np.float32) + rng.normal(0.0, 2.0, size=(n_tot,)).astype(np.float32)

    out = simulate_adex(
        params,
        n_steps=int(spec["n_steps"]),
        dt_ms=float(spec["dt_ms"]),
        edge_pre=jnp.asarray(pre),
        edge_post=jnp.asarray(post),
        edge_weight_nS=jnp.asarray(w_nS),
        edge_receptor=jnp.asarray(rec),
        edge_delay_steps=jnp.asarray(delay),
        receptor_reversal_mV=(0.0, -75.0),
        receptor_tau_ms=(5.0, 10.0),
        decay="exp",
        I_ext_pA=jnp.asarray(i_ext_pA, dtype=jnp.float32),
        V0_mV=jnp.asarray(v0, dtype=jnp.float32),
        record_v=True,
    )
    vm = np.asarray(out["V_mV"], dtype=np.float32)
    spk = np.asarray(out["spikes"], dtype=np.uint8)
    lfp_proxy = (np.mean(vm, axis=1) - float(np.mean(vm[0]))).astype(np.float32)
    spk_vals, spk_idx = _extract_spike_times(spk, float(spec["dt_ms"]))
    return {
        "vm_mV": vm,
        "lfp_proxy_mV": lfp_proxy,
        "spike_times_s": spk_vals,
        "spike_times_index": spk_idx,
        "n_units": np.asarray([n_tot], dtype=np.int32),
    }


def stage_simulate(staging_dir: Path) -> None:
    import jax
    import jax.numpy as jnp
    import jaxfne
    from jaxfne.emitters_adex import make_adex_params, simulate_adex
    from jaxfne.emitters_jansen_rit import simulate_jansen_rit

    jax_ver = str(getattr(jaxfne, "__version__", "unknown"))
    if jax_ver != "0.5.19":
        raise RuntimeError(f"expected jaxfne==0.5.19, got {jax_ver!r}")

    staging_dir.mkdir(parents=True, exist_ok=True)
    for spec in WORKS_SPEC:
        work = str(spec["work"])
        seed = int(spec["seed"])
        _check_seed_allowed(seed, work)
        rng = np.random.default_rng(seed)
        kind = str(spec["kind"])
        n_steps = int(spec["n_steps"])
        dt_ms = float(spec["dt_ms"])
        fs_hz = 1000.0 / dt_ms

        arrays: dict[str, np.ndarray] = {}
        series_meta: list[dict[str, Any]] = []
        trials_list: list[dict[str, Any]] = []
        n_units = 0

        if kind == "adex_column":
            n_tot = int(spec["n_e"]) + int(spec["n_pv"]) + int(spec["n_som"])
            i_base = float(spec["i_drive_pA"])
            i_ext = (i_base + rng.normal(0.0, 35.0, size=(n_steps, n_tot))).astype(np.float32)
            res = _run_adex_network(spec, i_ext_pA=i_ext, inh_scale=float(spec["inh_scale"]))
            arrays.update(res)
            n_units = int(res["n_units"][0])
            series_meta = [
                {
                    "key": "lfp_proxy_mV",
                    "name": "lfp_proxy",
                    "unit": "mV",
                    "description": "SYNTHETIC mean membrane potential minus baseline (LFP-like proxy, not scalp/electrode potential).",
                },
                {
                    "key": "vm_mV",
                    "name": "membrane_potential",
                    "unit": "mV",
                    "description": "SYNTHETIC AdEx somatic membrane potentials across simulated population units.",
                },
            ]

        elif kind == "adex_trials":
            n_tot = int(spec["n_e"]) + int(spec["n_pv"]) + int(spec["n_som"])
            i_base = float(spec["i_drive_pA"])
            i_ext = (i_base + rng.normal(0.0, 30.0, size=(n_steps, n_tot))).astype(np.float32)
            conds = list(spec["trial_conditions"])
            step_per_trial = n_steps // len(conds)
            dt_s = dt_ms * 1e-3
            for idx, cond in enumerate(conds):
                s0 = idx * step_per_trial
                s1 = (idx + 1) * step_per_trial
                if cond == "standard":
                    i_ext[s0 + 20 : s0 + 70, : int(spec["n_e"])] += 180.0
                elif cond == "deviant":
                    i_ext[s0 + 20 : s0 + 70, : int(spec["n_e"])] += 320.0
                elif cond == "omission":
                    i_ext[s0 + 20 : s0 + 70, : int(spec["n_e"])] -= 40.0
                trials_list.append(
                    {
                        "start_time": float(s0 * dt_s),
                        "stop_time": float(s1 * dt_s),
                        "condition": str(cond),
                    }
                )
            res = _run_adex_network(spec, i_ext_pA=i_ext, inh_scale=1.0)
            arrays.update(res)
            n_units = int(res["n_units"][0])
            series_meta = [
                {
                    "key": "lfp_proxy_mV",
                    "name": "lfp_proxy",
                    "unit": "mV",
                    "description": "SYNTHETIC mean membrane potential minus baseline (LFP-like proxy).",
                },
                {
                    "key": "vm_mV",
                    "name": "membrane_potential",
                    "unit": "mV",
                    "description": "SYNTHETIC AdEx somatic membrane potentials across trial-structured oddball run.",
                },
            ]

        elif kind == "jansen_rit_pkpd":
            dt_s = dt_ms * 1e-3
            t_s = np.arange(n_steps, dtype=np.float64) * dt_s
            c_eff = (1.8 * (1.0 - np.exp(-t_s / 0.35)) * np.exp(-np.maximum(t_s - 1.2, 0.0) / 0.8)).astype(np.float32)
            drive = (220.0 + rng.uniform(-60.0, 60.0, size=(n_steps,)) - 40.0 * c_eff).astype(np.float64)
            jr = simulate_jansen_rit(
                A=3.25,
                B=22.0,
                a=100.0,
                b=50.0,
                C1=135.0,
                C2=108.0,
                C3=33.75,
                C4=33.75,
                e0=2.5,
                v0=6.0,
                r=0.56,
                dt=dt_s,
                n_steps=n_steps,
                drive=drive,
            )
            eeg = np.asarray(jr["eeg"], dtype=np.float32)
            y_state = np.asarray(jr["y"], dtype=np.float32)
            arrays["eeg_proxy_mV"] = eeg
            arrays["jr_state"] = y_state
            arrays["effect_site_conc_uM"] = c_eff
            arrays["spike_times_s"] = np.zeros((0,), dtype=np.float64)
            arrays["spike_times_index"] = np.zeros((0,), dtype=np.int64)
            arrays["n_units"] = np.asarray([0], dtype=np.int32)
            series_meta = [
                {
                    "key": "eeg_proxy_mV",
                    "name": "eeg_proxy",
                    "unit": "mV",
                    "description": "SYNTHETIC Jansen-Rit column y1 - y2 output (EEG-like proxy, not calibrated scalp potential).",
                },
                {
                    "key": "effect_site_conc_uM",
                    "name": "effect_site_concentration",
                    "unit": "uM",
                    "description": "SYNTHETIC propofol effect-site concentration trajectory driving neural mass.",
                },
                {
                    "key": "jr_state",
                    "name": "jansen_rit_state",
                    "unit": "a.u.",
                    "description": "SYNTHETIC 6-state Jansen-Rit neural-mass PSP vector.",
                },
            ]

        elif kind == "adex_oed":
            n_units = int(spec["n_units"])
            params = make_adex_params(["E"] * n_units)
            t_norm = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)
            i_inj = np.zeros((n_steps, n_units), dtype=np.float32)
            i_inj[:, 0] = 300.0 * t_norm  # ramp
            i_inj[100:450, 1] = 280.0  # step
            i_inj[:, 2] = 180.0 + 120.0 * np.sin(2.0 * np.pi * 6.0 * t_norm)  # sine
            i_inj[:, 3] = 200.0 + rng.normal(0.0, 90.0, size=(n_steps,)).astype(np.float32)  # broadband
            out = simulate_adex(
                params,
                n_steps=n_steps,
                dt_ms=dt_ms,
                receptor_reversal_mV=(0.0, -75.0),
                receptor_tau_ms=(5.0, 10.0),
                decay="exp",
                I_ext_pA=jnp.asarray(i_inj),
                V0_mV=jnp.full((n_units,), -65.0, dtype=jnp.float32),
                record_v=True,
            )
            vm = np.asarray(out["V_mV"], dtype=np.float32)
            spk = np.asarray(out["spikes"], dtype=np.uint8)
            spk_vals, spk_idx = _extract_spike_times(spk, dt_ms)
            arrays.update(
                {
                    "vm_mV": vm,
                    "i_inj_pA": i_inj,
                    "spike_times_s": spk_vals,
                    "spike_times_index": spk_idx,
                    "n_units": np.asarray([n_units], dtype=np.int32),
                }
            )
            series_meta = [
                {
                    "key": "vm_mV",
                    "name": "membrane_potential",
                    "unit": "mV",
                    "description": "SYNTHETIC single-neuron AdEx membrane potential under ramp, step, sine, and broadband OED protocols.",
                },
                {
                    "key": "i_inj_pA",
                    "name": "injected_current",
                    "unit": "pA",
                    "description": "SYNTHETIC injected current stimulus protocols across 4 single-neuron channels.",
                },
            ]

        elif kind == "integrated_multiscale":
            n_tot = int(spec["n_e"]) + int(spec["n_pv"])
            i_base = float(spec["i_drive_pA"])
            i_ext = (i_base + rng.normal(0.0, 35.0, size=(n_steps, n_tot))).astype(np.float32)
            res = _run_adex_network(spec, i_ext_pA=i_ext, inh_scale=1.0)
            dt_s = dt_ms * 1e-3
            jr_drive = (200.0 + 18.0 * res["lfp_proxy_mV"]).astype(np.float64)
            jr = simulate_jansen_rit(
                A=3.25,
                B=22.0,
                a=100.0,
                b=50.0,
                C1=135.0,
                C2=108.0,
                C3=33.75,
                C4=33.75,
                e0=2.5,
                v0=6.0,
                r=0.56,
                dt=dt_s,
                n_steps=n_steps,
                drive=jr_drive,
            )
            arrays.update(res)
            arrays["eeg_proxy_mV"] = np.asarray(jr["eeg"], dtype=np.float32)
            n_units = int(res["n_units"][0])
            series_meta = [
                {
                    "key": "lfp_proxy_mV",
                    "name": "lfp_proxy",
                    "unit": "mV",
                    "description": "SYNTHETIC AdEx population mean membrane potential proxy.",
                },
                {
                    "key": "eeg_proxy_mV",
                    "name": "eeg_proxy",
                    "unit": "mV",
                    "description": "SYNTHETIC Jansen-Rit macroscale y1 - y2 proxy driven by microscale LFP proxy.",
                },
                {
                    "key": "vm_mV",
                    "name": "membrane_potential",
                    "unit": "mV",
                    "description": "SYNTHETIC AdEx somatic membrane potentials.",
                },
            ]

        else:
            raise ValueError(f"unknown simulation kind {kind!r}")

        npz_path = staging_dir / f"{work}.npz"
        meta_path = staging_dir / f"{work}_meta.json"
        np.savez_compressed(npz_path, **arrays)
        meta = {
            "work": work,
            "series": spec["series"],
            "seed": seed,
            "species": spec["species"],
            "description": spec["description"],
            "jaxfne_version": jax_ver,
            "fs_hz": fs_hz,
            "dt_ms": dt_ms,
            "n_steps": n_steps,
            "n_units": n_units,
            "series_meta": series_meta,
            "trials": trials_list,
            "identifier": _deterministic_identifier(spec, jax_ver),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"[simulate] {work} ({spec['series']}): n_steps={n_steps}, n_units={n_units}, "
            f"n_spikes={int(arrays['spike_times_s'].size)}, n_trials={len(trials_list)}, "
            f"staged={npz_path.stat().st_size} B"
        )


def stage_certify(staging_dir: Path) -> None:
    import jnwb
    from pynwb import NWBFile, TimeSeries
    from pynwb.file import Subject

    freeze_entries: list[dict[str, Any]] = []
    jnwb_ver = str(getattr(jnwb, "__version__", "unknown"))
    jnwb_pkg_id = str(getattr(jnwb, "__package_id__", "unknown"))

    for spec in WORKS_SPEC:
        work = str(spec["work"])
        _check_seed_allowed(int(spec["seed"]), work)
        meta_path = staging_dir / f"{work}_meta.json"
        npz_path = staging_dir / f"{work}.npz"
        if not meta_path.is_file() or not npz_path.is_file():
            raise FileNotFoundError(f"missing staged artifacts for {work}: {meta_path}, {npz_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        data = np.load(npz_path)

        subject = Subject(
            subject_id=f"sim_{work.replace('-', '_')}_s{meta['seed']}",
            species=str(meta["species"]),
            sex="U",
            age="P0D",
            description="SYNTHETIC in-silico model subject (not biological data)",
        )
        nwbfile = NWBFile(
            session_description=str(meta["description"]),
            identifier=str(meta["identifier"]),
            session_start_time=SESSION_START_UTC,
            experimenter=["HN"],
            institution="JaxFNE-Research",
            lab="Computational Neuroscience",
            keywords=["synthetic", "jaxfne", work, str(meta["series"])],
            subject=subject,
            session_id=f"{work}_sim_0519_s{meta['seed']}",
        )

        fs_hz = float(meta["fs_hz"])
        series_names: list[str] = []
        for sinfo in meta["series_meta"]:
            arr = np.asarray(data[sinfo["key"]])
            ts = TimeSeries(
                name=str(sinfo["name"]),
                data=arr,
                unit=str(sinfo["unit"]),
                rate=fs_hz,
                starting_time=0.0,
                description=str(sinfo["description"]),
            )
            nwbfile.add_acquisition(ts)
            series_names.append(str(sinfo["name"]))

        n_units = int(meta["n_units"])
        if n_units > 0:
            spk_vals = np.asarray(data["spike_times_s"], dtype=np.float64)
            spk_idx = np.asarray(data["spike_times_index"], dtype=np.int64)
            start = 0
            for u in range(n_units):
                stop = int(spk_idx[u])
                nwbfile.add_unit(id=u, spike_times=spk_vals[start:stop])
                start = stop

        trials = list(meta["trials"])
        if trials:
            nwbfile.add_trial_column(name="condition", description="Synthetic trial condition label.")
            for tr in trials:
                nwbfile.add_trial(
                    start_time=float(tr["start_time"]),
                    stop_time=float(tr["stop_time"]),
                    condition=str(tr["condition"]),
                )

        data_dir = REPO_ROOT / "works" / work / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        nwb_rel = f"works/{work}/data/{work}_sim_0519.nwb"
        cert_rel = f"works/{work}/data/{work}_nwb_dandi_certificate.json"
        nwb_dst = REPO_ROOT / nwb_rel
        cert_dst = REPO_ROOT / cert_rel

        write_report = jnwb.write_nwb(nwbfile, dst=nwb_dst, overwrite=True, verify=True)
        if not bool(write_report.ok):
            raise RuntimeError(f"write_nwb failed for {work}: {write_report}")

        val_report = jnwb.validate_nwb(nwb_dst)
        if not (val_report.ok and val_report.complete and val_report.dandi_ready):
            raise RuntimeError(f"validate_nwb failed for {work}: {val_report}")

        layer_dicts: dict[str, dict[str, Any]] = {}
        for lname in EXPECTED_LAYERS:
            lay = val_report.layer(lname)
            if lay.status != "pass" or int(lay.n_errors) != 0:
                raise RuntimeError(f"layer {lname} did not pass cleanly for {work}: {lay}")
            layer_dicts[lname] = {
                "status": lay.status,
                "n_errors": int(lay.n_errors),
                "n_warnings": int(lay.n_warnings),
                "detail": lay.detail,
            }

        # Confirm jnwb.read_nwb opens cleanly
        r_handle = jnwb.read_nwb(nwb_dst)
        if hasattr(r_handle, "close"):
            r_handle.close()

        nwb_bytes = int(nwb_dst.stat().st_size)
        if nwb_bytes >= MAX_NWB_BYTES:
            raise RuntimeError(f"{nwb_rel} is {nwb_bytes} B >= limit {MAX_NWB_BYTES} B")
        nwb_sha256 = _sha256_file(nwb_dst)

        cert = {
            "schema": "jaxfne_research.nwb_dandi_certificate.v1",
            "work": work,
            "series": str(meta["series"]),
            "nwb_path": nwb_rel,
            "nwb_sha256": nwb_sha256,
            "nwb_bytes": nwb_bytes,
            "identifier": str(meta["identifier"]),
            "seed": int(meta["seed"]),
            "species": str(meta["species"]),
            "synthetic": True,
            "empirical_omission_data_accessed": False,
            "jaxfne_version": str(meta["jaxfne_version"]),
            "jnwb_version": jnwb_ver,
            "jnwb_package_id": jnwb_pkg_id,
            "validator_versions": dict(val_report.versions),
            "write_verify_ok": bool(write_report.ok),
            "ok": bool(val_report.ok),
            "complete": bool(val_report.complete),
            "dandi_ready": bool(val_report.dandi_ready),
            "layers": layer_dicts,
            "series_names": series_names,
            "n_units": n_units,
            "n_trials": len(trials),
            "experimenter": ["HN"],
        }
        cert_dst.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")

        manifest_path = data_dir / "DATA_MANIFEST.json"
        if manifest_path.is_file():
            dm = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            dm = {"work": work, "series": str(meta["series"]), "layout_version": "works.v1"}
        dm["nwb_dandi_freeze"] = {
            "nwb_path": nwb_rel,
            "certificate_path": cert_rel,
            "nwb_sha256": nwb_sha256,
            "nwb_bytes": nwb_bytes,
            "dandi_ready": True,
            "layers_passed": len(EXPECTED_LAYERS),
            "synthetic": True,
            "jaxfne_version": str(meta["jaxfne_version"]),
            "jnwb_version": jnwb_ver,
        }
        manifest_path.write_text(json.dumps(dm, indent=2) + "\n", encoding="utf-8")

        freeze_entries.append(
            {
                "work": work,
                "series": str(meta["series"]),
                "seed": int(meta["seed"]),
                "nwb_path": nwb_rel,
                "certificate_path": cert_rel,
                "nwb_sha256": nwb_sha256,
                "nwb_bytes": nwb_bytes,
                "dandi_ready": True,
                "layers_passed": list(EXPECTED_LAYERS),
                "n_units": n_units,
                "n_trials": len(trials),
            }
        )
        print(
            f"[certify] {work} ({meta['series']}): {nwb_bytes} B, 6/6 pass, "
            f"dandi_ready=True, sha256={nwb_sha256[:12]}..."
        )

    freeze_manifest = {
        "schema": "jaxfne_research.works_nwb_dandi_freeze.v1",
        "generated_by": "scripts/export_and_certify_works_nwb.py",
        "experimenter": ["HN"],
        "synthetic": True,
        "empirical_omission_data_accessed": False,
        "jaxfne_version": "0.5.19",
        "jnwb_version": jnwb_ver,
        "jnwb_package_id": jnwb_pkg_id,
        "max_nwb_bytes": MAX_NWB_BYTES,
        "n_works": len(freeze_entries),
        "works": freeze_entries,
    }
    out_manifest = REPO_ROOT / "works" / "NWB_DANDI_FREEZE_MANIFEST.json"
    out_manifest.write_text(json.dumps(freeze_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[certify] wrote {out_manifest.relative_to(REPO_ROOT)} ({len(freeze_entries)} works)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("simulate", "certify"), required=True)
    parser.add_argument("--staging-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "simulate":
        stage_simulate(args.staging_dir)
    else:
        stage_certify(args.staging_dir)


if __name__ == "__main__":
    main()
