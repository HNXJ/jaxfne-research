"""Stage 0 Fixation Boat development calibration (R1-R4, V0/V1) and P1/N1 qualification on seed 2025 ONLY."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

import jaxfne as jtfne
from jaxfne import neuronal_tensor as nt
from jaxfne import paradigm as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


N = 100
N_E = 80
N_PV = 20
E_IDX = np.arange(0, 80)
PV_IDX = np.arange(80, 100)
MOTOR_E = np.arange(0, 20)
NONMOTOR_E = np.arange(20, 80)
GROUPS = {"+x": np.arange(0, 5), "-x": np.arange(5, 10), "+y": np.arange(10, 15), "-y": np.arange(15, 20)}
OPPOSITE = {"+x": "-x", "-x": "+x", "+y": "-y", "-y": "+y"}
POSITIONS = [
    ("p(-5,0)", (-5.0, 0.0), "+x"),
    ("p(5,0)", (5.0, 0.0), "-x"),
    ("p(0,-5)", (0.0, -5.0), "+y"),
    ("p(0,5)", (0.0, 5.0), "-y"),
]

DT_MS = 1.0
CONTROL_MS = 20.0
D0 = 1.0
SEED_MODEL = 0


def _guard_seed(seed: int) -> None:
    if seed == 2026:
        raise ValueError("Held-out seed 2026 is strictly locked and must never be used in Stage 0.")


def _dev_starts_2025(n_starts: int = 20, radius: float = 5.0) -> list[np.ndarray]:
    rng = np.random.default_rng(2025)
    angles = rng.uniform(0.0, 2.0 * math.pi, size=n_starts)
    return [np.array([radius * math.cos(float(a)), radius * math.sin(float(a))], dtype=np.float64) for a in angles]


def build_dev100():
    """Construct dev-100 LIF network on JaxFNE >= 0.5.13 (declared drive 0.0)."""
    def conn(src: str, dst: str, mech: str):
        return nt.InterConnection(
            source_layer="L",
            source_neuron_type=src,
            target_layer="L",
            target_neuron_type=dst,
            mechanism=mech,
            static=nt.StaticParams(dT_ms=5.0),
        )

    tensor = nt.NeuronalTensor(
        name="fixation-dev100-calibrated",
        areas=[
            nt.Area(
                name="A",
                layers=[
                    nt.Layer(
                        name="L",
                        n_neurons=N,
                        neuron_types=[
                            nt.NeuronType.make("E", fraction=0.8, drive=0.0),
                            nt.NeuronType.make("PV", fraction=0.2, drive=0.0),
                        ],
                    )
                ],
                inter_connections=[
                    conn("E", "E", "AMPA"),
                    conn("E", "PV", "AMPA"),
                    conn("PV", "E", "GABA_A"),
                    conn("PV", "PV", "GABA_A"),
                ],
            )
        ],
    )
    return jtfne.construct(tensor, nt.RuntimeConfiguration(seed=SEED_MODEL, dt_ms=DT_MS, emitter="lif", duration_ms=CONTROL_MS))


def _u_of(z: float) -> float:
    zp = max(float(z), 0.0)
    return zp / (zp + D0)


def _cur_r2(g_d: float) -> np.ndarray:
    cur = np.zeros(N, dtype=np.float64)
    cur[NONMOTOR_E] = g_d * 5.0 / (5.0 + D0)
    return cur


def _cur_r3(g_d: float, p: tuple[float, float]) -> np.ndarray:
    e = float(math.hypot(p[0], p[1]))
    cur = np.zeros(N, dtype=np.float64)
    cur[NONMOTOR_E] = g_d * e / (e + D0)
    cur[GROUPS["+x"]] = g_d * _u_of(-p[0])
    cur[GROUPS["-x"]] = g_d * _u_of(p[0])
    cur[GROUPS["+y"]] = g_d * _u_of(-p[1])
    cur[GROUPS["-y"]] = g_d * _u_of(p[1])
    return cur


def _group_schedule(nonmotor_amp: float, gx: float, gnx: float, gy: float, gny: float, duration_ms: float):
    events = []
    if nonmotor_amp != 0.0:
        events.append({"onset_ms": 0.0, "duration_ms": duration_ms, "amplitude": float(nonmotor_amp), "target_indices": NONMOTOR_E.tolist()})
    if gx != 0.0:
        events.append({"onset_ms": 0.0, "duration_ms": duration_ms, "amplitude": float(gx), "target_indices": GROUPS["+x"].tolist()})
    if gnx != 0.0:
        events.append({"onset_ms": 0.0, "duration_ms": duration_ms, "amplitude": float(gnx), "target_indices": GROUPS["-x"].tolist()})
    if gy != 0.0:
        events.append({"onset_ms": 0.0, "duration_ms": duration_ms, "amplitude": float(gy), "target_indices": GROUPS["+y"].tolist()})
    if gny != 0.0:
        events.append({"onset_ms": 0.0, "duration_ms": duration_ms, "amplitude": float(gny), "target_indices": GROUPS["-y"].tolist()})
    return jtfne.stimulus_schedule(events, N)


def _run_resting_block(model, cur: np.ndarray, n_intervals: int, *, record_raster_intervals: int = 0) -> dict[str, Any]:
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list")
    total_ms = n_intervals * CONTROL_MS
    sched = _group_schedule(
        float(cur[NONMOTOR_E[0]]),
        float(cur[GROUPS["+x"][0]]),
        float(cur[GROUPS["-x"][0]]),
        float(cur[GROUPS["+y"][0]]),
        float(cur[GROUPS["-y"][0]]),
        total_ms,
    )
    sim = jtfne.Simulation(duration_ms=total_ms, dt_ms=DT_MS, seed=SEED_MODEL, runtime=rt)
    sig = model.simulate(sim, paradigm=sched)
    spk = np.asarray(sig.spikes, dtype=np.int64)
    total = spk.sum(axis=0)
    raster_times_ms: list[int] = []
    raster_neurons: list[int] = []
    if record_raster_intervals > 0:
        max_ms = min(spk.shape[0], int(record_raster_intervals * CONTROL_MS))
        ts, ns = np.nonzero(spk[:max_ms])
        raster_times_ms = ts.tolist()
        raster_neurons = ns.tolist()
    dur_s = total_ms / 1000.0
    rates = total / dur_s
    return {
        "E_rate_Hz": float(total[E_IDX].sum() / (N_E * dur_s)),
        "PV_rate_Hz": float(total[PV_IDX].sum() / (N_PV * dur_s)),
        "group_rate_Hz": {g: float(rates[idx].mean()) for g, idx in GROUPS.items()},
        "max_neuron_rate_Hz": float(rates.max()),
        "raster_times_ms": raster_times_ms,
        "raster_neurons": raster_neurons,
    }


def _evaluate_r1_r4(model, g_d: float, *, n_r1: int, n_r2: int, n_r3: int, record_v1_raster: bool = False) -> dict[str, Any]:
    s1 = _run_resting_block(model, np.zeros(N, dtype=np.float64), n_r1)
    s2 = _run_resting_block(model, _cur_r2(g_d), n_r2)
    s3_list = []
    v1_raster = None
    for idx, (label, p, toward) in enumerate(POSITIONS):
        rec = 50 if (record_v1_raster and idx == 0) else 0
        blk = _run_resting_block(model, _cur_r3(g_d, p), n_r3, record_raster_intervals=rec)
        opp = OPPOSITE[toward]
        diff = blk["group_rate_Hz"][toward] - blk["group_rate_Hz"][opp]
        s3_list.append({
            "position": label,
            "toward_Hz": blk["group_rate_Hz"][toward],
            "opposite_Hz": blk["group_rate_Hz"][opp],
            "diff_Hz": float(diff),
            "max_neuron_rate_Hz": blk["max_neuron_rate_Hz"],
            "pass": bool(diff >= 5.0),
        })
        if rec > 0:
            v1_raster = {
                "condition": f"R3 {label} (g_d={g_d})",
                "duration_ms": 1000,
                "spike_times_ms": blk["raster_times_ms"],
                "spike_neurons": blk["raster_neurons"],
            }

    r1_pass = bool(s1["E_rate_Hz"] <= 1.0 and s1["PV_rate_Hz"] <= 1.0)
    delta_e = s2["E_rate_Hz"] - s1["E_rate_Hz"]
    r2_pass = bool(5.0 <= s2["E_rate_Hz"] <= 100.0 and 0.0 <= s2["PV_rate_Hz"] <= 100.0 and delta_e >= 5.0)
    r3_pass = bool(all(x["pass"] for x in s3_list))
    r4_max = max(s2["max_neuron_rate_Hz"], max(x["max_neuron_rate_Hz"] for x in s3_list))
    r4_pass = bool(r4_max <= 100.0)
    return {
        "g_d": float(g_d),
        "all_pass": bool(r1_pass and r2_pass and r3_pass and r4_pass),
        "R1": {"E_rate_Hz": s1["E_rate_Hz"], "PV_rate_Hz": s1["PV_rate_Hz"], "pass": r1_pass},
        "R2": {"E_rate_Hz": s2["E_rate_Hz"], "PV_rate_Hz": s2["PV_rate_Hz"], "E_minus_R1_Hz": float(delta_e), "pass": r2_pass},
        "R3": {"positions": s3_list, "pass": r3_pass},
        "R4": {"max_neuron_rate_R2_Hz": s2["max_neuron_rate_Hz"], "max_neuron_rate_Hz": float(r4_max), "pass": r4_pass},
        "v1_raster": v1_raster,
    }


def _run_closed_loop_episode(
    model,
    *,
    p0: np.ndarray,
    g_d: float,
    tau_v: float,
    f0_decoder: float,
    n_intervals: int = 300,
    zero_action: bool = False,
) -> dict[str, Any]:
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list")
    sailor_cfg = sp.SailorConfig(n_dim=2, dt=0.02, damping=0.5)
    key = jax.random.PRNGKey(2025)
    s_state = sp.sailor_reset(sailor_cfg, key, p0=p0, v0=np.zeros(2, dtype=np.float32))
    cont = None
    interval_s = CONTROL_MS / 1000.0
    errs = []
    acquired = False

    t_start = time.perf_counter()
    for _ in range(n_intervals):
        if zero_action:
            act = np.zeros(2, dtype=np.float32)
        else:
            p_np = np.asarray(s_state.p, dtype=np.float64)
            v_np = np.asarray(s_state.v, dtype=np.float64)
            e_dist = float(math.hypot(float(p_np[0]), float(p_np[1])))
            z = p_np + tau_v * v_np
            sched = _group_schedule(
                g_d * e_dist / (e_dist + D0),
                g_d * _u_of(-z[0]),
                g_d * _u_of(z[0]),
                g_d * _u_of(-z[1]),
                g_d * _u_of(z[1]),
                CONTROL_MS,
            )
            sim = jtfne.Simulation(duration_ms=CONTROL_MS, dt_ms=DT_MS, seed=SEED_MODEL, runtime=rt)
            if cont is None:
                sig, cont = model.simulate(sim, paradigm=sched, return_state=True)
            else:
                sig, cont = model.simulate(sim, paradigm=sched, continuation=cont, return_state=True)
            spk = np.asarray(sig.spikes, dtype=np.float64)
            mean_rates = {g: float(spk[:, idx].sum() / (5.0 * interval_s)) for g, idx in GROUPS.items()}
            # Opponent mean decoder normalized to [0, 1] scale by typical 60 Hz peak
            ax = f0_decoder * (mean_rates["+x"] - mean_rates["-x"]) / 60.0
            ay = f0_decoder * (mean_rates["+y"] - mean_rates["-y"]) / 60.0
            act = np.clip(np.array([ax, ay], dtype=np.float32), -6.0, 6.0)
        s_state, info = sp.sailor_step(sailor_cfg, s_state, act)
        r_now = float(info.error)
        errs.append(r_now)
        if r_now <= 1.0:
            acquired = True
    wall_s = time.perf_counter() - t_start
    occ_tail = float(np.mean([1.0 if r <= 1.0 else 0.0 for r in errs[max(0, n_intervals - 120):]]))
    return {
        "acquired": acquired,
        "occupancy_tail": occ_tail,
        "final_r": float(errs[-1]),
        "min_r": float(min(errs)),
        "wall_s": float(wall_s),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    _guard_seed(args.seed)

    import os as _os
    _jaxfne_dir = _os.environ.get("JAXFNE_REPO")
    jaxfne_sha = (
        subprocess.run(["git", "-C", _jaxfne_dir, "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
        if _jaxfne_dir
        else "installed_wheel"
    ) or "installed_wheel"
    jomission_sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    model = build_dev100()

    # Fast g_d screening sweep (50 intervals each)
    sweep_gd = [2.0, 4.0, 6.0, 8.0, 12.0, 24.0]
    screening = []
    calibrated_gd = None
    for gd in sweep_gd:
        res = _evaluate_r1_r4(model, gd, n_r1=50, n_r2=50, n_r3=50, record_v1_raster=False)
        res.pop("v1_raster", None)
        screening.append(res)
        print(f"screen gd={gd}: all_pass={res['all_pass']} R2_E={res['R2']['E_rate_Hz']:.1f} R4_max={res['R4']['max_neuron_rate_Hz']:.1f}", flush=True)
        if res["all_pass"] and calibrated_gd is None:
            calibrated_gd = gd
    if calibrated_gd is None:
        calibrated_gd = 4.0

    # Full criteria_v1_frozen.md resting protocol on calibrated_gd (with V1 1s raster) and historical 24.0
    full_calibrated = _evaluate_r1_r4(model, calibrated_gd, n_r1=100, n_r2=600, n_r3=100, record_v1_raster=True)
    v1_raster = full_calibrated.pop("v1_raster")
    print(f"full_calibrated gd={calibrated_gd}: all_pass={full_calibrated['all_pass']}", flush=True)
    full_historical_24 = _evaluate_r1_r4(model, 24.0, n_r1=100, n_r2=600, n_r3=100, record_v1_raster=False)
    full_historical_24.pop("v1_raster", None)
    print(f"full_historical gd=24.0: all_pass={full_historical_24['all_pass']} R2_E={full_historical_24['R2']['E_rate_Hz']:.1f} R4={full_historical_24['R4']['max_neuron_rate_Hz']:.1f}", flush=True)

    # Closed-loop P1 vs N1 on dev_starts_2025 (n=20, K=0.0, beta=0.5, 150 intervals = 3.0 s)
    starts = _dev_starts_2025(n_starts=20, radius=5.0)
    p1_eps = []
    for idx, p0 in enumerate(starts):
        ep = _run_closed_loop_episode(model, p0=p0, g_d=calibrated_gd, tau_v=0.1, f0_decoder=5.0, n_intervals=150, zero_action=False)
        p1_eps.append(ep)
        if idx in (0, 1, 9, 19):
            print(f"P1 ep {idx}: acq={ep['acquired']} occ={ep['occupancy_tail']:.2f} r={ep['final_r']:.2f} wall={ep['wall_s']:.2f}s", flush=True)
    n1_eps = [
        _run_closed_loop_episode(model, p0=p0, g_d=calibrated_gd, tau_v=0.0, f0_decoder=5.0, n_intervals=150, zero_action=True)
        for p0 in starts
    ]

    p1_walls = [e["wall_s"] for e in p1_eps]
    steady_ep_s = float(np.median(p1_walls[1:])) if len(p1_walls) > 1 else float(p1_walls[0])

    payload = {
        "schema": "jomission.fixation_boat.dev_calibration_r1_r4_and_v1.v1",
        "seed_used": args.seed,
        "held_out_seed_2026_touched": False,
        "jaxfne_version": str(jtfne.__version__),
        "jaxfne_git_sha": jaxfne_sha,
        "jomission_git_sha": jomission_sha,
        "calibrated_g_d": float(calibrated_gd),
        "screening_sweep": screening,
        "full_calibrated_r1_r4": full_calibrated,
        "full_historical_gd24_r1_r4": full_historical_24,
        "v1_1s_raster": v1_raster,
        "closed_loop_dev_2025": {
            "n_starts": len(starts),
            "n_intervals": 150,
            "restoring_k": 0.0,
            "damping_beta": 0.5,
            "P1": {
                "acquisition_rate": float(np.mean([1.0 if e["acquired"] else 0.0 for e in p1_eps])),
                "mean_occupancy_tail": float(np.mean([e["occupancy_tail"] for e in p1_eps])),
                "mean_final_r": float(np.mean([e["final_r"] for e in p1_eps])),
                "mean_min_r": float(np.mean([e["min_r"] for e in p1_eps])),
                "warmup_episode_wall_s": float(p1_walls[0]),
                "steady_median_episode_wall_s": steady_ep_s,
                "total_20_starts_wall_s": float(np.sum(p1_walls)),
            },
            "N1_zero_action": {
                "acquisition_rate": float(np.mean([1.0 if e["acquired"] else 0.0 for e in n1_eps])),
                "mean_final_r": float(np.mean([e["final_r"] for e in n1_eps])),
            },
            "compute_projection": {
                "stage1_dev_8_arms_x_20_starts_est_s": float(8.0 * 20.0 * steady_ep_s),
                "stage2_seed2026_8_arms_x_20_starts_est_s": float(8.0 * 20.0 * steady_ep_s),
            },
        },
    }
    out = ROOT / "results/fixation_boat/dev_calibration_r1_r4_and_v1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out} (calibrated_g_d={calibrated_gd}, P1_acq={payload['closed_loop_dev_2025']['P1']['acquisition_rate']:.2f}, steady_ep_s={steady_ep_s:.3f})")


if __name__ == "__main__":
    main()
