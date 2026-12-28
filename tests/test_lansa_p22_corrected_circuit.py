"""LANSA P22: the parts that P21 did not already test."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_lansa_p20_passive_geometry as p20  # noqa: E402
import run_lansa_p21_corrected_depth as p21  # noqa: E402
import run_lansa_p22_corrected_circuit as p22  # noqa: E402


def test_holm_matches_a_worked_example() -> None:
    assert np.allclose(p22.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_context_managers_restore_the_shared_tables() -> None:
    depths, soma = dict(p22.sgf.LAYER_DEPTH_BOUNDS_MM), dict(p20.SOMA_UM)
    with p22.deep_layers(), p22.same_soma(True):
        assert set(p20.SOMA_UM.values()) == {17.0}
        assert p22.sgf.LAYER_DEPTH_BOUNDS_MM["D"][1] == depths["D"][1] * 1.75
    assert (p22.sgf.LAYER_DEPTH_BOUNDS_MM, p20.SOMA_UM) == (depths, soma)


def test_kinetics_keep_charge_or_peak() -> None:
    """At low frequency equal charge gives equal power; at fixed peak SST loses charge and superficial PV gains it."""
    pops = [f"{lay}_{ct}" for lay in "SMD" for ct in ("E", "PV", "SST", "VIP")]
    rates = {p: (5.0 if p.endswith(("PV", "SST")) else 0.0) for p in pops}
    k_in = {(p, lay): 10.0 for p in pops for lay in "SMD"}
    real, p20.in_degrees = p20.in_degrees, lambda sp: k_in
    try:
        ref, charge, peak = (p22.input_spectra(None, rates, a) for a in ("base", "kinetics_charge", "kinetics_peak"))
    finally:
        p20.in_degrees = real
    f = int(np.argmin(p20.FREQS))
    assert np.allclose(charge[:, 2:, f], ref[:, 2:, f], rtol=0.12)
    assert np.all(peak[:, 3, f] < 0.3 * ref[:, 3, f]) and peak[0, 2, f] > 1.8 * ref[0, 2, f] and peak[2, 2, f] < ref[2, 2, f]


def test_seeds_are_new_and_draw_their_own_dendrites() -> None:
    assert not set(p22.SEEDS) & set(p21.SEEDS)
    counts = {f"{lay}_{ct}": 3 for lay in "SMD" for ct in ("E", "PV", "SST", "VIP")}
    a, b = (p22.geometry({"counts": counts}, s) for s in p22.SEEDS[:2])
    assert not np.allclose(a["D"]["L"], b["D"]["L"])


def test_flat_density_is_flat_and_keeps_type_totals() -> None:
    real = p22.p6._compute_macaque_counts
    ref = real(5000)
    with p22.flat_density(True):
        flat = p22.p6._compute_macaque_counts(5000)
    assert p22.p6._compute_macaque_counts is real
    for ct in ("E", "PV", "SST", "VIP"):
        assert abs(sum(flat[(x, ct)] for x in "SMD") - sum(ref[(x, ct)] for x in "SMD")) <= 2
    per_mm = [flat[(x, "E")] / np.ptp(p22.sgf.LAYER_DEPTH_BOUNDS_MM[x]) for x in "SMD"]
    assert np.ptp(per_mm) / np.mean(per_mm) < 0.01 and ref[("S", "E")] > ref[("D", "E")]


def test_one_type_moves_only_inhibitory_inputs() -> None:
    sp = {"counts": {f"{lay}_{ct}": 100 for lay in "SMD" for ct in ("E", "PV", "SST", "VIP")}}
    a, b = p22.geometry(sp, 1101), p22.geometry(sp, 1101, one_type=True)
    assert np.array_equal(a["D"]["x"][:, :2], b["D"]["x"][:, :2]) and np.array_equal(a["D"]["L"], b["D"]["L"])
    assert a["D"]["x"][:, 2].max() < 0.06 and b["D"]["x"][:, 2].max() > 0.6 and b["D"]["x"][:, 3].min() < 0.3


def test_one_type_gives_every_interneuron_one_time_course_at_equal_charge() -> None:
    tau, rec = (2.0, 6.0, 6.0, 8.0, 2.0, 2.0, 6.0, 2.0), np.array([0, 1, 2, 3, 6])
    sp = {"receptor_tau_ms": tau, "edge_receptor": rec, "edge_weight_nS": np.array([2.0, 6.0, 6.0, 5.0, 6.0]), "neuron_ctype": ["E", "PV", "SST", "VIP"]}
    new = p22.one_interneuron(sp)
    assert {new["receptor_tau_ms"][r] for r in (1, 2, 3, 6)} == {6.0}
    assert np.isclose(new["edge_weight_nS"][3] * 6.0, 5.0 * 8.0) and sp["edge_weight_nS"][3] == 5.0


def test_component_verdict_can_say_each_answer() -> None:
    def cell(lo, hi):
        return {"lo": lo, "hi": hi}

    def case(base, now, change):
        keys = [f"network/{o}/pia" for o in p20.OPERATORS]

        def wrap(c):
            return {"pia": {k: {"r_ab": c, "r_gm40": c} for k in keys}}

        return p22.component_verdict({"base": wrap(base), "arm": wrap(now)}, wrap(change), "network")["gamma"]

    kept, lost, same, fall = cell(0.4, 0.6), cell(-0.3, 0.1), cell(-0.1, 0.1), cell(-0.5, -0.2)
    assert case(kept, lost, fall) == "needed" and case(kept, kept, fall) == "strengthens"
    assert case(kept, lost, same) == "not shown" and case(lost, lost, fall) == "not present in base"


def test_collect_finds_a_planted_loss_and_reports_a_failed_control(tmp_path, monkeypatch) -> None:
    arms = [*p22.SIMULATED, "same_dendrites", *(f"{a}_same_dendrites" for a in p22.FACTORIAL[1:])]
    srcs = [f"{c}/{o}/pia" for c in ("network", "self", "passive") for o in p20.OPERATORS]
    keys = ("r_ab", "r_gm40", "ssim_100", "ssim_V1", "d_theta")

    def write(lost):
        rng = np.random.default_rng(0)
        for seed in p22.SEEDS:
            runs = {}
            for a in arms:
                level = dict(zip(keys, (0.8, 0.5, 0.4, 0.3, 0.0)))
                if a in lost:
                    level["r_gm40"] = -0.4
                row = {"scores": {"pia": {s: {k: v + rng.normal(0, 0.02) for k, v in level.items()} for s in srcs}}}
                if a in ("base", "no_pv_sst", "mouse"):
                    row["pv_sst_share"] = {"/".join(s.split("/")[1:]): {"theta": 0.3, "ab": -0.1} for s in srcs}
                    row["pv_sst_share"] = {s: {b: v + rng.normal(0, 0.01) for b, v in r.items()} for s, r in row["pv_sst_share"].items()}
                    row["phase"] = {b: {k: rng.normal(0, 0.1) for k in ("spk_cos_PV_SST", "rec_cos_PV_SST")} for b in ("theta", "ab")}
                runs[a] = row
            (tmp_path / f"seed{seed}.json").write_text(json.dumps({"jaxfne": "x", "backend": "cpu", "arms": runs}))
        p22.collect()
        return json.loads((tmp_path / "out.json").read_text())

    monkeypatch.setattr(p22, "OUT_DIR", tmp_path)
    monkeypatch.setattr(p22, "OUT_JSON", tmp_path / "out.json")
    v = write({"density_flat", "density_flat_one_type_same_dendrites", "mouse"})["verdict"]
    net = v["C0"]["network"]
    assert net["density"] == {"alpha/beta": "not shown", "gamma": "needed"} and net["neuron type"]["gamma"] == "not shown"
    assert net["control"] == "passed" and v["C4"] == "reversed" and v["C5"] == "repeats"
    out = write(set())
    assert out["verdict"]["C0"]["network"]["control"].startswith("failed") and out["verdict"]["C4"] == "not shown"

    import build_lansa_v6_2_figures as figures

    monkeypatch.setattr(figures, "load", lambda name: out)
    figures.fig15(tmp_path)
    assert (tmp_path / "fig15_v6_2_components.png").stat().st_size > 10_000


def test_interaction_with_density_quoted_in_the_paper() -> None:
    root = Path(__file__).resolve().parents[1]
    table = json.loads((root / "results/lansa_divergence/lansa_p22_corrected_circuit_v1.json").read_text(encoding="utf-8"))["table"]
    tex = (root / "works/lansa/paper/main.tex").read_text(encoding="utf-8")
    for op in ("lsa", "point"):
        v = {a: np.array(t["pia"][f"network/{op}/pia"]["r_gm40"]["values"]) for a, t in table.items()}
        for alone, both in (("same_dendrites", "density_flat_same_dendrites"), ("one_type", "density_flat_one_type")):
            flat = v[both] - v["density_flat"]
            x = flat - (v[alone] - v["base"])
            half = stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / x.size**0.5
            assert f"${x.mean():.2f}$ $[{x.mean() - half:.2f},{x.mean() + half:.2f}]$" in tex
            assert f"{flat.mean():.2f}$ $[" in tex and x.mean() - half > 0
