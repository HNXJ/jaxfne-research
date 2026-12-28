"""LANSA P23: the changes made by each arm and the three verdicts."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_lansa_p20_passive_geometry as p20  # noqa: E402
import run_lansa_p23_factor_list as p23  # noqa: E402

LAYERS = p23.em.LAYERS


def toy_edges(n=4000):
    rng = np.random.default_rng(0)
    ctype = np.array(["E"] * 60 + ["PV"] * 20 + ["SST"] * 20)
    return {"edge_pre": rng.integers(0, 100, n), "edge_post": rng.integers(0, 100, n), "edge_receptor": rng.integers(0, 3, n),
            "edge_weight_nS": rng.random(n), "edge_delay_steps": rng.integers(1, 45, n), "neuron_ctype": list(ctype)}


def test_shuffled_inputs_keep_degrees_and_touch_only_the_target() -> None:
    sp = toy_edges()
    out = p23.shuffled_inputs(sp, "PV", 1)
    pv = np.asarray(sp["neuron_ctype"])[sp["edge_post"]] == "PV"
    assert np.array_equal(out["edge_pre"][~pv], sp["edge_pre"][~pv]) and (out["edge_pre"][pv] != sp["edge_pre"][pv]).mean() > 0.9
    for r in range(3):
        m = pv & (sp["edge_receptor"] == r)
        assert np.array_equal(np.bincount(out["edge_pre"][m], minlength=100), np.bincount(sp["edge_pre"][m], minlength=100))


def test_half_connections_keep_the_total_weight_and_half_strength_the_edges() -> None:
    sp = toy_edges()
    few, weak = p23.build("half_connections", 1, sp), p23.build("half_strength", 1, sp)
    assert abs(few["edge_pre"].size / 4000 - 0.5) < 0.03
    assert abs(few["edge_weight_nS"].sum() / sp["edge_weight_nS"].sum() - 1) < 0.06
    assert np.allclose(weak["edge_weight_nS"] * 2, sp["edge_weight_nS"]) and weak["edge_pre"].size == 4000


def test_inhibitory_factor_keeps_layer_totals_and_restores() -> None:
    p6 = p23.p22.p6
    real = p6._compute_macaque_counts
    ref = real(5000, density_mode="chen2023", include_vip=True)
    for k in (0.5, 2.0):
        with p23.inhibitory_factor(k):
            c = p6._compute_macaque_counts(5000, density_mode="chen2023", include_vip=True)
        for lay in LAYERS:
            assert sum(v for (x, _), v in c.items() if x == lay) == sum(v for (x, _), v in ref.items() if x == lay)
            assert c[(lay, "E")] > 0 and abs(c[(lay, "PV")] - k * ref[(lay, "PV")]) <= 0.5
    assert p6._compute_macaque_counts is real


def test_neighbour_sites_tile_the_plane_with_the_density_of_the_column() -> None:
    sites = np.array(p23.neighbour_sites())
    d = np.hypot(*sites.T)
    assert len(sites) == 18 and np.allclose(sites.sum(axis=0), 0) and np.isclose(d.min(), p23.PATCH)
    assert np.isclose(np.sqrt(3) / 2 * p23.PATCH**2, np.pi * p23.RADIUS**2)
    assert 3.8 < d.max() + p23.RADIUS < 3.9


def geometry():
    rng = np.random.default_rng(3)
    return {lay: {"z": rng.uniform(0.5, 0.9, 40), "x_mm": rng.uniform(-0.5, 0.5, 40), "y_mm": np.zeros(40), "rho": np.linspace(0, 0.79, 40),
                  "L": np.full(40, 0.4), "d": np.full(40, 2.0), "x": np.full((40, 4), 0.5)} for lay in LAYERS}


def test_observation_arms_change_only_what_they_name(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(p23.p22, "geometry", lambda sp, seed: geometry())
    monkeypatch.setattr(p23, "cell_maps", lambda geo, q: seen.append((geo, q, list(p23.p21.PROBES))) or
                        {("network", "lsa", "pia"): np.array([np.full((21, 4), np.hypot(*p) ** 2) for p in p23.p21.PROBES])})
    monkeypatch.setattr(p23, "network_scores", lambda maps: next(iter(maps.values())))
    q, ref = np.arange(120)[None, :, None, None], geometry()
    for arm, moved in (("base", ()), ("lateral_shuffled", ("x_mm", "y_mm", "rho")), ("depth_shuffled", ("z",))):
        seen.clear()
        p23.observe(None, q, 1, arm)
        geo = seen[0][0]
        for lay in LAYERS:
            for k, v in ref[lay].items():
                assert np.array_equal(np.sort(geo[lay][k], axis=0), np.sort(v, axis=0))
                assert np.array_equal(geo[lay][k], v) == (k not in moved or k == "y_mm")
    seen.clear()
    p23.observe(None, q, 1, "half_radius")
    geo, part, _ = seen[0]
    kept = np.flatnonzero(np.concatenate([ref[lay]["rho"] for lay in LAYERS]) < 0.4)
    assert np.array_equal(part[0, :, 0, 0], kept) and sum(g["z"].size for g in geo.values()) == kept.size
    seen.clear()
    wide = p23.observe(None, q, 1, "wide_sheet")
    tiles = [(0.0, 0.0), *p23.neighbour_sites()]
    assert np.allclose(wide[:, 0, 0], [sum((x - a) ** 2 + (y - b) ** 2 for a, b in tiles) for x, y in p23.p21.PROBES])
    assert len(seen[1][2]) == 7 * 18 and len(p23.p21.PROBES) == 7


def test_collect_gives_each_verdict_on_planted_effects(tmp_path, monkeypatch) -> None:
    rng = np.random.default_rng(0)
    planted = {"wide_sheet": (0.0, 0.005), "half_radius": (-0.3, 0.02), "half_strength": (0.0, 0.2)}
    for seed in p23.SEEDS:
        level, runs = rng.normal(0.5, 0.1), {}
        for a in ("base", *p23.ARMS):
            shift, sd = planted.get(a, (0.0, 0.005)) if a != "base" else (0.0, 0.0)
            runs[a] = {"scores": {f"network/{o}/pia": {q: level + shift + rng.normal(0, sd) for q in p23.SCORES} for o in p20.OPERATORS}}
        (tmp_path / f"seed{seed}.json").write_text(json.dumps({"jaxfne": "x", "backend": "cpu", "script_sha256": "s", "arms": runs}))
    monkeypatch.setattr(p23, "OUT_DIR", tmp_path)
    monkeypatch.setattr(p23, "OUT_JSON", tmp_path / "out.json")
    p23.collect()
    v = json.loads((tmp_path / "out.json").read_text())["verdict"]["r_gm40"]
    assert v["half_radius"]["verdict"] == "matters"
    assert v["wide_sheet"]["verdict"].startswith("does not matter")
    assert v["half_strength"]["verdict"] == "no reliable effect; not settled"
    assert v["wide_sheet"]["smallest_limit_met"] < 0.02 and v["half_strength"]["smallest_limit_met"] > p23.MARGIN


def test_variance_share_matches_a_worked_example() -> None:
    e = p23.effect([1.0, 1.0, 1.2, 0.8], [0.0, 0.2, 0.0, -0.2])
    y = np.array([[1.0, 1.0, 1.2, 0.8], [0.0, 0.2, 0.0, -0.2]])
    between = 4 * ((y.mean(axis=1) - y.mean()) ** 2).sum()
    assert np.isclose(e["variance_share"], between / ((y - y.mean()) ** 2).sum()) and np.isclose(e["mean"], 1.0)
