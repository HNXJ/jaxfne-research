"""LANSA P24: what each rewiring keeps and loses, and the contrasts."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_lansa_p20_passive_geometry as p20  # noqa: E402
import run_lansa_p24_layer_vs_distance as p24  # noqa: E402


def toy(n=600):
    """Local, layered wiring: excitatory cells (receptor 0) and PV cells (receptor 1)."""
    rng = np.random.default_rng(0)
    layer, ctype = rng.choice(list("SMD"), n), np.where(np.arange(n) % 5, "E", "PV")
    x, y = rng.uniform(-0.4, 0.4, (2, n))
    p = np.exp(-((x[:, None] - x) ** 2 + (y[:, None] - y) ** 2) / 0.02) * np.where(layer[:, None] == layer, 0.5, 0.05)
    np.fill_diagonal(p, 0)
    pre, post = np.nonzero(rng.random((n, n)) < p)
    sp = {"n_total": n, "neuron_layer": list(layer), "neuron_ctype": list(ctype), "edge_pre": pre, "edge_post": post,
          "edge_receptor": (ctype[pre] == "PV").astype(int), "edge_weight_nS": rng.random(pre.size)}
    return sp, x, y


def counts(sp, *keys):
    return np.unique(np.stack(keys), axis=1, return_counts=True)


@pytest.mark.parametrize("arm,keep_layer,keep_distance", [("both_kept", True, True), ("layer_lost", False, True), ("distance_lost", True, False), ("both_lost", False, False)])
def test_each_rewiring_keeps_and_loses_what_it_names(arm, keep_layer, keep_distance) -> None:
    sp, x, y = toy()
    assert p24.KEPT[arm] == (keep_layer, keep_distance)
    out = p24.rewire(sp, x, y, 1, layer=keep_layer, distance=keep_distance, sweeps=1500)
    pre0, pre1, post, rec = sp["edge_pre"], out["edge_pre"], sp["edge_post"], sp["edge_receptor"]
    lay, e = np.asarray(sp["neuron_layer"]), np.asarray(sp["neuron_ctype"])[post] == "E"
    assert np.array_equal(pre0[~e], pre1[~e]) and (pre0[e] != pre1[e]).mean() > 0.4
    assert out["edge_weight_nS"] is sp["edge_weight_nS"] and out["edge_post"] is post
    for r in (0, 1):
        assert np.array_equal(np.bincount(pre0[e & (rec == r)], minlength=600), np.bincount(pre1[e & (rec == r)], minlength=600))
    assert not (pre1 == post).any() and np.unique(pre1 * 600 + post).size == pre1.size

    def ring(pre):
        return np.floor(np.hypot(x[pre] - x[post], y[pre] - y[post]) / p24.RING_MM)

    same0, same1 = (float((lay[p] == lay[post])[e].mean()) for p in (pre0, pre1))
    if keep_layer:
        for a, b in zip(counts(sp, post, rec, np.unique(lay, return_inverse=True)[1][pre0]), counts(sp, post, rec, np.unique(lay, return_inverse=True)[1][pre1])):
            assert np.array_equal(a, b)
    else:
        assert same0 > 0.7 and same1 < 0.45
    assert np.array_equal(ring(pre0), ring(pre1)) == keep_distance
    if not keep_distance:
        assert ring(pre1)[e].mean() > 1.8 * ring(pre0)[e].mean()


def test_base_is_the_circuit_of_p22() -> None:
    sp, x, y = p24.build_base(1)
    ref = p24.p22.build("base", 1)
    assert all(np.array_equal(sp[k], ref[k]) for k in ("edge_pre", "edge_post", "edge_delay_steps"))
    geo = p24.p22.geometry(sp, 1)["S"]
    assert np.allclose(geo["x_mm"], x[sp["pop_slices"]["S_E"]]) and np.allclose(geo["y_mm"], y[sp["pop_slices"]["S_E"]])


def planted(tmp_path, monkeypatch, shift, fast=1.0):
    rng = np.random.default_rng(0)
    for seed in p24.SEEDS:
        level = rng.normal(0.4, 0.05)
        runs = {a: {"scores": {f"network/{o}/pia": {q: level + shift.get(a, 0.0) + rng.normal(0, 0.01) for q in p24.p23.SCORES} for o in p20.OPERATORS},
                    "rates_hz": {"S_E": 2.0 * (fast if a == "layer_lost" else 1.0), "M_PV": 17.0}, "wiring": {"same_layer": 0.5}} for a in p24.ARMS}
        (tmp_path / f"seed{seed}.json").write_text(json.dumps({"jaxfne": "x", "backend": "cpu", "script_sha256": "s", "arms": runs}))
    monkeypatch.setattr(p24, "OUT_DIR", tmp_path)
    monkeypatch.setattr(p24, "OUT_JSON", tmp_path / "out.json")
    p24.collect()
    return json.loads((tmp_path / "out.json").read_text())


def test_collect_tells_a_layer_effect_from_a_distance_effect(tmp_path, monkeypatch) -> None:
    out = planted(tmp_path, monkeypatch, {"layer_lost": -0.6, "both_lost": -0.6})
    v = {c: x["verdict"] for c, x in out["verdict"]["r_gm40"].items()}
    assert v["layer"] == v["both"] == v["layer_minus_distance"] == "matters"
    assert all(v[c].startswith("does not matter") for c in ("identity", "distance", "interaction"))
    assert out["contrast"]["layer"]["lsa"]["r_gm40"]["mean"] < -0.5 and "variance_share" not in out["contrast"]["interaction"]["lsa"]["r_gm40"]
    assert not any(out["rates_unmatched"].values())
    assert out["reading_r_gm40"] == "layer carries the effect" and abs(out["fraction_of_both_r_gm40"]["layer"]["lsa"] - 1) < 0.1


@pytest.mark.parametrize("shift,said", [
    ({"distance_lost": -0.6, "both_lost": -0.6}, "distance carries the effect"),
    ({"layer_lost": -0.4, "distance_lost": -0.03, "both_lost": -0.6}, "layer carries the effect"),
    ({"layer_lost": -0.4, "distance_lost": -0.4, "both_lost": -0.6}, "each loss alone lowers gamma"),
    ({"layer_lost": -0.03, "both_lost": -0.6}, "either cue is enough; only losing both lowers gamma by more than the limit"),
    (dict.fromkeys(p24.KEPT, -0.6), "the rewiring itself accounts for the change; layer and distance cannot be separated"),
    ({"layer_lost": -0.6}, "P23 not repeated; the split is not interpreted"),
    ({"both_lost": 0.6}, "P23 not repeated; the split is not interpreted"),
])
def test_reading_follows_the_plan(tmp_path, monkeypatch, shift, said) -> None:
    assert planted(tmp_path, monkeypatch, shift)["reading_r_gm40"] == said


def test_collect_finds_an_interaction_and_names_unmatched_rates(tmp_path, monkeypatch) -> None:
    out = planted(tmp_path, monkeypatch, {"both_lost": -0.6}, fast=1.2)
    v = {c: x["verdict"] for c, x in out["verdict"]["r_gm40"].items()}
    assert v["interaction"] == "matters" and v["layer"].startswith("does not matter")
    assert [k for k, v in out["rates_unmatched"].items() if v] == ["layer_lost against base", "layer_lost against both_kept"]
