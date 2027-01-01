"""Checks of stream.py against known answers. Run: python -m pytest test_stream.py"""

import numpy as np
import pytest

import stream


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    return stream.Net(stream.library(str(tmp_path_factory.mktemp("so"))), 1)


def test_every_pair_of_groups_is_linked_equally(net):
    """4 inputs from the own module, one from each other group, for every E cell on average."""
    n = np.array([[((net.src == i) & (net.dst == j) & (net.cross == (i != j))).sum() for j in range(8)] for i in range(8)]) / 576
    assert np.allclose(np.diag(n), 4)
    assert np.allclose(n[~np.eye(8, dtype=bool)], 1, atol=0.15)
    assert net.cross.sum() == 7 * 8 * 576


def test_cells_and_bytes_match_the_kernel(net):
    """With the kernel's own (pair) rule and no cues, 100 ms give the spikes and the weights of jaxfne's simulator."""
    fj = stream.fj
    sim = fj.FractalSim(net.genome, fj.SimConfig(plasticity="byte", v_init="spread", max_spikes=2048, block=64))
    state, out = sim.run(sim.init(), 1000)
    assert int(np.asarray(out["overflow_spikes"]).sum()) == 0
    st, rates, _ = net.go(net.init(), [0] * 20, "pair")
    kernel, ours = np.asarray(out["n_spikes"]).sum(0), np.rint(rates * net.sizes * 0.005).sum(0)
    print("kernel", kernel, "here", ours[:8].sum(), ours[8:].sum())
    assert kernel[0] > 500
    assert abs(ours[:8].sum() - kernel[0]) <= 0.002 * kernel[0]  # single spikes move by a step: float32 rounding of the compilers
    assert abs(ours[8:].sum() - kernel[1]) <= 0.002 * kernel[1]
    total, ours_total = (sum(int(np.asarray(w).astype(np.int64).sum()) for w in ws) for ws in (state["W"].values(), [st["W"]]))
    learned = total - int(net.W0.astype(np.int64).sum())
    assert abs(learned) > 200 and abs(ours_total - total) <= 0.1 * abs(learned)


def test_frozen_keeps_every_byte(net):
    st = net.init()
    st["W"][:] = np.arange(len(st["W"])) % 40
    after, _, _ = net.go(st, [1] * 40, "frozen")
    assert (after["W"] == st["W"]).all()


@pytest.mark.parametrize("rule", ["target", "source", "once"])
def test_learned_link_has_the_planted_direction(net, rule):
    """A then D, always: A to D grows; D to A, and A to F which is never used, stay at the level of background firing."""
    st, _, _ = net.go(net.init(), [0] * 200, rule)
    st, _, _ = net.go(st, stream.codes_of([(stream.A, stream.D)] * 60), rule)
    m = net.links(st)
    assert m[stream.A, stream.D] > 0.8
    assert m[stream.D, stream.A] < 0.5 * m[stream.A, stream.D]
    assert m[stream.A, stream.F] < 0.5 * m[stream.A, stream.D]


def test_a_lone_cue_erases_only_what_the_rule_says(net):
    """The signature of the two rules: D alone erases A to D under 'target', A alone erases it under 'source'."""
    kept = {}
    for rule in ("target", "source", "once"):
        st, _, _ = net.go(net.init(), [0] * 200, rule)
        st, _, _ = net.go(st, stream.codes_of([(stream.A, stream.D)] * 60), rule)
        before = net.links(st)[stream.A, stream.D]
        for lone in (stream.A, stream.D):
            s, _, _ = net.go(st, ([1 << lone] * 10 + [0] * 50) * 60, rule)
            kept[rule, lone] = net.links(s)[stream.A, stream.D] / before
    print(kept)
    assert kept["target", stream.D] < 0.6 and kept["target", stream.A] > 0.8
    assert kept["once", stream.A] < 0.75 and kept["once", stream.D] > 0.8
    assert kept["source", stream.A] < 0.6 and kept["source", stream.D] > 0.8


def test_the_choice_stream_sets_the_two_probabilities_against_each_other():
    """In A and E the likelier successor is the one that is rarer evidence for its source."""
    t = stream.sequence("ordered", 1, 1204, "choice")
    n = np.zeros((8, 8))
    np.add.at(n, (t[:, 0], t[:, 1]), 1)
    assert np.isclose(stream.choice(n / n.sum(1, keepdims=True).clip(1)), 2)
    assert np.isclose(stream.choice(n / n.sum(0, keepdims=True).clip(1)), 1 / 3)


def test_contrast_is_zero_without_order():
    """X vanishes for weights that follow only the source, only the target, or a constant; it is 4/3 for both probabilities of the stream."""
    rng = np.random.default_rng(0)
    for m in (rng.random((8, 1)) + np.zeros((8, 8)), rng.random((1, 8)) + np.zeros((8, 8))):
        assert abs(stream.contrast(m)) < 1e-12
    for own in (1, 1 / 3):
        m = np.zeros((8, 8))
        for k, q in enumerate(stream.LINKS):
            m[q] = own if k < 3 else 4 / 3 - own
        assert np.isclose(stream.contrast(m), 4 / 3)
