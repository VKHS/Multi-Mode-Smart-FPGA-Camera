"""Computed pictures, known answers. Nothing here needs a download; the complete sweeps are in sim/test_known.py and experiments/synthetic.py.

    python -m pytest -m synthetic tests
"""
import json
import shutil

import numpy as np
import pytest

from camnet import data, known, synthetic
from camnet.integers import WEIGHTS, Network, fold, run
from camnet.nets import MODES, TASKS, Profile, tagged
from camnet.synthetic import Observer, dots, shapes, stimuli, with_noise

pytestmark = pytest.mark.synthetic
ROOT = data.ROOT
trained = pytest.mark.skipif(not (WEIGHTS / "shapes.npz").exists(), reason="needs weights/shapes.npz")
verilator = pytest.mark.skipif(not shutil.which("verilator"), reason="needs Verilator")


# ------------------------------------------------------------------ networks whose answers are known
def test_copies_are_exact():
    """The hand-made networks rest on this: a sum of w x with any known total of the weights, divided by that total, gives back every byte."""
    x = np.arange(256)
    for total in range(2, 32 * 127 + 1, 3):
        b, m, s = fold(1 / total, 0.0)
        assert (((x * total + int(b)) * int(m) >> int(s)) == x).all()


@pytest.mark.parametrize("task", ["mnist", "cifar10", "tinyimagenet"])
def test_counting(task):
    net, classes, colours = known.counter(task, seed=3), TASKS[task]["classes"], TASKS[task]["colours"]
    for name, p in net.profiles.items():
        if p.size > 32:
            continue
        x = np.stack([dots(k, p.size, colours, seed=1) for k in (0, 1, classes // 2, classes - 1)] + list(stimuli(p.size, colours).values()))
        sums = run(net, name, x)
        assert (sums == known.light(net, name, x)).all()
        assert sums[:4].argmax(1).tolist() == [0, 1, classes // 2, classes - 1]


def test_counting_notices_one_weight_that_is_off_by_one():
    net, rng = known.counter("cifar10", seed=5), np.random.default_rng(0)
    x = np.stack([dots(9, 16, 3), dots(100, 16, 3)])
    want = known.light(net, "w50_r16", x)
    layers = net.profiles["w50_r16"].layers()
    for k in range(40):
        l = int(rng.integers(len(layers)))
        w, at = [(net.pw[l], (rng.integers(layers[l].outputs), rng.integers(layers[l].inputs))), (net.dw[l], (rng.integers(layers[l].inputs), rng.integers(9)))][k % 2]
        old = w[at]
        w[at] = old + 1 if old < 127 else old - 1
        assert (run(net, "w50_r16", x) != want).any(), (k, l, at)
        w[at] = old


def test_counting_beyond_the_last_class():
    net = known.counter("mnist")
    assert run(net, "w50_r16", np.stack([dots(k, 16) for k in (9, 10, 40, 256)])).argmax(1).tolist() == [9] * 4


def test_direction_of_a_line():
    net = known.compass("mnist", seed=2)
    x = np.stack([known.line(16, d, o, a) for d in known.DIRECTIONS for o in (-4, 0, 4) for a in (9, 100, 255)])
    assert run(net, "w25_r16", x).argmax(1).tolist() == [k for k in range(4) for _ in range(9)]


@pytest.mark.parametrize("seed", range(3))
def test_bytes_that_only_move(seed):
    net, name, plan = known.conveyor(seed, layers=((16, 1), (8, 2), (24, 1)), size=12, colours=1 + 2 * (seed % 2))
    x = stimuli(12, net.colours)["noise"]
    trace = []
    run(net, name, x[None], trace)
    assert all((t[0] == m).all() for t, m in zip(trace[1::2], known.moved(x, plan)))


@pytest.mark.parametrize("task", ["mnist", "cifar10"])
def test_by_the_book(task):
    net = Network.load(task)
    for x in (stimuli(16, net.colours)["noise"], stimuli(16, net.colours)["white"]):
        assert (known.by_the_book(net, "w25_r16", x) == run(net, "w25_r16", x[None])[0]).all()


def test_order_of_the_channels():
    net = Network.load("cifar10")
    x = np.stack([stimuli(16, 3)["noise in colour"], stimuli(16, 3)["yellow"]])
    for name in ("w100_r16", "w50_r16"):
        other = known.shuffled(net, name, seed=1)
        assert not (other.pw[1] == net.weights_of(name)[0][1][1]).all()
        assert (run(other, name, x) == run(net, name, x)).all()


@verilator
def test_known_answers_in_the_verilog():
    import test_known

    v, r = test_known.Versions(), test_known.Report()
    for task in ("mnist", "cifar10"):
        net, colours = known.counter(task), TASKS[task]["colours"]
        x = np.stack([dots(k, 16, colours) for k in range(10)])
        for version in ("C++, vectors by hand", "HLS C++", "Verilog, multi-mode"):
            sums, wrong = v.ask(version, net, [("w25_r16", x)])
            assert wrong == 0 and (sums[0] == known.light(net, "w25_r16", x)).all() and sums[0].argmax(1).tolist() == list(range(10)), version
    test_known.planted(v, r, quick=True)
    assert all(any(q["found"].values()) for q in r.planted["rows"])


# ------------------------------------------------------------------ the generator
def test_every_dataset_has_a_tag():
    assert set(tagged("real")) == {"mnist", "fashion", "cifar10", "tinyimagenet"} and tagged("synthetic") == ["shapes"]
    for f in (ROOT / "results").glob("*.json"):
        r = json.loads(f.read_text())
        about = isinstance(r, dict) and (r.get("task") in tagged("synthetic") or "synthetic" in f.name or "shapes." in f.name and "training" in f.name)
        assert not about or str(r.get("data", "")).startswith("synthetic"), f"{f.name} comes from computed pictures and does not say so"


def test_the_same_bytes_everywhere():
    assert data.digest(synthetic.dataset(test_only=True)) == data.TEST_DIGEST["shapes"]


def test_a_picture_does_not_depend_on_the_others():
    x, y, _ = shapes(50, "test", first=4090)
    one, k, _ = shapes(1, "test", first=4096)
    assert (one[0] == x[6]).all() and k[0] == y[6]


def test_noise():
    x, _, how = shapes(2000)
    assert x.min() > 0 and x.max() < 255                               # never cut off, so it stays normal
    z = (x[..., 0] - how.background[:, None, None] - how.contrast[:, None, None] * synthetic.clean(how) / 16) / how.sigma[:, None, None]
    assert abs(z.mean()) < 0.005 and abs(z.std() - 1) < 0.005
    assert abs((z[:, 1:] * z[:, :-1]).mean()) < 0.005 and abs((z[1:] * z[:-1]).mean()) < 0.005


def test_shapes_have_the_same_area():
    area = np.array([[synthetic.cover(k, t, 96).sum() / 16 for t in range(0, 64, 4)] for k in synthetic.KINDS])
    assert abs(area.mean(1) - 96).max() < 3                            # the amount of light does not give the class away
    assert data.CLASSES["shapes"] == synthetic.KINDS


def test_factors_can_be_held():
    x, y, how = shapes(300, contrast=30, sigma=8, area=68)
    assert (how.contrast == 30).all() and (how.sigma == 8).all() and set(how.area) == {68} and len(set(y)) == 10
    again, _ = with_noise(how, contrast=30)
    assert (again == x).all()
    fainter, h = with_noise(how, contrast=10)
    assert (h.dx == how.dx).all() and 0 < (x.astype(int) - fainter).max() <= 21


@pytest.mark.parametrize("size", [32, 16])
def test_the_observer_is_as_good_as_it_says(size):
    x, y, how = shapes(3000, "test")
    p = Observer(size).posterior(data.resize(x, size), how)
    hit, said = p.argmax(1) == y, p.max(1)
    assert abs(hit.mean() - said.mean()) < 3.5 * np.sqrt((said * (1 - said)).sum()) / len(y)
    for lo, hi in ((0, 0.4), (0.4, 0.7), (0.7, 0.95)):                 # also in every part of the scale
        k = (said >= lo) & (said < hi)
        assert abs(hit[k].mean() - said[k].mean()) < 3.5 * np.sqrt(0.25 / k.sum())


# ------------------------------------------------------------------ the trained network and the experiments
@trained
def test_no_mode_beats_the_best_observer():
    from camnet.engine import Engine

    net = Network.load("shapes")
    x, y, how = shapes(3000, "test")
    truth, engine = Observer(32).posterior(x, how), Engine(net)
    best = (truth.argmax(1) == y).mean()
    for name in MODES["shapes"].values():
        a = engine(name, data.resize(x, net.profiles[name].size)).argmax(1)
        counted, known_ = (a == y).mean(), truth[np.arange(len(y)), a].mean()
        assert known_ <= truth.max(1).mean() + 1e-9 and counted <= best + 0.01
        assert abs(counted - known_) < 3.5 * np.sqrt(0.25 / len(y))      # the accuracy counted and the accuracy from the truth: two measurements of one thing


def test_disturbances():
    from experiments.disturbed import DISTURBANCES, disturb

    x = shapes(16)[0]
    for colours in (1, 3):
        p = np.repeat(x, colours, 3)
        for name, (_, _, levels) in DISTURBANCES.items():
            assert (disturb(p, name, levels[0]) == p).all(), name       # the first level leaves the picture alone
            assert all(disturb(p, name, v).shape == p.shape for v in levels[1:3])
            assert (disturb(p, name, levels[-1]) != p).mean() > 0.2, name


@trained
def test_experiment_in_short(monkeypatch):
    from experiments import synthetic as e

    monkeypatch.setattr("sys.argv", ["synthetic.py", "--pictures", "60"])
    r = e.main()
    best = r["standard"]["best"]["best, 32 pixels"]["accuracy"]
    assert all(m["counted"] <= best + 0.06 for m in r["standard"]["modes"].values())
    assert abs(sum(v for k, v in r["standard"]["second looks"].items() if k.startswith("sure") or k.startswith("asked,") and k != "asked, nobody can be sure") - 1) < 1e-9


def test_profiles_of_the_shapes():
    assert [Profile("shapes", 1.0, 32).layers()] == [Profile("mnist", 1.0, 32).layers()] and MODES["shapes"] == MODES["mnist"]
