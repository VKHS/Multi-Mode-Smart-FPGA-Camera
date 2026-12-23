"""The integers: folding of scales, widths, resizing, the packing trick, the processor engine."""
import shutil

import numpy as np
import pytest
from camnet import engine
from camnet.data import resize
from camnet.engine import COMPILER, NEON, PLAIN, Engine
from camnet.integers import MUL_BITS, SHIFT_MAX, SHIFT_MIN, WEIGHTS, Network, fold, requantise, run
from camnet.nets import TASKS, WIDTHS, Profile, narrow, profiles
from vectors import random_network, random_pictures


def test_fold_equals_real_arithmetic():
    rng = np.random.default_rng(1)
    scale, offset = np.exp(rng.uniform(-10, -0.7, 4000)), rng.uniform(-4e6, 4e6, 4000)
    a = rng.integers(-(1 << 23), 1 << 23, (64, 4000))
    b, m, s = fold(scale, offset)
    assert (m < 1 << MUL_BITS).all() and (s >= SHIFT_MIN).all() and (s <= SHIFT_MAX).all()
    real = scale * (a + offset)
    y = requantise(a, b, m, s)
    inside = (real > 1) & (real < 254)
    assert np.abs(y[inside] - real[inside]).max() < 0.51 + 254 * 2.0 ** -16                       # rounding to the nearest, up to the 17 bits of m
    assert (y[real < -1] == 0).all() and (y[real > 256] == 255).all()


def test_packed_products_separate():
    """Two sums of eight products in one cascade, as in rtl/cam_chain.v."""
    rng = np.random.default_rng(2)
    w, x0, x1 = rng.integers(-127, 128, (20000, 8)), rng.integers(0, 256, (20000, 8)), rng.integers(0, 256, (20000, 8))
    w[:4], x0[:4], x1[:4] = [[-127], [127], [-127], [127]], [[255], [255], [0], [0]], [[255], [0], [255], [255]]
    p = ((x1 * 65536 + x0) * w).sum(1)
    modulo = ((x1 % 8) * (w % 8)).sum(1) % 8
    k = ((p >> 16) - modulo + 4) % 8 - 4
    assert ((p >> 16) - k == (x1 * w).sum(1)).all() and (k * 65536 + (p & 0xFFFF) == (x0 * w).sum(1)).all()


def test_resize_is_an_area_average():
    x = np.random.default_rng(3).integers(0, 256, (2, 64, 64, 3), np.uint8)
    half = (x.reshape(2, 32, 2, 32, 2, 3).astype(int).sum((2, 4)) + 2) // 4
    assert (resize(x, 32) == half).all()
    assert (resize(np.full((1, 64, 64, 1), 77, np.uint8), 48) == 77).all()


def test_profiles():
    for t in TASKS:
        ps = profiles(t)
        assert len(ps) == len(WIDTHS) * len(TASKS[t]["sizes"]) and len({p.name for p in ps}) == len(ps)
        assert all(l.inputs % 8 == 0 and l.outputs % 8 == 0 for p in ps for l in p.layers())
    assert [narrow(c, 0.75) for c in (16, 32, 64, 128, 256)] == [16, 24, 48, 96, 192]
    assert Profile("cifar10", 1.0, 32).macs == 21151744


@pytest.mark.parametrize("task", ["mnist", "cifar10", "tinyimagenet"])
def test_processor_engine(task):
    size = min(TASKS[task]["sizes"])
    for bits in (8, 4):
        net = random_network(task, seed=bits, bits=bits, names=[f"w{w}_r{size}" for w in (100, 25)])
        for threads in (1, 2):
            e = Engine(net, threads)
            for name in net.profiles:
                x = random_pictures(task, size, 2, 4)
                want = run(net, name, x)
                for version in (PLAIN, COMPILER, NEON):
                    assert (e(name, x, version) == want).all(), (name, threads, version)


@pytest.mark.parametrize("name", ["mnist", "fashion", "cifar10", "tinyimagenet", "cifar10_w4", "mnist_stream", "fashion_stream"])
def test_trained_networks_fit(name):
    if not (WEIGHTS / f"{name}.npz").exists():
        pytest.skip("no weights")
    net = Network.load(name)
    assert net.check() < 1 << 24
    limit = 7 if name.endswith(("w4", "stream")) else 127
    assert max(int(np.abs(p.astype(int)).max()) for p in net.pw[1:]) <= limit


def test_frame_to_picture():
    """The C++ version of the preparation, for every kind of frame that a source can deliver."""
    from camnet import data, engine

    rng = np.random.default_rng(5)
    for h, w, c in ((480, 640, 3), (97, 61, 3), (48, 48, 1), (32, 32, 3), (33, 50, 1), (20, 30, 3)):
        f = rng.integers(0, 256, (h, w, c), np.uint8)
        views = [f, f[:, :, ::-1], f[::-1], f[:, ::-1]] + ([np.asfortranarray(f)] if h < 100 else [])
        for v in views:
            for size in (16, 24, 32, 64):
                for colours in (1, 3):
                    assert (engine.prepare(v, size, colours) == data.prepare(v, size, colours)).all(), (h, w, c, size, colours)
            assert (engine.prepare(v // 9, 24, c, 1999) == data.prepare(v // 9, 24, c, 1999)).all(), (h, w, c, "with a gain")
    white = np.full((720, 1280, 3), 255, np.uint8)
    assert (engine.prepare(white, 32, 1) == 255).all() and (engine.prepare(white, 32, 3) == 255).all()


def test_objects_are_cut_out_alike():
    """The C++ version of the cutting-out against its description in NumPy: noise, empty frames, objects at the edge, bright and dark ground, both orders of colours."""
    from camnet import data, engine

    rng = np.random.default_rng(6)
    for h, w, c in ((480, 640, 3), (480, 640, 1), (161, 170, 3), (720, 1280, 3), (319, 400, 3), (100, 90, 3), (1080, 1920, 1), (66, 65, 1)):
        ramp = np.broadcast_to(np.linspace(140, 250, w)[None, :, None], (h, w, c)).astype(np.uint8)
        thing, corner = ramp.copy(), ramp.copy()
        thing[h // 3:h // 2, w // 2 - w // 10:w // 2 + w // 20] = 20
        corner[: h // 4, (w - min(h, w)) // 2:(w - min(h, w)) // 2 + h // 5] = 30
        for f in (rng.integers(0, 256, (h, w, c), np.uint8), np.full((h, w, c), 200, np.uint8), np.zeros((h, w, c), np.uint8), thing, 255 - thing, corner, 255 - corner):
            for v in (f, f[:, :, ::-1], f[::-1, ::-1]):
                for digit in (True, False):
                    want, got = data.cut_out(v, digit), engine.cut_out(v, digit)
                    assert want.shape == got.shape and (want == got).all(), (h, w, c, digit)


def test_a_library_from_another_system_is_compiled_again(monkeypatch):
    """After a new image for the board, or in a copy of the repository from another PC, build/ps/ may hold a library that does not load here."""
    folder = engine.ROOT / "build" / "ps" / "from_elsewhere"
    monkeypatch.setattr(engine, "processor", lambda: folder.name)
    monkeypatch.setattr(engine, "_library", None)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        (folder / "libcamps.so").write_bytes(b"\x7fELF of a newer system")
        frame = np.random.default_rng(0).integers(0, 256, (48, 64, 3), dtype=np.uint8)
        assert engine.prepare(frame, 16, 3).shape == (16, 16, 3)
        assert (folder / "libcamps.so").stat().st_size > 10000
    finally:
        shutil.rmtree(folder)
