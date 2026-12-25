"""The smoke test under test. It has to pass when everything is in order, and when something is broken, it has to stop at that part and say so."""
import json
import shutil

import numpy as np
import pytest

import smoke
from camnet.integers import Network, run
from camnet.nets import MODES

pytestmark = pytest.mark.smoke
needs_verilator = pytest.mark.skipif(not shutil.which("verilator"), reason="needs Verilator")


def go(how="simulated", **options):
    """All steps; returns {step: result}, the text of the first failure, and what was printed."""
    lines = []
    s = smoke.Smoke(how, say=lambda text, **k: lines.append(text), **options)
    s.run()
    steps = {r["step"]: r["result"] for r in s.report["steps"]}
    first = next((r["text"] + " " + r.get("hint", "") for r in s.report["steps"] if r["result"] == "failed"), "")
    return steps, first, "".join(lines)


@pytest.fixture
def simulate(monkeypatch):
    monkeypatch.setenv("SMARTCAM_SIMULATE", "1")
    return monkeypatch


def broken_board(simulate, **settings):
    """The next boards have a fault from the beginning."""
    import board

    right = board.Board.__init__

    def init(self, *a, **k):
        right(self, *a, **k)
        self.patience = 0.05
        for name, value in settings.items():
            self.set(name, value)

    simulate.setattr(board.Board, "__init__", init)


def test_stored_sums_are_those_of_the_reference():
    """pynq/smoke.npz is right, and it still belongs to the weights of the repository."""
    from camnet import data

    z = np.load(smoke.HERE / "smoke.npz")
    for task in smoke.SIMPLE:
        net = Network.load(task)
        for name in MODES[task].values():
            assert (run(net, name, data.resize(z[f"{task}/pictures"], net.profiles[name].size)) == z[f"{task}/{name}"]).all()


@needs_verilator
def test_everything_in_order(simulate, capsys):
    assert smoke.main(["--simulate"]) == 0
    text = capsys.readouterr().out
    assert "0 failed" in text and "Everything works" in text
    report = json.loads((smoke.ROOT / "build" / "smoke.json").read_text())
    assert report["ok"] == 13 and report["change"]["clocks"][0] == report["change"]["clocks"][1]


def test_without_the_logic():
    steps, _, _ = go("processor")
    assert set(steps.values()) <= {"ok", "skipped"} and "modes" not in steps


def test_a_damaged_file(simulate, tmp_path):
    """A bitstream that lost its last bytes on the way, and one that Windows has treated as text."""
    for damage in (lambda b: b[:-100], lambda b: b.replace(b"\n", b"\r\n")):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        shutil.copytree(smoke.ROOT / "overlay", folder / "overlay", ignore=shutil.ignore_patterns("rtl", "__pycache__"))
        for name in ("pynq", "weights"):
            (folder / name).symlink_to(smoke.ROOT / name)
        f = folder / "overlay" / "smartcam.bit"
        f.write_bytes(damage(f.read_bytes()))
        simulate.setattr(smoke, "ROOT", folder)
        steps, first, _ = go()
        assert steps["files"] == "failed" and "smartcam.bit is not the file" in first and steps["overlay"] == steps["modes"] == "not tried"


@needs_verilator
def test_a_data_port_of_32_bits(simulate):
    broken_board(simulate, width=32)
    steps, first, _ = go()
    assert [steps[s] for s in ("overlay", "clock", "port", "counts", "tables", "modes")] == ["ok", "ok", "failed", "not tried", "not tried", "not tried"]
    assert "32 bits per clock instead of 64" in first
    assert steps["adaptive"] == steps["page"] == "ok"                      # the processor can still do all of this


@needs_verilator
def test_a_driver_that_forgets_the_cache(simulate):
    import board

    simulate.setattr(board.Buffer, "invalidate", lambda self: None)
    steps, first, _ = go()
    assert steps["port"] == "failed" and "0xa5a5a5a5a5a5a5a5" in first


@needs_verilator
def test_wrong_weights(simulate):
    """One weight of one network differs from the reference: the way through the memory is fine, the sums are not."""
    right = Network.load.__func__

    def load(cls, path):
        n = right(cls, path)
        if str(path) == "fashion":
            n.fc[3, 0] ^= 1
        return n

    simulate.setattr(Network, "load", classmethod(load))
    steps, first, _ = go()
    assert steps["port"] == "ok" and steps["engine"] == "failed" and first.startswith("fashion")


@needs_verilator
def test_a_chip_that_counts_wrong(simulate):
    """The tables of the counting network get one other weight on their way to the chip. The formula does not know that, so the step must fail."""
    from camnet import known

    right = known.counter

    def counter(*a, **k):
        net = right(*a, **k)
        net.pw[2][0, 0] ^= 1
        return net

    simulate.setattr(known, "counter", counter)
    steps, first, _ = go()
    assert steps["port"] == "ok" and steps["counts"] == "failed" and "the chip counts" in first and "neither a trained network" in first
    assert steps["tables"] == steps["modes"] == "ok"                       # here nothing else is wrong


@needs_verilator
def test_another_design_in_the_chip(simulate):
    import smartcam

    right = smartcam.open_board
    simulate.setattr(smartcam, "open_board", lambda *a, **k: right("overlay/smartcam_serial.bit"))
    steps, first, _ = go()
    assert steps["overlay"] == "failed" and "one multiplier" in first and steps["port"] == "not tried"


def test_what_the_words_say():
    want = np.random.default_rng(0).integers(0, 1 << 63, 100, np.uint64)
    assert "32 lines instead of 64" in smoke.describe(want, want & np.uint64(0xFFFFFFFF))
    assert "nobody has written" in smoke.describe(want, np.full(100, 0x5A5A5A5A5A5A5A5A, np.uint64))
    other = want.copy()
    other[7] ^= np.uint64(1 << 40)
    assert "1 of 100 words differ, in 1 of 64 bit positions, first at word 7" in smoke.describe(want, other)
