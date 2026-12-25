"""The class for the real board, `Board` in pynq/smartcam.py, through PYNQ's own Python code. sim/pynq_device.py replaces only the lowest layer of the package:
the FPGA manager, /dev/mem and XRT. Runs where pynq is installed: pip install pynq==2.7.0 (Python 3.8), 3.0.1 or 3.1.2 (Python 3.10) and "pycparser<3"."""
import shutil

import numpy as np
import pytest

from camnet.integers import run

pynq_device = pytest.importorskip("pynq_device")
pytestmark = pytest.mark.skipif(not shutil.which("verilator") or not pynq_device.available(), reason="needs Verilator and the pynq package")


@pytest.fixture(scope="module")
def chip():
    return pynq_device.plug()


@pytest.fixture(scope="module")
def cam(chip):
    from smartcam import Board, SmartCamera
    from vectors import random_network

    board = Board("overlay/smartcam.bit")                                # PYNQ reads the .bit and the .hwh, sets the clock and configures the "chip"
    return SmartCamera(board, nets={"mnist": random_network("mnist", seed=1), "fashion": random_network("fashion", seed=2)})


def pictures(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 32, 32, 1), np.uint8)


def test_the_hwh_says_what_pynq_needs(cam, chip):
    import pynq

    overlay = cam.logic.board.overlay
    assert overlay.is_loaded() and overlay.ip_dict["dma"]["phys_addr"] == 0x40400000
    assert cam.logic.mhz == pytest.approx(100, abs=0.01)
    assert isinstance(cam.logic.mmio, pynq.MMIO)
    assert chip.port == {0x00: 0, 0x14: 0}                               # the data port had 32 bits after booting; the driver has changed that


def test_sums(cam):
    for k, x in enumerate(pictures(8)):
        task, mode = ("mnist", "fashion")[k % 2], ("eco", "accurate", "fast", "balanced")[k // 2]
        x = cam.select(task, mode).prepare(x)
        assert (cam.logic.run(task, cam.profile, x)[0] == run(cam.nets[task], cam.profile, x[None])[0]).all()
    assert cam.logic.errors == 0 and chip_errors(cam) == 0


def chip_errors(cam):
    return pynq_device.plug().chip.counters()["errors"]


def test_hours_of_operation(cam, chip):
    """PYNQ 2.7 gives no contiguous memory back. The camera takes what it needs once."""
    x = pictures(15, 1)
    cam.select("mnist", "eco").many(x)
    before = chip.used
    for _ in range(50):
        cam.many(x), cam(x[0])
    assert chip.used == before


def test_a_damaged_word_and_another_overlay(cam, chip):
    from smartcam import Accelerator, Board

    x = cam.select("mnist", "fast").prepare(pictures(1, 2)[0])
    chip.chip.set("bad_read", 7)
    assert (cam.logic.run("mnist", cam.profile, x)[0] == run(cam.nets["mnist"], cam.profile, x[None])[0]).all() and cam.logic.errors == 1
    other = Accelerator(Board("overlay/smartcam_serial.bit"))
    assert other.kind == "one multiplier"
    words = np.random.default_rng(3).integers(0, 1 << 63, 512, np.uint64)
    assert (other.echo(words) == words).all()


def test_the_clock_can_be_changed(chip):
    from smartcam import Board

    assert Board("overlay/smartcam.bit", mhz=125).mhz == pytest.approx(125)
