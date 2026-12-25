"""Small random networks on every accelerator: each word has to be the one of the reference. The complete sweeps are in sim/."""
import shutil
import subprocess

import numpy as np
import pytest
from conftest import ROOT

from camnet.clocks import frame_clocks, serial_clocks
from camnet.program import Program

pytestmark = pytest.mark.skipif(not shutil.which("verilator"), reason="needs Verilator")


@pytest.mark.parametrize("task,name,bits", [("mnist", "w25_r16", 8), ("fashion", "w75_r16", 4), ("cifar10", "w25_r16", 8), ("tinyimagenet", "w25_r32", 4)])
def test_engine(task, name, bits):
    from test_rtl import compare
    from vectors import random_network, random_pictures

    net = random_network(task, seed=bits, bits=bits, names=[name])
    p = net.profiles[name]
    words, bad, clocks = compare(net, Program([net]), name, random_pictures(task, p.size, 1, 3))
    assert bad == 0 and words > 500
    assert clocks[0] == frame_clocks(p)[0]                                # the model counts as the Verilog does


def test_interrupted_streams():
    from test_rtl import compare
    from vectors import random_network, random_pictures

    net = random_network("mnist", seed=2, names=["w50_r16"])
    assert compare(net, Program([net]), "w50_r16", random_pictures("mnist", 16, 2, 4), gap=0.5, block=0.5)[1] == 0


def test_one_multiplier():
    import rtl
    from test_rtl import compare
    from vectors import random_network, random_pictures

    exe = rtl.compile_core(name="serial", top="cam_serial")
    net = random_network("mnist", seed=3, names=["w25_r12"], sizes=(12,))
    words, bad, clocks = compare(net, Program([net]), "w25_r12", random_pictures("mnist", 12, 1, 5), exe)
    assert bad == 0 and clocks[0] == serial_clocks(net.profiles["w25_r12"])


def test_one_circuit_per_layer():
    from test_stream import circuit, compare, random_net
    from vectors import random_pictures

    net = random_net("mnist", 0.25, 16, 4)
    sums, bad, pace, alone = compare(net, circuit(net, "stream_test", 600), random_pictures("mnist", 16, 5, 6))
    assert bad == 0 and pace < alone                                      # several pictures are under way at the same time


@pytest.mark.parametrize("numbers", ["native", "checked"])
@pytest.mark.parametrize("design,task,name", [("smart", "cifar10", "w25_r16"), ("serial", "mnist", "w25_r16")])
def test_hls(design, task, name, numbers):
    from hls import compile_hls
    from test_rtl import compare
    from vectors import random_network, random_pictures

    net = random_network(task, seed=5, names=[name])
    assert compare(net, Program([net]), name, random_pictures(task, 16, 1, 7), compile_hls(design, numbers))[1] == 0


@pytest.mark.parametrize("task,clocks", [("mnist", 600), ("cifar10", 1024)])
def test_hls_one_circuit_per_layer(task, clocks):
    from hls import compile_hls
    from test_stream import compare, random_net
    from vectors import random_pictures

    net = random_net(task, 0.25, 16, 4)
    sums, bad, *_ = compare(net, compile_hls("stream", "checked", net, clocks, f"stream_test_{task}"), random_pictures(task, 16, 3, 6))
    assert bad == 0 and sums == 40


def test_driver_with_an_accelerator_in_cpp():
    """The overlay as it is, with the C++ of hls/ in the place of the Verilog engine: the program of the board does not notice."""
    from board import Board
    from smartcam import SmartCamera

    from camnet.integers import run

    cam, stored = SmartCamera(Board("overlay/vivado/smartcam_hls.bit"), tasks=("mnist",)), np.load(ROOT / "pynq" / "smoke.npz")
    x = stored["mnist/pictures"]
    for mode in cam.modes["mnist"]:
        cam.select("mnist", mode)
        small = np.stack([cam.prepare(p) for p in x])
        assert (cam.logic.run_batch("mnist", cam.profile, small) == run(cam.nets["mnist"], cam.profile, small)).all()
    assert cam.logic.errors == 0 and "with both transfers" in repr(cam(x[3]))              # C++ counts no clocks


def test_a_wrong_bit_is_seen():
    from test_rtl import compare
    from vectors import random_network, random_pictures

    net = random_network("mnist", seed=6, names=["w25_r16"])
    program = Program([net])
    program.tables = program.tables.copy()
    program.tables[5] ^= np.uint64(1)                                     # one bit of one weight of the first layer, in the chip only
    assert compare(net, program, "w25_r16", random_pictures("mnist", 16, 1, 8))[1] > 0


@pytest.mark.parametrize("compiler", ["g++", "clang++"])
def test_the_words_for_vitis_hls(tmp_path, compiler):
    """hls/run_hls.tcl gives each of its five designs a file of words and the right answers. The same with a normal compiler, and with the same switches.
    Clang is the compiler inside Vitis HLS; it also gets AMD's number types, if they have been fetched, and no warning may come."""
    from hls import AMD_FILES
    from test_hls import keep

    if not shutil.which(compiler):
        pytest.skip(f"no {compiler}")
    amd = ROOT / "build" / "amd_types"
    strict = ["-w"] if compiler == "g++" else ["-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-Wno-unused-label"]
    if compiler == "clang++" and all((amd / f).exists() for f in AMD_FILES):
        strict += ["-DVITIS", "-isystem", str(amd)]
    keep(tmp_path)
    for design in ("smart", "serial", "stream", "stream_fashion", "stream_cifar10"):
        kind, _, network = design.partition("_")
        switches = [f"-DTOP={kind}_cam", *([f"-DNET_{network.upper()}"] if network else [])]
        subprocess.run([compiler, "-O1", "-std=c++14", *strict, *switches, f"-I{ROOT}/hls", f"-I{ROOT}/hls/csim", f"{ROOT}/hls/{kind}_cam.cpp", f"{ROOT}/hls/tb_cam.cpp", "-o", tmp_path / design], check=True)
        r = subprocess.run([tmp_path / design, f"{design}.bin", f"{design}.out", f"{design}.expected"], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == 0 and "all as expected" in r.stdout, design
