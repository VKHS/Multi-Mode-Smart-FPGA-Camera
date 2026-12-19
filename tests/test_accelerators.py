"""Small random networks on every accelerator: each word has to be the one of the reference. The complete sweeps are in sim/."""
import shutil

import numpy as np
import pytest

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


def test_hls():
    from test_hls import compile_hls
    from test_rtl import compare
    from vectors import random_network, random_pictures

    net = random_network("cifar10", seed=5, names=["w25_r16"])
    assert compare(net, Program([net]), "w25_r16", random_pictures("cifar10", 16, 1, 7), compile_hls(True))[1] == 0


def test_a_wrong_bit_is_seen():
    from test_rtl import compare
    from vectors import random_network, random_pictures

    net = random_network("mnist", seed=6, names=["w25_r16"])
    program = Program([net])
    program.tables = program.tables.copy()
    program.tables[5] ^= np.uint64(1)                                     # one bit of one weight of the first layer, in the chip only
    assert compare(net, program, "w25_r16", random_pictures("mnist", 16, 1, 8))[1] > 0
