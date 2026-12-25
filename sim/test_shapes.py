"""Networks that nobody has designed: is a network really nothing but a list of commands?

    python sim/test_shapes.py                    # 400 random architectures, two minutes
    python sim/test_shapes.py --networks 20 --seed 7

Number of layers, channels, strides, input size, grey or colour, classes, eight or four bits per layer: everything is drawn at random within the limits of
the memories. Every word of every map is compared with the reference, and the clocks with camnet/clocks.py, which must predict them to the last one.
"""
import argparse
import json
import sys
import time

import numpy as np

import rtl
from test_rtl import compare
from vectors import ROOT, random_network, random_pictures

from camnet.clocks import Engine, frame_clocks
from camnet.nets import NETS, TASKS
from camnet.program import Program


def draw(rng):
    """One architecture that fits the chip, and why others before it did not: (layers, colours, classes, size, bits, network, program), reasons."""
    reasons = []
    while True:
        n = int(rng.integers(1, 11))
        channels = [int(8 * np.floor(2 ** rng.uniform(0, 5.04))) for _ in range(n)]                          # 8 to 256, small ones as often as large ones
        layers = list(zip(channels, map(int, rng.choice([1, 2], n, p=[0.65, 0.35]))))
        colours, classes, size = int(rng.choice([1, 3])), int(np.floor(2 ** rng.uniform(0, 7.65))), 4 * int(rng.integers(1, 25))
        bits = [int(b) for b in rng.choice([8, 4], n)]
        NETS["drawn"], TASKS["drawn"] = layers, dict(net="drawn", colours=colours, classes=classes, sizes=(size,))
        name = f"w100_r{size}"
        try:
            net = random_network("drawn", int(rng.integers(1 << 31)), bits, [name])
            if net.profiles[name].macs > 12e6:
                raise ValueError("too much arithmetic for a quick test")
            return dict(layers=layers, colours=colours, classes=classes, size=size, bits=bits), net, Program([net]), name, reasons
        except (ValueError, AssertionError) as e:
            reasons.append("the weights do not fit" if "weights" in str(e) else "the maps do not fit" if "maps" in str(e) else "the constants do not fit" if "constants" in str(e)
                           else "too much arithmetic" if "arithmetic" in str(e) else "a sum of the classes could overflow")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--networks", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    exe, rng, t = rtl.compile_core(), np.random.default_rng(a.seed), time.time()
    rows, words, wrong, refused = [], 0, 0, {}
    for k in range(a.networks):
        shape, net, prog, name, reasons = draw(rng)
        for r in reasons:
            refused[r] = refused.get(r, 0) + 1
        x = random_pictures("drawn", shape["size"], 1, k)
        n, bad, clocks = compare(net, prog, name, x, exe)
        model = frame_clocks(net.profiles[name], Engine())[0]
        late = clocks[0] - model
        words, wrong = words + n, wrong + bad + (late != 0)
        rows.append(dict(**shape, words=n, different=bad, clocks=clocks[0], predicted=model, macs=net.profiles[name].macs))
        if (bad or late) and wrong <= 10:                                     # the first ones are enough to start looking
            print(f"network {k}: {shape}: {bad} of {n} words differ, {clocks[0]} clocks, predicted {model}", flush=True)
    top = lambda key: max(key(r) for r in rows)
    print(f"{a.networks} networks of 1 to {top(lambda r: len(r['layers']))} layers, inputs of {min(r['size'] for r in rows)} to {top(lambda r: r['size'])} pixels, 1 to {top(lambda r: r['classes'])} classes: "
          f"{words:,} words compared, {wrong} problems, {time.time() - t:.0f} s")
    print("drawn and refused before they reached the chip: " + ", ".join(f"{v} x {k}" for k, v in sorted(refused.items(), key=lambda i: -i[1])))
    if a.networks >= 400:
        (ROOT / "results" / "rtl_shapes.json").write_text(json.dumps(dict(networks=rows, refused=refused), indent=None, separators=(",", ":")) + "\n")
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
