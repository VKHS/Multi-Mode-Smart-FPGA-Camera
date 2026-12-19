"""Does the comparison see an error? One bit is changed in the tables that go to the chip, the reference stays as it is.

    python sim/test_negative.py
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rtl import compare
from vectors import ROOT, random_network, random_pictures

from camnet.program import Program


def main():
    name = "w100_r32"
    net = random_network("mnist", seed=1, names=[name])
    x = random_pictures("mnist", 32, 1, 1)
    rows = []

    def check(text, changed):
        n, bad, _ = compare(net, Program([changed]), name, x)
        rows.append(dict(change=text, words=n, different=bad))
        print(f"{text:42s} {bad:6,d} of {n:,} words differ")

    check("nothing", net)
    for kind, layer, at, text in (("pw", 3, (17, 9), "lowest bit of one pointwise weight"), ("dw", 2, (5, 4), "lowest bit of one depthwise weight"), ("pw", 0, (3, 2), "lowest bit of a weight in the first layer")):
        n = copy.deepcopy(net)
        getattr(n, kind)[layer][at] ^= 1
        check(text, n)
    n = copy.deepcopy(net)
    row = list(n.own[name][1])
    row[3] = row[3].copy()
    row[3][7] ^= 1 << 9
    n.own[name][1] = tuple(row)
    check("bit 9 of one offset", n)
    (ROOT / "results" / "negative.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows[0]["different"] != 0 or any(r["different"] == 0 for r in rows[1:])


if __name__ == "__main__":
    sys.exit(main())
