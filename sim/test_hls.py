"""The HLS C++ engine (hls/smart_cam.cpp) in C simulation against the NumPy reference: the same programs and words as sim/test_rtl.py.

    python sim/test_hls.py                     # random networks of all tasks, native numbers and numbers that check their width
    python sim/test_hls.py --keep build/hls.bin      # writes the words of one picture per task for Vitis HLS (hls/run_hls.tcl)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtl
from test_rtl import ODD, compare
from vectors import ROOT, random_network, random_pictures

from camnet.nets import tagged
from camnet.program import Program


def compile_hls(checked=False):
    out = ROOT / "build" / "hls_checked" if checked else ROOT / "build" / "hls_native"
    files = [ROOT / "hls" / f for f in ("smart_cam.cpp", "tb_smart_cam.cpp")]
    newest = max(p.stat().st_mtime for p in (ROOT / "hls").rglob("*.*"))
    if not out.exists() or out.stat().st_mtime < newest:
        out.parent.mkdir(exist_ok=True)
        r = subprocess.run(["g++", "-O2", "-std=c++14", "-Wall", "-Wno-unknown-pragmas", "-Wno-unused-label", "-I", str(ROOT / "hls"), "-I", str(ROOT / "hls" / "csim"), *(["-DCHECK_WIDTHS"] if checked else []),
                            *map(str, files), "-o", str(out)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[:3000])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep", help="only write the test words to this file")
    ap.add_argument("--tasks", nargs="+", default=tagged("real"))
    a = ap.parse_args()
    if a.keep:
        stream = []
        for task in a.tasks:
            net = random_network(task, seed=8, names=["w25_r32"])
            p = Program([net], {task: ["w25_r32"]})
            stream += [p.tables, p.frame(task, "w25_r32", random_pictures(task, 32, 1, 3)[0])]
        Path(a.keep).parent.mkdir(exist_ok=True)
        np.concatenate(stream + [np.array([len(a.tasks)], np.uint64)]).tofile(a.keep)
        print(a.keep)
        return 0
    native, checked = compile_hls(), compile_hls(True)
    rows, total, wrong = [], 0, 0
    for task in a.tasks:
        nets = [(bits, random_network(task, seed=bits, bits=bits)) for bits in (8, 4)]
        nets += [(8, random_network(task, seed=size, names=[f"w50_r{size}"], sizes=(size,))) for size in ODD[task]]          # maps with an odd number of columns
        for bits, net in nets:
            for name, p in net.profiles.items():
                small = p.macs < 2e6
                prog, x = Program([net], {task: [name]}), random_pictures(task, p.size, 1, 3)
                n, bad, _ = compare(net, prog, name, x, native)
                if small:
                    m, worse, _ = compare(net, prog, name, x, checked)
                    n, bad = n + m, bad + worse
                # loop iterations of one picture: the difference of two runs, so that the tables do not count
                once = rtl.run(np.concatenate([prog.tables, prog.frame(task, name, x[0])]), 1, native)[1]
                twice = rtl.run(np.concatenate([prog.tables, prog.frame(task, name, x[0]), prog.frame(task, name, x[0])]), 2, native)[1]
                total, wrong = total + n, wrong + bad
                rows.append(dict(task=task, profile=name, bits=bits, words=n, different=bad, iterations=twice - once, checked=small))
                print(f"{task:13s} {name:9s} {bits} bits {n:8,d} words, {bad} differ, {twice - once:9,d} loop iterations per picture" + (", widths checked" if small else ""), flush=True)
    print(f"{total:,} words compared, {wrong} differ")
    (ROOT / "results" / "hls.json").write_text(json.dumps(rows, indent=1) + "\n")
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
