"""The board program on the simulated board: pynq/smartcam.py drives the Verilog of an overlay through registers and DRAM, as on the PYNQ-Z2.

    python sim/test_overlay.py                  # the multi-mode engine, the engine with one multiplier, the design with one circuit per layer
    python sim/test_overlay.py --core multi --pictures 20
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "pynq"), str(ROOT)]
from board import Board, compile_overlay
from camnet import data
from camnet.integers import WEIGHTS, Network, run
from smartcam import SmartCamera

# name -> macro, weights (one entry per task), bus options
CORES = {"multi": ([], None), "serial": (["-DSERIAL"], {"mnist": "mnist"}), "stream": (["-DSTREAM"], {"mnist": "mnist_stream"})}


def exercise(cam, pictures, batch):
    """Every task and mode, picture by picture and as a batch. Returns rows with the number of sums that differ from the reference."""
    rows = []
    for task, net in cam.nets.items():
        d = data.load(task, "test")
        for mode, name in cam.modes[task].items():
            cam.select(task, mode)
            x = data.resize(d.x_test[:max(pictures, batch)], cam.size)
            want, bad = run(net, name, x), 0
            for i in range(pictures):
                sums, best = cam.logic.run(task, name, x[i])
                bad += int((sums != want[i]).sum()) + (best != want[i].argmax())
            single = cam.logic.clocks
            got = cam.logic.run_batch(task, name, x[:batch])
            bad += int((got != want[:batch]).sum())
            rows.append(dict(task=task, mode=mode, profile=name, sums=(pictures + batch) * want.shape[1], different=int(bad), clocks=single, clocks_in_batch=cam.logic.clocks / batch,
                             answer=repr(cam(d.x_test[0])), label=int(d.y_test[0])))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--core", nargs="+", default=list(CORES), choices=list(CORES))
    ap.add_argument("--pictures", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    out, wrong = {}, 0
    for core in a.core:
        defines, nets = CORES[core]
        exe = compile_overlay(name=f"overlay_{core}", defines=defines)
        for bus, options in (("quiet bus", {}), ("slow bus", dict(latency=90, duty=0.4, seed=3))):
            t = time.time()
            board = Board(exe=exe, **options)
            tasks = [k for k in ("mnist", "fashion", "cifar10") if (WEIGHTS / f"{k}.npz").exists()]
            cam = SmartCamera(board, tasks=tasks, nets=nets and {k: Network.load(v) for k, v in nets.items()})
            rows = exercise(cam, a.pictures if core != "serial" else 1, a.batch if core != "serial" else 1)
            c = board.counters()
            assert board.close() == 0
            bad = sum(r["different"] for r in rows) + c["errors"]
            wrong += bad
            out[f"{core}, {bus}"] = dict(kind=cam.logic.kind, tables=cam.logic.load_clocks, rows=rows, **c)
            print(f"{core}, {bus}: {cam.logic.kind}, {len(rows)} modes, {sum(r['sums'] for r in rows):,} sums, {bad} errors, {c['clocks']:,} clocks, {time.time() - t:.0f} s", flush=True)
            for r in rows:
                print(f"    {r['task']:8s} {r['mode']:9s} {r['profile']:9s} {r['clocks']:9,d} clocks alone, {r['clocks_in_batch']:11,.0f} in a batch   {r['answer']}", flush=True)
    file = ROOT / "results" / "overlay.json"
    old = json.loads(file.read_text()) if file.exists() else {}
    file.write_text(json.dumps({**old, **out}, indent=1) + "\n")
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
