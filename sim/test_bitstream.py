"""The bits themselves: a bitstream is read back into gates and wires, and the board program runs on them.

    python sim/test_bitstream.py overlay/smartcam.bit --database prjxray-db
    python sim/test_bitstream.py overlay/smartcam_stream.bit --database prjxray-db

overlay/readback.py turns configuration bits into a netlist of look-up tables, flip-flops, memories and DSP slices without looking at any file of
synthesis or placement. The same test bench, driver and pictures as in sim/test_overlay.py follow: every sum of every mode, and the clocks, have to be
those of the Verilog. Needs the database of Project X-Ray (git clone https://github.com/openXC7/prjxray-db) and about 4 GB of memory.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "pynq"), str(ROOT), str(ROOT / "overlay")]
from board import Board, compile_overlay
from camnet.clocks import frame_clocks, serial_clocks
from camnet.integers import WEIGHTS, Network
from readback import LEDS, readback
from smartcam import SmartCamera
from test_overlay import exercise


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bit", type=Path)
    ap.add_argument("--database", required=True)
    ap.add_argument("--pictures", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    name, t = a.bit.stem, time.time()
    net = ROOT / "build" / f"readback_{name}.v"
    net.parent.mkdir(exist_ok=True)
    info = readback(a.bit, a.database, net, LEDS)
    print(f"{a.bit.name}: {info['switches']:,} switches, cells {info['cells']}, {info['bits_without_meaning']} bits without a meaning, {time.time() - t:.0f} s", flush=True)
    t = time.time()
    exe = compile_overlay([net, ROOT / "tb" / "readback_cells.v"], f"readback_{name}")
    print(f"compiled in {time.time() - t:.0f} s", flush=True)
    board = Board(exe=exe)
    kind = board.read(0x60) & 255
    task = next((t for t in ("fashion", "cifar10") if t in name), "mnist")
    nets = {task: Network.load(f"{task}_stream")} if kind == 3 else None
    tasks = ["mnist"] if kind == 1 else [k for k in ("mnist", "fashion", "cifar10") if (WEIGHTS / f"{k}.npz").exists()]
    cam = SmartCamera(board, tasks=tasks, nets=nets)
    rows = exercise(cam, a.pictures if kind != 1 else 1, a.batch if kind != 1 else 1)
    c = board.counters()
    bad = info["bits_without_meaning"] + c["errors"] + sum(r["different"] for r in rows)
    if kind != 3:                                                      # the clocks of the gates are those of the model, that is, of the Verilog
        model = serial_clocks if kind == 1 else lambda p: frame_clocks(p)[0]
        bad += sum(r["clocks"] != model(cam.nets[r["task"]].profiles[r["profile"]]) + cam.logic.program.extra_clocks(r["task"], r["profile"]) for r in rows)
    for r in rows:
        print(f"    {r['task']:8s} {r['mode']:9s} {r['sums']:4d} sums, {r['different']} differ, {r['clocks']:9,d} clocks   {r['answer']}")
    print(f"{cam.logic.kind}: {sum(r['sums'] for r in rows):,} sums, {bad} errors, {c['clocks']:,} clocks, {time.time() - t:.0f} s")
    file = ROOT / "results" / "bitstream.json"
    old = json.loads(file.read_text()) if file.exists() else {}
    c["violations"] = c.pop("errors")
    entry = dict(kind=cam.logic.kind, errors=int(bad), rows=rows, **info, **c)
    file.write_text(json.dumps({**old, name: entry}, indent=1) + "\n")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
