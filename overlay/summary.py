"""Numbers and cell positions of finished runs of overlay/build.sh, for the documents and the pictures of the chip.

    python overlay/summary.py multi=build/overlay/multi serial=build/overlay/serial --database prjxray-db

Writes results/overlay_build.json and results/overlay_cells_<design>.npz. The large blocks keep their borders in synthesis, so the name of
a cell, or of the wire that it drives, says to which part of the design it belongs. Cells without a name go with their neighbours.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARTS = dict(
    multi=[("DMA and registers", r"^u_pl\.(?!u_core)"), ("control", r"u_core\.u_control|u_core\.(?!u_)"), ("feature memory", r"u_core\.u_feature"), ("front end", r"u_core\.u_front"), ("back end", r"u_core\.u_back")],
    serial=[("DMA and registers", r"^u_pl\.(?!u_core)"), ("accelerator", r"u_core")],
    stream=[("DMA and registers", r"^u_pl\.(?!u_core)"), ("protocol", r"u_core\.(?!u_net)"), *[(f"layer {n + 1}", rf"u_(?:window|depth|point){n}\b") for n in range(6)], ("classes", r"u_classes|flattenu_cla")])
PARTS["stream_fashion"] = PARTS["stream"]
PARTS["stream_cifar10"] = [("DMA and registers", r"^u_pl\.(?!u_core)"), ("protocol", r"u_core\.(?!u_net)|u_pixels?\b"), *[(f"layer {n + 1}", rf"u_(?:window|depth|point){n}\b") for n in range(7)],
                           ("classes", r"u_classes|flattenu_cla")]
KINDS = {"SLICE_LUTX": 0, "SLICE_FFX": 1, "CARRY4": 2, "DSP48E1_DSP48E1": 3, "RAMB36E1_RAMB36E1": 4, "SELMUX2_1": 5, "RAMB18E1_RAMB18E1": 6}
LUTRAM = {"RAM32X1D": 2, "RAM64X1D": 2, "RAM128X1D": 4, "RAM32M": 4, "RAM64M": 4}


def cells(placed, parts):
    """Every placed cell as (column, row, kind, part)."""
    m = next(iter(json.loads(Path(placed).read_text())["modules"].values()))
    part_of = lambda name: None if name.startswith("$PACKER") else next((i for i, (_, r) in enumerate(parts) if re.search(r, name.replace("\\", ""))), None)
    net = {}
    for name, v in m["netnames"].items():
        if (p := part_of(name)) is not None:
            for b in v["bits"]:
                net.setdefault(b, p)
    out = []
    for name, c in m["cells"].items():
        if c["type"] not in KINDS or "NEXTPNR_BEL" not in c["attributes"]:
            continue
        x, y = map(int, re.match(r"X(\d+)Y(\d+)/", c["attributes"]["NEXTPNR_BEL"]).groups())
        bits = [b for v in c["connections"].values() for b in v if isinstance(b, int)]
        own = [b for p, v in c["connections"].items() if c["port_directions"].get(p) == "output" for b in v]
        part = part_of(name)
        if part is None:
            part = next((net[b] for b in own if b in net), None)
        out.append([x, y, KINDS[c["type"]], part, bits])
    for _ in range(8):                                          # the others belong to the part with which they share most of their wires
        votes = defaultdict(Counter)
        for c in out:
            if c[3] is not None:
                for b in c[4]:
                    votes[b][c[3]] += 1
        for c in out:
            if c[3] is None:
                v = Counter()
                for b in c[4]:
                    if 0 < sum(votes[b].values()) < 40:         # a wire that goes everywhere says nothing
                        v.update(votes[b])
                if v:
                    c[3] = v.most_common(1)[0][0]
    return np.array([[x, y, k, 0 if p is None else p] for x, y, k, p, _ in out], np.int16)


def chip(database):
    """Columns of the chip in the coordinates of the tile grid: (x, kind, first row, last row); kind 0 logic, 3 DSP, 4 memory, 9 processor."""
    root = Path(database)
    root = root if (root / "xc7z020").is_dir() else root / "zynq7"
    grid = json.loads((root / "xc7z020" / "tilegrid.json").read_text())
    col = defaultdict(list)
    for t in grid.values():
        k = 0 if t["type"].startswith("CLBL") else 3 if t["type"].startswith("DSP_") else 4 if re.match(r"BRAM_[LR]$", t["type"]) else 9 if t["type"].startswith("PSS") else None
        if k is not None:
            col[t["grid_x"], k].append(t["grid_y"])
    return np.array([(x, k, min(v), max(v)) for (x, k), v in sorted(col.items())], np.int16)


def primitives(stat):
    """Counts of the mapped netlist; the last table of the report is the one of the whole design."""
    text = Path(stat).read_text()
    text = text[text.rfind("design hierarchy"):] if "design hierarchy" in text else text
    c = Counter()
    for k, n in re.findall(r"^\s+([A-Z][A-Z0-9_]+)\s+(\d+)\s*$", text, re.M):
        c[k] += int(n)
    lut, mem = sum(n for k, n in c.items() if re.fullmatch(r"LUT[1-6]", k)), sum(LUTRAM.get(k, 0) * n for k, n in c.items())
    shift = c["SRL16E"] + c["SRLC32E"]
    return dict(lut=lut + mem + shift, lut_logic=lut, lut_memory=mem, lut_shift=shift, ff=sum(n for k, n in c.items() if k.startswith("FD")), carry4=c["CARRY4"], dsp=c["DSP48E1"],
                bram36=c["RAMB36E1"] + c["RAMB18E1"] / 2)


def summary(design, run, database):
    run = Path(run)
    log = (run / "pnr.log").read_text()
    use = {k: (int(u), int(n)) for k, u, n in re.findall(r"Info:\s+([A-Z0-9_]+):\s+(\d+)/\s*(\d+)\s+\d+%", log)}
    clocks = re.findall(r"Max frequency for clock '(\S+)': ([\d.]+) MHz", log)
    last = {n: float(f) for n, f in clocks}                     # the report after routing comes last
    c = cells(run / "placed.json", PARTS[design])
    d = dict(mhz=min(last.values()), **primitives(run / "stat.txt"), lut_places=use["SLICE_LUTX"], ff_of=use["SLICE_FFX"][1],
             wires=int(re.findall(r"iter=\d+ wires=(\d+) overused=0 ", log)[-1]), rounds=len(re.findall(r"iter=\d+ wires", log)),
             features=sum(1 for line in open(run / "top.fasm") if line.strip() and line[0] != "#"), seconds=int(m[1]) if (m := re.search(r"place and route: (\d+) s", log)) else None)
    count = lambda part, kind: int(((c[:, 3] == part) & (c[:, 2] == kind)).sum())
    d["parts"] = {n: dict(lut_places=count(i, 0), ff=count(i, 1), carry4=count(i, 2), dsp=count(i, 3), bram36=count(i, 4) + count(i, 6) / 2) for i, (n, _) in enumerate(PARTS[design])}
    np.savez_compressed(ROOT / "results" / f"overlay_cells_{design}.npz", cells=c, chip=chip(database), parts=[n for n, _ in PARTS[design]])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", metavar="design=folder")
    ap.add_argument("--database", required=True)
    a = ap.parse_args()
    out = ROOT / "results" / "overlay_build.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for r in a.runs:
        design, folder = r.split("=", 1)
        res[design] = summary(design, folder, a.database)
        print(design, json.dumps(res[design], indent=1))
    out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
