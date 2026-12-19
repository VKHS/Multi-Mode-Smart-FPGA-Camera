"""What would a change of mode cost if every mode had its own circuit? The FPGA can be configured again while the processor runs.

    python experiments/reconfiguration.py

Takes the two bitstreams with one circuit per layer (digits and clothes, made by the same tools for the same region of the chip), counts the frames in
which they differ, and compares the time to write them with the time to load the tables of the multi-mode engine. A frame of a 7-series device has 101
words of 32 bits and is the smallest thing that can be written. The port takes 400 MB/s; 145 MB/s is what the usual driver was measured to reach
(docs/references.md, 20).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "overlay")]
from bitstream import REG, WORDS, packets, read_bit
from camnet.clocks import frame_clocks
from camnet.integers import WEIGHTS, Network
from camnet.program import Program

BEST, DRIVER = 400e6, 145e6


def frames(path):
    words = read_bit(path)[1]
    at, n = next((at, n) for reg, at, n in packets(words) if reg == REG["FDRI"] and n > WORDS)
    return words[at:at + n].reshape(-1, WORDS), 4 * len(words)


def main():
    (a, size), (b, _) = (frames(ROOT / "overlay" / f"smartcam_stream{s}.bit") for s in ("", "_fashion"))
    skip = np.arange(WORDS) != 50                                       # word 50 holds the check sum of the frame
    changed = (a[:, skip] != b[:, skip]).any(1)
    runs = int(changed[0]) + int((changed[1:] & ~changed[:-1]).sum())
    # every run of frames needs its address and an empty frame behind it, the whole needs a short head and tail
    partial = 4 * (int(changed.sum()) * WORDS + runs * (WORDS + 4) + 100)
    tasks = [t for t in ("mnist", "fashion", "cifar10") if (WEIGHTS / f"{t}.npz").exists()]
    program = Program([Network.load(t) for t in tasks])
    stream = json.loads((ROOT / "results" / "rtl_stream_trained.json").read_text())[0]["clocks_per_picture"]
    engine = frame_clocks(Network.load("mnist").profiles["w25_r32"])[0]
    out = dict(full_bytes=size, frames=int(len(a)), frames_changed=int(changed.sum()), runs=runs, partial_bytes=partial,
               full_ms_best=1e3 * size / BEST, full_ms_driver=1e3 * size / DRIVER, partial_ms_best=1e3 * partial / BEST, partial_ms_driver=1e3 * partial / DRIVER,
               tables_words=len(program.tables), tables_clocks=len(program.tables), tasks=tasks, saved_per_picture_us=(engine - stream) / 100,
               pictures_until_it_pays=1e3 * 1e3 * size / DRIVER / ((engine - stream) / 100))
    (ROOT / "results" / "reconfiguration.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
