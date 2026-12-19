"""Yosys synthesis of the three accelerators and their blocks for the Zynq-7020 (synth_xilinx -family xc7).

    python syn/synth.py                # all, a quarter of an hour
    python syn/synth.py --smoke        # three small blocks

Counts are of mapped primitives: look-up tables of logic, of distributed memory and of shift registers, flip-flops, carry chains, DSP48E1,
block memories in units of 36 kbit. Writes results/synthesis.json.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "overlay"))
from summary import primitives

OUT = ROOT / "build" / "syn"
DEVICE = dict(lut=53200, ff=106400, dsp=220, bram36=140)               # XC7Z020
BLOCKS = {"cam_core": "multi-mode engine", "cam_control": "control", "cam_front": "front end", "cam_back": "back end", "cam_feature": "feature memory", "cam_chain": "one chain of eight slices",
          "cam_lane": "one requantiser", "cam_serial": "one multiplier", "cam_stream": "one circuit per layer", "cam_dma": "DMA", "cam_regs": "register port"}


def synth(top):
    OUT.mkdir(parents=True, exist_ok=True)
    stat, files = OUT / f"{top}.txt", "*.v" + (" ../overlay/rtl/cam_dma.v ../overlay/rtl/cam_regs.v ../overlay/rtl/cam_pl.v" if top in ("cam_dma", "cam_regs") else "")
    script = f"read_verilog {files}; hierarchy -top {top}; synth_xilinx -family xc7 -top {top} -flatten -noiopad; tee -o {stat} stat"
    subprocess.run(["yosys", "-q", "-l", str(OUT / f"{top}.log"), "-p", script], cwd=ROOT / "rtl", check=True, capture_output=True, text=True)
    return primitives(stat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="three small blocks, no file")
    a = ap.parse_args()
    res = {"device": DEVICE, "blocks": {}}
    for top in ("cam_lane", "cam_chain", "cam_regs") if a.smoke else BLOCKS:
        t = time.time()
        res["blocks"][top] = r = dict(what=BLOCKS[top], **synth(top))
        print(f"{top:12s} {BLOCKS[top]:26s} {r['lut']:6,d} LUT {r['ff']:6,d} FF {r['dsp']:4d} DSP {r['bram36']:6.1f} RAMB36   {time.time() - t:4.0f} s", flush=True)
        assert all(r[k] <= v for k, v in DEVICE.items())
    if not a.smoke:
        (ROOT / "results" / "synthesis.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
