"""Yosys synthesis of the three accelerators and their blocks for the Zynq-7020 (synth_xilinx -family xc7).

    python syn/synth.py                # all, half an hour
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
          "cam_lane": "one requantiser", "cam_serial": "one multiplier", "cam_stream": "one circuit per layer, MNIST", "cam_stream_cifar10": "one circuit per layer, CIFAR-10", "cam_dma": "DMA", "cam_regs": "register port"}


def synth(name):
    OUT.mkdir(parents=True, exist_ok=True)
    top = name.replace("_cifar10", "")
    stat, files = OUT / f"{name}.txt", "*.v" + (" ../overlay/rtl/cam_dma.v ../overlay/rtl/cam_regs.v ../overlay/rtl/cam_pl.v" if top in ("cam_dma", "cam_regs") else "")
    if name != top:                                                    # the circuit of another network
        files = " ".join(p.name for p in sorted((ROOT / "rtl").glob("*.v")) if p.name != "cam_stream_net.v") + " nets/cifar10.v"
    merge = "opt_merge -share_all t:LUT*; opt_clean;" if top == "cam_stream" else ""             # as in overlay/build.sh
    script = f"read_verilog {files}; hierarchy -top {top}; synth_xilinx -family xc7 -top {top} -flatten -noiopad; {merge} tee -o {stat} stat"
    subprocess.run(["yosys", "-q", "-l", str(OUT / f"{name}.log"), "-p", script], cwd=ROOT / "rtl", check=True, capture_output=True, text=True)
    return primitives(stat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="three small blocks, no file")
    a = ap.parse_args()
    res = {"device": DEVICE, "blocks": {}}
    for top in ("cam_lane", "cam_chain", "cam_regs") if a.smoke else BLOCKS:
        t = time.time()
        res["blocks"][top] = r = dict(what=BLOCKS[top], **synth(top))
        print(f"{top:18s} {BLOCKS[top]:32s} {r['lut']:6,d} LUT {r['ff']:6,d} FF {r['dsp']:4d} DSP {r['bram36']:6.1f} RAMB36   {time.time() - t:4.0f} s", flush=True)
        assert all(r[k] <= v for k, v in DEVICE.items())
    if not a.smoke:
        (ROOT / "results" / "synthesis.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
