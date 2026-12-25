"""Collects what Vitis HLS and Vivado have reported (scripts/amd.sh) into results/amd/: the original reports, and one table of all designs.

    python3 scripts/amd_reports.py
"""
import json
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def synthesis(path):
    """csynth.xml of Vitis HLS -> numbers: resources, estimated clock period, clocks from the start of one call to the start of the next."""
    r = ET.parse(path).getroot()
    text = lambda at: (r.findtext(at) or "").strip()
    used = {e.tag.replace("DSP48E", "DSP"): int(e.text) for e in r.find("AreaEstimates/Resources")}
    number = lambda t: int(t) if t.isdigit() else t                                 # "undef": the number of iterations depends on the commands
    return dict(tool="Vitis HLS " + text("ReportVersion/Version"), lut=used.get("LUT"), ff=used.get("FF"), dsp=used.get("DSP"), bram36=used.get("BRAM_18K", 0) / 2,
                period_wanted=float(text("UserAssignments/TargetClockPeriod")), period=float(text("PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod")),
                interval=[number(text(f"PerformanceEstimates/SummaryOfOverallLatency/Interval-{k}")) for k in ("min", "max")])


def implementation(folder):
    """utilisation.rpt and timing.rpt of Vivado -> numbers of the whole overlay."""
    use, time = (folder / "utilisation.rpt").read_text(), (folder / "timing.rpt").read_text()
    head = next(l for l in use.splitlines() if l.startswith("| Instance"))
    row = next(l for l in use.splitlines() if l.startswith("| system_wrapper"))
    v = dict(zip((x.strip() for x in head.split("|")[1:-1]), (x.strip() for x in row.split("|")[1:-1])))
    slack = re.search(r"WNS\(ns\).*?\n[\s-]*\n\s*(-?[\d.]+)", time, re.S)
    clock = re.search(r"clk_fpga_0\s+\{[^}]*\}\s+([\d.]+)", time)
    period = float(clock[1]) if clock else 10.0
    tool = re.search(r"Tool Version : Vivado v\.([\d.]+)", use)
    return dict(tool="Vivado " + (tool[1] if tool else "?"), lut=int(v["Total LUTs"]), ff=int(v["FFs"]), dsp=int(v["DSP Blocks"]), bram36=int(v["RAMB36"]) + int(v["RAMB18"]) / 2,
                slack=float(slack[1]), period_wanted=period, period=round(period - float(slack[1]), 3))


def main():
    out, rows = ROOT / "results" / "amd", {}
    for x in sorted((ROOT / "build" / "hls").glob("*/pynq_z2/syn/report/*_cam_csynth.xml")):
        design = x.parents[3].name                                                 # smart, serial, stream, stream_fashion, stream_cifar10
        rows[f"{design}, C++ after synthesis"] = synthesis(x)
        out.mkdir(parents=True, exist_ok=True)
        for f in (x, x.with_suffix(".rpt")):
            if f.exists():
                shutil.copy(f, out / f"{design}_csynth{f.suffix}")
    for x in sorted((ROOT / "build" / "vivado").glob("*/timing.rpt")):
        rows[f"{x.parent.name}, overlay after routing"] = implementation(x.parent)
        out.mkdir(parents=True, exist_ok=True)
        for f in ("timing.rpt", "utilisation.rpt"):
            shutil.copy(x.parent / f, out / f"{x.parent.name}_{f}")
    if not rows:
        print("no reports yet: scripts/amd.sh makes them, on a PC with Vitis HLS and Vivado")
        return 1
    (out / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("| design | look-up tables | flip-flops | DSP slices | block memories | possible clock | tool |\n|---|---:|---:|---:|---:|---:|---|")
    for name, r in rows.items():
        print(f"| {name} | {r['lut']:,} | {r['ff']:,} | {r['dsp']} | {r['bram36']:g} | {1000 / r['period']:.0f} MHz | {r['tool']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
