"""The scripts for Vitis HLS and Vivado, tried with a stand-in for the tools (stand_in.tcl): every file that they name exists, every step is reached."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
needs_tcl = pytest.mark.skipif(not shutil.which("tclsh"), reason="needs tclsh")


@pytest.fixture
def copy(tmp_path):
    """The scripts write next to the sources, so they get a copy."""
    for d in ("hls", "rtl", "vivado"):
        shutil.copytree(ROOT / d, tmp_path / d)
    return tmp_path


def calls(folder, script, *arguments, **environment):
    log = folder / "calls.txt"
    r = subprocess.run(["tclsh", str(ROOT / "tests" / "stand_in.tcl"), str(folder / script), str(log), *arguments], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", **environment})
    assert r.returncode == 0, r.stderr
    return log.read_text()


@needs_tcl
@pytest.mark.parametrize("design,top,network", [("smart", "smart_cam", None), ("serial", "serial_cam", None), ("stream", "stream_cam", "stream_net.h"),
                                                ("stream_fashion", "stream_cam", "nets/fashion.h"), ("stream_cifar10", "stream_cam", "nets/cifar10.h")])
def test_script_for_vitis_hls(copy, design, top, network):
    text = calls(copy, "hls/run_hls.tcl", DESIGN=design)
    assert f"set_top {top}\n" in text and f"-DTOP={top}" in text and "csynth_design" in text and "export_design" in text and "cosim_design" not in text
    files = [Path(f) for f in re.findall(r"add_files (?:-tb )?(\S+)", text)]
    assert [f.name for f in files] == [f"{top}.cpp", "tb_cam.cpp"] and all(f.exists() for f in files)
    macro = "-DNET_" + design.split("_")[1].upper() if "_" in design else None
    assert ("-DNET_" in text) == (macro is not None) and (macro or "") in text and (macro or "")[2:] in files[0].read_text()
    ports = rf"void {top}\(hls::stream<axis_t> &s_axis, hls::stream<axis_t> &m_axis\) \{{"                                        # vivado/build.tcl connects these names
    assert re.search(ports, (copy / "hls" / (network or f"{top}.cpp")).read_text())


@needs_tcl
def test_script_for_all_designs(copy):
    text = calls(copy, "hls/run_hls.tcl", COSIM="1", MHZ="125")
    assert text.count("cosim_design") == text.count("export_design") == 5 and "create_clock -period 8.0" in text


@needs_tcl
@pytest.mark.parametrize("design,name", [("multi", "smartcam"), ("serial", "smartcam_serial"), ("stream", "smartcam_stream"), ("stream_fashion", "smartcam_stream_fashion"),
                                         ("stream_cifar10", "smartcam_stream_cifar10"), ("hls_smart", "smartcam_hls"), ("hls_stream", "smartcam_stream_hls"),
                                         ("hls_stream_cifar10", "smartcam_stream_cifar10_hls")])
def test_script_for_vivado(copy, design, name):
    text = calls(copy, "vivado/build.tcl", design, "100")
    assert (copy / "overlay" / "vivado" / f"{name}.bit").exists() and (copy / "overlay" / "vivado" / f"{name}.hwh").exists()
    sources = [Path(f) for f in re.findall(r"[^\s{}]+\.v\b", "\n".join(l for l in text.splitlines() if l.startswith("add_files")))]
    if design.startswith("hls"):
        assert not sources and f"smartcam:hls:{design.split('_')[1]}_cam:1.0" in text and f"build/hls/{design[4:]}/pynq_z2/impl/ip" in text and "camera/ap_clk" in text and "camera/ap_rst_n" in text
    else:
        modules = [m for f in sources for m in re.findall(r"^module (\w+)", f.read_text(), re.M)]
        assert len(modules) == len(set(modules)) and {"cam_axis", "cam_core", "cam_serial", "cam_stream", "cam_stream_net"} <= set(modules)
        kind = {"serial": 1, "multi": 2}.get(design, 3)
        assert f"CONFIG.KIND {kind} " in text
    assert "camera/s_axis" in text and "camera/m_axis" in text
    assert ":ilconcat:" in text and "xlconcat" not in text


@needs_tcl
def test_script_for_an_older_vivado(copy):
    """Before 2025.1 there is no ilconcat, and later no xlconcat."""
    text = calls(copy, "vivado/build.tcl", "multi", "100", OLD_VIVADO="1")
    assert "-type ip -vlnv xilinx.com:ip:xlconcat irq" in text and (copy / "overlay" / "vivado" / "smartcam.bit").exists()


CSYNTH = """<profile><ReportVersion><Version>2023.2</Version></ReportVersion><UserAssignments><TargetClockPeriod>10.00</TargetClockPeriod></UserAssignments>
        <PerformanceEstimates><SummaryOfTimingAnalysis><EstimatedClockPeriod>7.300</EstimatedClockPeriod></SummaryOfTimingAnalysis><SummaryOfOverallLatency><Interval-min>1089</Interval-min>
        <Interval-max>undef</Interval-max></SummaryOfOverallLatency></PerformanceEstimates><AreaEstimates><Resources><BRAM_18K>11</BRAM_18K><DSP>22</DSP><FF>333</FF><LUT>4444</LUT><URAM>0</URAM></Resources>
        </AreaEstimates></profile>"""
UTILISATION = """| Tool Version : Vivado v.2023.2 (lin64)
+----------------+--------+------------+------------+---------+------+-----+--------+--------+------------+
| Instance       | Module | Total LUTs | Logic LUTs | LUTRAMs | SRLs | FFs | RAMB36 | RAMB18 | DSP Blocks |
+----------------+--------+------------+------------+---------+------+-----+--------+--------+------------+
| system_wrapper |  (top) |       1234 |       1200 |      30 |    4 | 567 |      8 |      3 |          9 |
"""
TIMING = """| Design Timing Summary
    WNS(ns)      TNS(ns)  TNS Failing Endpoints
    -------      -------  ---------------------
      0.412        0.000                      0

Clock       Waveform(ns)         Period(ns)      Frequency(MHz)
-----       ------------         ----------      --------------
clk_fpga_0  {0.000 5.000}        10.000          100.000
"""


def test_reports(tmp_path):
    """The two readers, with files of the form that the tools write; the numbers are invented."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from amd_reports import implementation, synthesis

    (tmp_path / "r.xml").write_text(CSYNTH)
    r = synthesis(tmp_path / "r.xml")
    assert (r["lut"], r["ff"], r["dsp"], r["bram36"], r["period"], r["interval"]) == (4444, 333, 22, 5.5, 7.3, [1089, "undef"])
    (tmp_path / "utilisation.rpt").write_text(UTILISATION)
    (tmp_path / "timing.rpt").write_text(TIMING)
    r = implementation(tmp_path)
    assert (r["lut"], r["ff"], r["dsp"], r["bram36"], r["period"], r["tool"]) == (1234, 567, 9, 9.5, 9.588, "Vivado 2023.2")


def whole(folder, *arguments, hls="vitis_hls", **environment):
    """scripts/amd.sh in a copy, with small programs in the place of the tools."""
    for d in ("camnet", "hls", "rtl", "scripts", "sim", "vivado", "weights"):
        shutil.copytree(ROOT / d, folder / d, ignore=shutil.ignore_patterns("__pycache__"))
    tools = folder / "tools"
    tools.mkdir()
    stand_in = f'exec tclsh "{ROOT / "tests" / "stand_in.tcl"}"'
    (tools / hls).write_text(f'#!/bin/sh\necho "$*" >> hls_started.txt\nfor script; do :; done\n{stand_in} "$script" hls.txt\n')
    (tools / "vivado").write_text(f'#!/bin/sh\nwhile [ "$1" != -source ]; do shift; done\nscript=$2; shift 2; [ "$1" = -tclargs ] && shift\n{stand_in} "$script" "vivado_$1.txt" "$@"\n')
    for f in tools.iterdir():
        f.chmod(0o755)
    path = os.pathsep.join([str(tools), str(Path(sys.executable).parent), os.environ["PATH"]])
    return subprocess.run(["sh", str(folder / "scripts" / "amd.sh"), *arguments], capture_output=True, text=True, cwd=folder, env={**os.environ, "PATH": path, **environment})


@needs_tcl
@pytest.mark.parametrize("hls,options", [("vitis_hls", "-f"), ("vitis-run", "--mode hls --tcl")])
def test_everything_in_one_go(tmp_path, hls, options):
    """Vitis HLS has had two names; with both of them the script gets from the C++ to ten overlays and one table. The reports are invented."""
    networks = ("stream", "stream_fashion", "stream_cifar10")
    for d in ("smart", "serial", *networks):
        f = tmp_path / "build" / "hls" / d / "pynq_z2" / "syn" / "report" / f"{d.split('_')[0]}_cam_csynth.xml"
        f.parent.mkdir(parents=True)
        f.write_text(CSYNTH)
    for d in ("serial", "multi", *networks, "hls_serial", "hls_smart", *(f"hls_{n}" for n in networks)):
        f = tmp_path / "build" / "vivado" / d
        f.mkdir(parents=True)
        (f / "utilisation.rpt").write_text(UTILISATION)
        (f / "timing.rpt").write_text(TIMING)
    r = whole(tmp_path, hls=hls)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "hls_started.txt").read_text() == f"{options} hls/run_hls.tcl\n" and (tmp_path / "hls.txt").read_text().count("export_design") == 5
    assert len(list((tmp_path / "overlay" / "vivado").glob("*.bit"))) == len(list(tmp_path.glob("vivado_?*.txt"))) == 10
    assert len(re.findall(r"^\| .* \| 4,444 \|", r.stdout, re.M)) == 5 and len(re.findall(r"^\| .* \| 1,234 \|", r.stdout, re.M)) == 10
    assert (tmp_path / "results" / "amd" / "summary.json").exists()


@needs_tcl
def test_an_installation_without_the_chip(tmp_path):
    r = whole(tmp_path, UNKNOWN_CHIP="1")
    assert r.returncode != 0 and "Add Design Tools or Devices" in r.stderr and not (tmp_path / "hls.txt").exists() and not (tmp_path / "overlay").exists()
