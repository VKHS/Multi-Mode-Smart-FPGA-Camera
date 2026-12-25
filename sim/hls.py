"""The C++ of hls/ as programs: C simulation with a plain compiler. The programs read and write the same files of words as the simulated Verilog (rtl.py), so
every test can take either.

    exe = compile_hls("smart")                      # smart, serial or stream
    exe = compile_hls("serial", "checked")
    exe = compile_hls("stream", net=network, clocks=1089)       # a chain of circuits made for this network
    answers, _ = rtl.run(words, 1, exe)
    iterations, starts = counts(words, 1, exe)                  # of the pipelined loops: what the hardware will need

The second argument chooses the numbers:

    native    plain integers, as fast as the machine
    checked   integers that stop the program at the first value that does not fit into its declared width, and memories that stop it at the first iteration
              in which a port would have to serve two addresses
    watched   plain integers, compiled so that the program stops at the first operation that C++ leaves undefined (an overflow, a shift by too much) and at the
              first access outside of an array: a synthesis tool may make anything of those
    amd       AMD's own ap_int and ap_uint, the open part of Vitis HLS, fetched once and checked by its SHA-256
"""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "sim")) if p not in sys.path]
import rtl
from camnet import data, streaming

DESIGNS = {"smart": "multi-mode engine", "serial": "one multiplier", "stream": "one circuit per layer"}
NUMBERS = {"native": [], "checked": ["-DCHECK_WIDTHS"], "watched": ["-g", "-fsanitize=undefined,address", "-fno-sanitize-recover=all"], "amd": ["-DVITIS", "-w"]}
AMD = f"{data.RAW}/Xilinx/HLS_arbitrary_Precision_Types/200a9aecaadf471592558540dc5a88256cbf880f/include"
AMD_FILES = ["ap_common.h", "ap_decl.h", "ap_int.h", "ap_int_base.h", "ap_int_ref.h", "ap_int_special.h", "ap_fixed.h", "ap_fixed_base.h", "ap_fixed_ref.h", "ap_fixed_special.h",
             "etc/ap_private.h"]
AMD_DIGEST = "e024271c5ee508b0e3ef6486f07d0bbeb786829e8f99aea91a69d1c8fea7024b"


def amd_types():
    """The folder with AMD's headers (Apache licence); they are downloaded, not part of this repository."""
    folder = ROOT / "build" / "amd_types"
    if not all((folder / f).exists() for f in AMD_FILES):
        data.DATA.mkdir(exist_ok=True)
        files = {f: data._get([f"{AMD}/{f}"]).read() for f in AMD_FILES}
        digest = hashlib.sha256(b"".join(files.values())).hexdigest()
        if digest != AMD_DIGEST:
            raise RuntimeError(f"AMD's number types have changed: SHA-256 {digest}")
        for f, raw in files.items():
            (folder / f).parent.mkdir(parents=True, exist_ok=True)
            (folder / f).write_bytes(raw)
    return folder


def compile_hls(design="smart", numbers="native", net=None, clocks=1089, name=None):
    """Returns the program. net: for the chain of circuits, another network than the one in hls/stream_net.h."""
    out = ROOT / "build" / "hls_sim" / f"{name or design}_{numbers}"
    flags = [*NUMBERS[numbers], f"-DTOP={design}_cam"]
    out.parent.mkdir(parents=True, exist_ok=True)
    newest = max(p.stat().st_mtime for p in (ROOT / "hls").rglob("*.*"))
    if net is not None:
        header, text = out.with_suffix(".h"), streaming.cpp(net, clocks)
        if not header.exists() or header.read_text() != text:
            header.write_text(text)
        flags.append(f'-DSTREAM_NET="{header}"')
        newest = max(newest, header.stat().st_mtime)
    if not out.exists() or out.stat().st_mtime < newest:
        include = ["-I", str(ROOT / "hls"), "-I", str(ROOT / "hls" / "csim")] + (["-isystem", str(amd_types())] if numbers == "amd" else [])
        r = subprocess.run(["g++", "-O2", "-std=c++14", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Wno-unused-label", *include, *flags,
                            str(ROOT / "hls" / f"{design}_cam.cpp"), str(ROOT / "hls" / "tb_cam.cpp"), "-o", str(out)], capture_output=True, text=True)
        if r.returncode or r.stderr:
            raise RuntimeError(r.stderr[:3000])
    return out


def counts(words, answers, exe):
    """(iterations of the pipelined loops, starts of a pipeline). Of the chain of circuits, whose parts work at the same time, those of the longest part."""
    a, b = rtl.execute(words, answers, exe)[1].split(" iterations, ")
    return int(a), int(b.split()[0])
