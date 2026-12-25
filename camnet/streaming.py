"""Writes the network of a profile as a chain of circuits, one per layer, with its weights as constants: rtl/cam_stream_net.v in Verilog (parts in
rtl/cam_stream.v) and hls/stream_net.h in C++ (parts in hls/stream_parts.h).

    python -m camnet.streaming mnist                                   # the circuit of this repository: weights/mnist_stream.npz, 1,089 clocks
    python -m camnet.streaming my_stream.npz --clocks 2048 --verilog my_net.v --hls my_net.h

All layers work at the same time, so the slowest one sets the pace. The sizes follow from one number, the clocks per picture: a layer with M products
per output pixel and n x n output pixels gets at least M n n / clocks multipliers, in a shape that divides its channels.
"""
import argparse
from pathlib import Path

import numpy as np

from .integers import SHIFT_MIN, Network
from .nets import TASKS

ROOT = Path(__file__).resolve().parents[1]
CLOCKS = {"mnist": 1089, "fashion": 1089, "cifar10": 4096}                 # what the circuits of this repository are made for: one clock per pixel, or four


def folding(prof, clocks):
    """Per layer: channels per clock of the depthwise step; (outputs, inputs) per clock of the pointwise step."""
    out = []
    parts = lambda n: [p for p in range(1, 65) if n % p == 0]
    for l in prof.layers():
        ci = l.inputs
        budget = clocks // l.out_size ** 2                                # clocks per output pixel
        dw = next(p for p in parts(ci) if ci // p <= budget)
        # multipliers first, then lanes
        _, pe, si = min((pe * si, pe, si) for pe in parts(l.outputs) for si in parts(ci) if (l.outputs // pe) * (ci // si) <= budget)
        out.append((dw, pe, si))
    return out


def folded(i, l, dw, whole=False):
    """Do the windows of layer i come in parts (st_fold)? They do where the depthwise step takes only some of the channels per clock. The first layer reads
    one or three values, not channels, and with stride 2 all windows come in every second row, so they have to wait in a queue as a whole.
    whole: no windows in parts at all, as in the first version of the chain, for the comparison in docs/10-streaming.md, Section 10.6."""
    return not whole and i > 0 and l.stride == 1 and l.inputs > dw


def pace(prof, clocks, whole=False):
    """Clocks of the slowest part, which the others wait for: a window walks over (n + 1)^2 positions, a folded one over n^2 + 1 for every part of its
    channels, the classes take one product per clock."""
    ls = prof.layers()
    parts = [16 * ls[-1].outputs, TASKS[prof.task]["colours"] * prof.size ** 2]
    for i, (l, (dw, pe, si)) in enumerate(zip(ls, folding(prof, clocks))):
        walk = l.size + (l.size ** 2 + 1) * (l.inputs // dw) if folded(i, l, dw, whole) else (l.size + 1) ** 2
        parts += [walk, l.out_size ** 2 * (l.inputs // dw), l.out_size ** 2 * (l.outputs // pe) * (l.inputs // si)]
    return max(parts)


def queue(ls, i):
    """Pixels, as a power of two, that the queue behind layer i holds. The last row of windows needs no pixels, so meanwhile a row of the next picture has
    to wait there. A layer of stride 2 works on windows that all come in every second row: twice as much waits."""
    if i + 1 == len(ls):
        return 4
    return max(4, int(ls[i + 1].size - 1).bit_length(), 6 if ls[i + 1].stride == 2 else 0)


def _vector(values, bits):
    """Numbers, lowest first, as one Verilog constant."""
    v = 0
    for i, x in enumerate(np.asarray(values).reshape(-1).tolist()):
        v |= (int(x) & (1 << bits) - 1) << bits * i
    n = len(np.asarray(values).reshape(-1)) * bits
    return f"{n}'h{v:x}"


def _constants(b, m, s):
    return _vector((b.astype(np.int64) & (1 << 25) - 1) | m.astype(np.int64) << 25 | (s.astype(np.int64) - SHIFT_MIN) << 42, 48)


def verilog(net, clocks, wb=4, whole=False):
    (name, prof), = net.profiles.items()
    ls, own = prof.layers(), net.own[name]
    ao = int(net.top).bit_length()
    fold = folding(prof, clocks)
    lines = [f"// Written by camnet/streaming.py: {net.task}, profile {name}, {clocks} clocks per picture. Do not edit.",
             "module cam_stream_net (",
             "    input  wire clk, rst,",
             "    input  wire [7:0] p, input wire pv, output wire pr,",
             "    output wire [63:0] edata, output wire evalid, input wire eready,",
             "    output wire [15:0] best, output wire done",
             ");"]
    say = lines.append
    data, valid, ready, width = "p", "pv", "pr", 8                         # the link into the next part
    if net.colours == 3:
        say("    // three bytes, one pixel; the queue holds the first pixels of the next picture while the last row of windows leaves")
        say("    wire [23:0] rgb0, rgb;  wire rgb0v, rgb0r, rgbv, rgbr;")
        say("    st_pixel u_pixel (.clk(clk), .rst(rst), .d(p), .dv(pv), .dr(pr), .q(rgb0), .qv(rgb0v), .qr(rgb0r));")
        say("    st_queue #(24, 6) u_pixels (.clk(clk), .rst(rst), .d(rgb0), .dv(rgb0v), .dr(rgb0r), .q(rgb), .qv(rgbv), .qr(rgbr));")
        data, valid, ready, width = "rgb", "rgbv", "rgbr", 24
    rows = []
    for i, (l, (dw, pe, si), o) in enumerate(zip(ls, fold, own)):
        ci, co, ai = l.inputs, l.outputs, 8 if i == 0 else ao
        fold_it = folded(i, l, dw, whole)
        ww = 9 * dw * ao if fold_it else 9 * width
        say(f"    // layer {i + 1}: {ci} -> {co} channels, {l.size} x {l.size} -> {l.out_size} x {l.out_size}, {9 * dw} + {pe * si} multipliers")
        say(f"    wire [{ww - 1}:0] a{i};  wire av{i}, ar{i};")
        kind = f"st_fold #(.N({l.size}), .C({ci}), .P({dw}), .A({ao}))" if fold_it else f"st_window #(.N({l.size}), .W({width}), .S({l.stride}), .C({int(l.size).bit_length()}), .Q({4 if l.stride == 2 else 0}))"
        say(f"    {kind} u_window{i} (.clk(clk), .rst(rst), .d({data}), .dv({valid}), .dr({ready}), .q(a{i}), .qv(av{i}), .qr(ar{i}));")
        x = f"a{i}"
        if width == 24 and i == 0:
            x, ww = "x0", 9 * 8 * ci
            say(f"    wire [{ww - 1}:0] x0;")
            say(f"    st_colours #(.C({ci})) u_colours (.a(a0), .x(x0));")
        w = net.dw[i][:ci]                                                # order of the constants: fold, part, input
        say(f"    wire [{ci * ao - 1}:0] b{i};  wire bv{i}, br{i};")
        say(f"    st_layer #(.DEPTHWISE(1), .SHARED({int(i == 0 and net.colours == 1)}), .FOLDED({int(fold_it)}), .P({dw}), .F({ci // dw}), .I(9), .G(1), .AI({ai}), .AO({ao}), .WB({wb}), .SB(16), .XW({ww}),")
        say(f"        .WEIGHTS({_vector(w, wb)}),")
        say(f"        .CONSTANTS({_constants(*o[:3])})) u_depth{i} (.clk(clk), .rst(rst), .x({x}), .xv(av{i}), .xr(ar{i}), .y(b{i}), .yv(bv{i}), .yr(br{i}));")
        w = net.pw[i][:co, :ci].reshape(co // pe, pe, ci // si, si).transpose(0, 2, 1, 3)
        say(f"    wire [{co * ao - 1}:0] c{i};  wire cv{i}, cr{i};")
        qa = queue(ls, i)
        say(f"    st_layer #(.DEPTHWISE(0), .QA({qa}), .P({pe}), .F({co // pe}), .I({si}), .G({ci // si}), .AI({ao}), .AO({ao}), .WB({wb}), .SB(16), .XW({ci * ao}),")
        say(f"        .WEIGHTS({_vector(w, wb)}),")
        say(f"        .CONSTANTS({_constants(*o[3:])})) u_point{i} (.clk(clk), .rst(rst), .x(b{i}), .xv(bv{i}), .xr(br{i}), .y(c{i}), .yv(cv{i}), .yr(cr{i}));")
        data, valid, ready, width = f"c{i}", f"cv{i}", f"cr{i}", co * ao
        rows.append(dict(layer=i + 1, size=l.out_size, depthwise=9 * dw, pointwise=pe * si, lanes=dw + pe,
                         clocks=[l.out_size ** 2 * (ci // dw), l.out_size ** 2 * (co // pe) * (ci // si)]))
    c, k = ls[-1].outputs, prof.classes
    say(f"    st_classes #(.PIXELS({ls[-1].out_size ** 2}), .CH({c}), .K({k}), .A({ao}), .WEIGHTS({_vector(net.fc[:, :c], 8)}),")
    say(f"        .OFFSETS({_vector(net.bias[name], 32)})) u_classes (.clk(clk), .rst(rst), .x({data}), .xv({valid}), .xr({ready}),")
    say("        .edata(edata), .evalid(evalid), .eready(eready), .best(best), .done(done));")
    say("endmodule\n")
    return "\n".join(lines), rows


# ---------------------------------------------------------------------- C++ for Vitis HLS
def _array(kind, name, values):
    v = np.asarray(values)
    row = lambda r: "{" + ", ".join(str(int(x)) for x in r) + "}"
    if v.ndim == 1:
        return f"static const {kind} {name}[{len(v)}] = {row(v)};"
    return f"static const {kind} {name}[{v.shape[0]}][{v.shape[1]}] = {{\n    " + ",\n    ".join(row(r) for r in v) + "};"


def cpp(net, clocks, whole=False):
    """The same chain with the same folding for hls/stream_cam.cpp."""
    (name, prof), = net.profiles.items()
    ls, own, fold = prof.layers(), net.own[name], folding(prof, clocks)
    assert net.top == 15
    head = [f"// Written by camnet/streaming.py: {net.task}, profile {name}, {clocks} clocks per picture. Do not edit.", "#pragma once", '#include "stream_parts.h"', ""]
    body = ["void stream_cam(hls::stream<axis_t> &s_axis, hls::stream<axis_t> &m_axis) {", "#pragma HLS INTERFACE axis port=s_axis", "#pragma HLS INTERFACE axis port=m_axis",
            "#pragma HLS INTERFACE ap_ctrl_none port=return", "#pragma HLS DATAFLOW"]
    links, calls = [], []

    def link(kind, name, depth):
        links.append(f"    hls::stream<{kind}> {name};")
        links.append(f"#pragma HLS STREAM variable={name} depth={depth}")
        links.append(f"    flags {name}_go;")
        links.append(f"#pragma HLS STREAM variable={name}_go depth=4")
        return f"{name}, {name}_go"

    last = link(f"Pixel<{net.colours}, 8>", "p", 64 if net.colours == 3 else 16)
    calls.append(f"    source<{prof.size}, {net.colours}>(s_axis, {last});")
    factors = lambda b, m, s: [(b[i], m[i], s[i] - SHIFT_MIN) for i in range(len(b))]
    for i, (l, (dw, pe, si), o) in enumerate(zip(ls, fold, own)):
        ci, co, px = l.inputs, l.outputs, l.out_size ** 2
        given, bits = (net.colours, 8) if i == 0 else (ci, 4)
        head += [f"// layer {i + 1}: {ci} -> {co} channels, {l.size} x {l.size} -> {l.out_size} x {l.out_size}, {9 * dw} + {pe * si} multipliers",
                 _array("s<4>", f"DW{i}", net.dw[i][:ci]), _factors(f"DK{i}", factors(*o[:3])),
                 _array("s<4>", f"PW{i}", net.pw[i][:co, :ci]), _factors(f"PK{i}", factors(*o[3:])), ""]
        parts = folded(i, l, dw, whole)
        a = link(f"Window<{dw if parts else given}, {bits}>", f"a{i}", 16 if l.stride == 2 else 2)
        calls.append(f"    window_in_parts<{l.size}, {ci}, {dw}, {bits}>({last}, {a});" if parts else f"    window<{l.size}, {given}, {bits}, {l.stride}>({last}, {a});")
        b = link(f"Pixel<{ci}, 4>", f"b{i}", 16)
        calls.append(f"    depthwise<{px}, {ci}, {dw}, {f'{dw}, {bits}, true' if parts else f'{given}, {bits}'}>({a}, {b}, DW{i}, DK{i});")
        c = link(f"Pixel<{co}, 4>", f"c{i}", 1 << queue(ls, i))
        calls.append(f"    pointwise<{px}, {ci}, {co}, {pe}, {si}>({b}, {c}, PW{i}, PK{i});")
        last = c
    c, k = ls[-1].outputs, prof.classes
    t = link(f"Totals<{c}>", "t", 2)
    calls += [f"    total<{ls[-1].out_size ** 2}, {c}>({last}, {t});", f"    classes<{c}, {k}>({t}, m_axis, FC, FB);"]
    head += ["// classes", _array("s<8>", "FC", net.fc[:, :c]), _array("int", "FB", net.bias[name]), ""]
    return "\n".join(head + body + links + calls + ["}", ""])


def _factors(name, rows):
    return f"static const Factor {name}[{len(rows)}] = {{" + ", ".join("{" + ", ".join(str(int(x)) for x in r) + "}" for r in rows) + "};"


def files(task):
    """Where the circuit of a dataset lies in this repository, in Verilog and in C++."""
    return (ROOT / "rtl" / "cam_stream_net.v", ROOT / "hls" / "stream_net.h") if task == "mnist" else (ROOT / "rtl" / "nets" / f"{task}.v", ROOT / "hls" / "nets" / f"{task}.h")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("network", help="mnist, fashion or cifar10 for the circuits of this repository, or a file with a network of one profile and four bits")
    ap.add_argument("--clocks", type=int, help="clocks per picture that every layer may take")
    ap.add_argument("--verilog", help="file to write, instead of the one in rtl/")
    ap.add_argument("--hls", help="file to write, instead of the one in hls/")
    ap.add_argument("--whole-windows", action="store_true", help="3 x 3 windows of all channels at once in every layer: easier to follow, but larger")
    a = ap.parse_args()
    net = Network.load(a.network if a.network.endswith(".npz") else f"{a.network}_stream")
    v, h = files(net.task)
    clocks = a.clocks or CLOCKS.get(net.task, 1089)
    text, rows = verilog(net, clocks, whole=a.whole_windows)
    for path, t in ((Path(a.verilog or v), text), (Path(a.hls or h), cpp(net, clocks, a.whole_windows))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(t)
        print(path)
    for r in rows:
        print("layer {layer}: {size:3d} x {size}, {depthwise:4d} + {pointwise:4d} multipliers, {lanes:2d} lanes, {clocks} clocks".format(**r))
    print(sum(r["depthwise"] + r["pointwise"] for r in rows), "multipliers,", sum(r["lanes"] for r in rows), "lanes")
