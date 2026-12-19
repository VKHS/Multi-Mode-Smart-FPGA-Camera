"""Writes rtl/cam_stream_net.v: the network of a profile as a chain of circuits, one per layer, with its weights as constants (parts in rtl/cam_stream.v).

    python -m camnet.streaming weights/mnist_stream.npz --clocks 1089

All layers work at the same time, so the slowest one sets the pace. The sizes follow from one number, the clocks per picture: a layer with M products
per output pixel and n x n output pixels gets at least M n n / clocks multipliers, in a shape that divides its channels.
"""
import argparse
from pathlib import Path

import numpy as np

from .integers import SHIFT_MIN, Network

ROOT = Path(__file__).resolve().parents[1]


def folding(prof, clocks):
    """Per layer: channels per clock of the depthwise step; (outputs, inputs) per clock of the pointwise step."""
    out = []
    for l in prof.layers():
        ci = l.inputs
        budget = clocks // l.out_size ** 2                                # clocks per output pixel
        even = [p for p in (1, 2, 4, 8, 16, 32, 64) if p <= ci]
        dw = next(p for p in even if -(-ci // p) <= budget)
        best = None
        for pe in (p for p in (1, 2, 4, 8, 16, 32, 64) if p <= l.outputs):
            for si in even:
                n = (l.outputs // pe) * (ci // si)
                if n <= budget:
                    cost = (pe * si, pe)                                  # multipliers first, then lanes
                    best = min(best or (cost, pe, si), (cost, pe, si))
        out.append((dw, best[1], best[2]))
    return out


def _vector(values, bits):
    """Numbers, lowest first, as one Verilog constant."""
    v = 0
    for i, x in enumerate(np.asarray(values).reshape(-1).tolist()):
        v |= (int(x) & (1 << bits) - 1) << bits * i
    n = len(np.asarray(values).reshape(-1)) * bits
    return f"{n}'h{v:x}"


def _constants(b, m, s):
    return _vector((b.astype(np.int64) & (1 << 25) - 1) | m.astype(np.int64) << 25 | (s.astype(np.int64) - SHIFT_MIN) << 42, 48)


def verilog(net, clocks, wb=4):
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
    rows = []
    for i, (l, (dw, pe, si), o) in enumerate(zip(ls, fold, own)):
        ci, co, ai = l.inputs, l.outputs, 8 if i == 0 else ao
        ww = 9 * width
        say(f"    // layer {i + 1}: {ci} -> {co} channels, {l.size} x {l.size} -> {l.out_size} x {l.out_size}, {9 * dw} + {pe * si} multipliers")
        say(f"    wire [{ww - 1}:0] a{i};  wire av{i}, ar{i};")
        say(f"    st_window #(.N({l.size}), .W({width}), .S({l.stride}), .C({int(l.size).bit_length()}), .Q({4 if l.stride == 2 else 0})) u_window{i} (.clk(clk), .rst(rst), .d({data}), .dv({valid}), .dr({ready}), .q(a{i}), .qv(av{i}), .qr(ar{i}));")
        w = net.dw[i][:ci]                                                # order of the constants: fold, part, input
        say(f"    wire [{ci * ao - 1}:0] b{i};  wire bv{i}, br{i};")
        say(f"    st_layer #(.DEPTHWISE(1), .SHARED({int(i == 0)}), .P({dw}), .F({ci // dw}), .I(9), .G(1), .AI({ai}), .AO({ao}), .WB({wb}), .SB(16), .XW({ww}),")
        say(f"        .WEIGHTS({_vector(w, wb)}),")
        say(f"        .CONSTANTS({_constants(*o[:3])})) u_depth{i} (.clk(clk), .rst(rst), .x(a{i}), .xv(av{i}), .xr(ar{i}), .y(b{i}), .yv(bv{i}), .yr(br{i}));")
        w = net.pw[i][:co, :ci].reshape(co // pe, pe, ci // si, si).transpose(0, 2, 1, 3)
        say(f"    wire [{co * ao - 1}:0] c{i};  wire cv{i}, cr{i};")
        # a layer of stride 2 takes pixels steadily and needs its time in every second row only: the queue in front of it holds the difference
        qa = 6 if i + 1 < len(ls) and ls[i + 1].stride == 2 else 4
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("network")
    ap.add_argument("--clocks", type=int, default=1089)
    ap.add_argument("--out", default=str(ROOT / "rtl" / "cam_stream_net.v"))
    a = ap.parse_args()
    text, rows = verilog(Network.load(a.network), a.clocks)
    Path(a.out).write_text(text)
    for r in rows:
        print(r)
    print(sum(r["depthwise"] + r["pointwise"] for r in rows), "multipliers,", sum(r["lanes"] for r in rows), "lanes")
