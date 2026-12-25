"""What parallelism is worth: the ladder from one multiplier to the engine, and a sweep over engine sizes. Clocks from camnet/clocks.py.

    python experiments/design_space.py

The model equals the simulated Verilog clock for clock where a design exists (marked "rtl"); the other rows answer "what if" with the same schedule.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camnet.clocks import DESIGN, Engine, frame_clocks, serial_clocks
from camnet.nets import MODES, Profile, profiles, tagged

# step, engine, how the number was obtained
LADDER = [
    ("one multiplier", None, "rtl"),
    ("eight inputs at once", Engine(pi=8, po=1, px=1, dc=1, fused=False), "model"),
    ("and sixteen outputs", Engine(pi=8, po=16, px=1, dc=8, fused=False), "model"),
    ("and two pixels, two products per DSP slice", Engine(fused=False), "rtl"),
    ("depthwise and pointwise overlap", DESIGN, "rtl"),
]


def profile_of(task, name):
    w, r = name[1:].split("_r")
    return Profile(task, int(w) / 100, int(r))


def ladder(task, name):
    p, rows = profile_of(task, name), []
    for text, e, how in LADDER:
        clocks = serial_clocks(p) if e is None else frame_clocks(p, e)[0]
        rows.append(dict(step=text, how=how, multipliers=1 if e is None else e.multipliers, dsp=2 if e is None else e.dsp, clocks=clocks, ms=clocks / 1e5, mac_per_clock=p.macs / clocks))
    return rows


def sweep():
    """Every engine with 1 to 4 pixels, 4 to 32 inputs and outputs: DSP slices, width of the weight memory, mean time over the modes of all tasks."""
    points = []
    modes = [profile_of(t, n) for t in tagged("real") for n in MODES[t].values()]
    base = [frame_clocks(p)[0] for p in modes]
    for px in (1, 2, 4):
        for pi in (4, 8, 16, 32):
            for po in (4, 8, 16, 32):
                for dr in (1, 3):
                    e = Engine(pi=pi, po=po, px=px, dc=8, dr=dr)
                    c = [frame_clocks(p, e)[0] for p in modes]
                    speed = 1.0
                    for a, b in zip(base, c):
                        speed *= (a / b) ** (1 / len(base))
                    points.append(dict(pi=pi, po=po, px=px, dr=dr, multipliers=e.multipliers, dsp=e.dsp, weight_bytes=pi * po, speed=speed, clocks=dict(zip([f"{p.task} {p.name}" for p in modes], c))))
    return points


def layers():
    """Where the clocks of every profile go, and which half of the engine sets the pace."""
    out = {}
    for t in tagged("real"):
        for p in profiles(t):
            total, rows = frame_clocks(p)
            for r, l in zip(rows[1:], p.layers()):
                gi, go = -(-l.inputs // 8), -(-l.outputs // 16)
                r.update(inputs=l.inputs, outputs=l.outputs, size=l.out_size, depthwise=3 * gi, pointwise=max(2, gi * go))
            out[f"{t} {p.name}"] = dict(clocks=total, macs=p.macs, rows=rows)
    return out


if __name__ == "__main__":
    r = dict(ladder={f"{t} {n}": ladder(t, n) for t, n in (("cifar10", "w100_r32"), ("cifar10", "w25_r32"), ("mnist", "w100_r32"), ("tinyimagenet", "w100_r64"))}, sweep=sweep(), layers=layers())
    (ROOT / "results" / "design_space.json").write_text(json.dumps(r, indent=1) + "\n")
    for k, rows in r["ladder"].items():
        print(k)
        for q in rows:
            print(f"    {q['step']:44s} {q['how']:6s} {q['multipliers']:4d} multipliers {q['dsp']:4d} DSP {q['clocks']:11,d} clocks {q['ms']:8.3f} ms {q['mac_per_clock']:6.1f} MAC per clock")
    print("engines that fit 220 DSP slices, by mean speed relative to the design:")
    for q in sorted((q for q in r["sweep"] if q["dsp"] <= 220), key=lambda q: -q["speed"])[:10]:
        print(f"    {q['pi']:2d} x {q['po']:2d} x {q['px']} pixels, {q['dr']} kernel rows: {q['dsp']:3d} DSP, weights {q['weight_bytes']:4d} bytes wide, speed {q['speed']:.2f}")
