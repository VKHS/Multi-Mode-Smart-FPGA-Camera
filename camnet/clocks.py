"""How many clocks a picture takes: the schedule of rtl/cam_front.v and rtl/cam_back.v without their arithmetic.

Two counters walk over the map. The front end spends three clocks per group of eight channels on a pair of pixels (one kernel row per clock), the back
end one clock per group of inputs and group of outputs. They meet in a ring of 64 words: the front end waits when it is full, the back end when it is
empty. The model repeats this clock by clock for every pair. sim/test_rtl.py compares it with the Verilog for the networks of this project, and
sim/test_shapes.py for hundreds of random ones: it has to be right to the last clock.

    python -m camnet.clocks            # every profile
"""
from dataclasses import dataclass

from .nets import TASKS, Profile, profiles


@dataclass(frozen=True)
class Engine:
    """The sizes of the engine. The defaults are the design in rtl/; other values answer the question "what if"."""
    pi: int = 8                  # inputs per clock of the pointwise convolution
    po: int = 16                 # outputs per clock
    px: int = 2                  # pixels per clock
    dc: int = 8                  # channels per clock of the depthwise convolution
    dr: int = 1                  # kernel rows per clock
    ring: int = 64               # groups between the two halves
    fused: bool = True           # depthwise and pointwise step in one command
    mhz: float = 100.0

    @property
    def multipliers(self):
        return self.pi * self.po * self.px + self.dc * 3 * self.dr * self.px

    @property
    def dsp(self):
        """Two products that share a weight fit one slice; an odd pixel needs one of its own. One slice per requantiser."""
        share = (self.px + 1) // 2
        return self.pi * self.po * share + self.dc * 3 * self.dr * share + self.po // 2 * self.px + self.dc


DESIGN = Engine()
FRONT, BACK, COMMAND, CLASSES = 22, 24, 8, 97               # latencies of the two pipelines, of a command and of sixteen classes, from the Verilog
SERIAL_LAYER, SERIAL_CLASSES = 34, 35


def layer_clocks(e, inputs, outputs, stride, size, out_size, dw=True, pool=False, dwonly=False):
    """Clocks of one command, from its first word to the moment when the next one can start."""
    up = lambda a, b: -(-a // b)
    gi = up(inputs, e.pi)
    n = max(1, gi)
    go = 1 if pool else up(outputs, e.po)
    wo, wi = up(out_size, e.px), up(size, e.px)
    steps = wi + 1 if stride == 1 else stride * wo
    if not dw:
        steps = wo
    front = up(inputs, e.dc) * up(3, e.dr) if dw else gi
    back = go * max(gi, up(e.po, 8))                                    # a result leaves as words of eight channels, one per clock
    room = max(1, e.ring // n)                                          # pairs that fit the ring
    now, ends = 0, []                                                  # now: the front end is free again
    at = -1
    for y in range(out_size):
        for s in range(steps):
            make = not dw or (s != 0 if stride == 1 else s % stride == stride - 1)
            if make and not dwonly and len(ends) >= room:
                now = max(now, ends[-room] + 1)
            now += front
            if make and not dwonly:
                ready = now - 1 + (FRONT if dw else 5) + 2
                at = at if ready <= at else max(at + 1, ready)
                at += back
                ends.append(at)
    if dwonly:
        return COMMAND + now + FRONT - 1
    if pool:
        return COMMAND + at + CLASSES - (gi == 1)
    return COMMAND + at + BACK - (outputs % e.po != 0) - (gi == 1)        # a half group of outputs or a single group of inputs ends one clock earlier


def frame_clocks(prof, e=DESIGN):
    """(total, rows of a table) for one picture."""
    image = prof.size ** 2 // 2 if e.px == 2 else prof.size ** 2 // 2     # the picture arrives at two pixels per clock at most
    rows = [dict(name="picture", clocks=image + 1, macs=0)]
    for i, l in enumerate(prof.layers()):
        if e.fused:
            rows.append(dict(name=f"layer {i + 1}", clocks=layer_clocks(e, l.inputs, l.outputs, l.stride, l.size, l.out_size), macs=sum(l.macs)))
        else:
            rows.append(dict(name=f"layer {i + 1}, depthwise", clocks=layer_clocks(e, l.inputs, l.outputs, l.stride, l.size, l.out_size, dwonly=True), macs=l.macs[0]))
            rows.append(dict(name=f"layer {i + 1}, pointwise", clocks=layer_clocks(e, l.inputs, l.outputs, 1, l.out_size, l.out_size, dw=False), macs=l.macs[1]))
    for k in range(-(-prof.classes // 16)):
        rows.append(dict(name="classes", clocks=layer_clocks(e, l.outputs, 16, 1, l.out_size, l.out_size, dw=False, pool=True), macs=l.out_size ** 2 * l.outputs * 16))
    return sum(r["clocks"] for r in rows) + 1, rows


def serial_clocks(prof):
    """The engine with one multiplier (rtl/cam_serial.v): one product per clock, 20 clocks between the two steps of a pixel."""
    total = prof.size ** 2 // 2 + 2
    for l in prof.layers():
        total += l.out_size ** 2 * (9 * l.inputs + 20 + l.inputs * l.outputs) + SERIAL_LAYER
    return total + -(-prof.classes // 16) * (l.out_size ** 2 * l.outputs * 16 + SERIAL_CLASSES)


if __name__ == "__main__":
    for t in TASKS:
        for p in profiles(t):
            n, _ = frame_clocks(p)
            print(f"{t:13s} {p.name:9s} {n:8,d} clocks {n / DESIGN.mhz / 1000:6.3f} ms {1e6 * DESIGN.mhz / n:8,.0f} pictures/s  {p.macs / n:5.1f} MAC per clock of {DESIGN.multipliers}")
