"""The networks and their profiles. A network is a chain of separable layers and one classifier:

    layer = depthwise 3 x 3 (stride 1 or 2), norm, ReLU, pointwise 1 x 1, norm, ReLU
    end   = mean over all pixels, fully connected

The first layer is a layer like all others. A pixel of a colour picture is stored as the eight bytes RGBRGBRG, three groups of eight filters read
the same bytes, and red and green get nine depthwise filters each, blue six. A 3 x 3 convolution of one colour has rank nine at most, so this
replaces the usual first convolution without loss for two colours, and the hardware needs no second kind of convolution.

A profile is a width multiplier and an input size. Narrow profiles use the first channels of every layer, all profiles share one set of weights.
"""
from dataclasses import dataclass

NETS = {
    # (channels, stride) of every layer at width 1
    "S": [(16, 1), (32, 2), (64, 1), (64, 2), (128, 1), (128, 1)],
    "M": [(32, 1), (64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (256, 1)],
    "L": [(32, 2), (64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (256, 1)],
}
TASKS = {
    "mnist": dict(net="S", colours=1, classes=10, sizes=(32, 16), tag="real"),
    "fashion": dict(net="S", colours=1, classes=10, sizes=(32, 16), tag="real"),
    "cifar10": dict(net="M", colours=3, classes=10, sizes=(32, 24, 16), tag="real"),
    "tinyimagenet": dict(net="L", colours=3, classes=200, sizes=(64, 48, 32), tag="real"),
    "shapes": dict(net="S", colours=1, classes=10, sizes=(32, 16), tag="synthetic"),            # computed pictures: camnet/synthetic.py
}
WIDTHS = (1.0, 0.75, 0.5, 0.25)
# the four modes of the camera, from the fastest to the most accurate
MODES = {
    "mnist": dict(eco="w25_r16", fast="w75_r16", balanced="w50_r32", accurate="w100_r32"),
    "fashion": dict(eco="w25_r16", fast="w75_r16", balanced="w50_r32", accurate="w100_r32"),
    "cifar10": dict(eco="w50_r16", fast="w50_r24", balanced="w75_r24", accurate="w100_r32"),
    "tinyimagenet": dict(eco="w75_r32", fast="w75_r48", balanced="w100_r48", accurate="w100_r64"),
    "shapes": dict(eco="w25_r16", fast="w75_r16", balanced="w50_r32", accurate="w100_r32"),
}


def tagged(tag):
    """The datasets with a tag: "real" pictures of the world, or "synthetic" ones, whose truth is known. Architectures that a test makes up have no tag."""
    return [t for t, v in TASKS.items() if v.get("tag") == tag]


def narrow(c, width):
    """Channels of a narrow layer: a multiple of eight, the unit of the memory and of the arithmetic."""
    return max(8, int(c * width + 4) // 8 * 8)


@dataclass(frozen=True)
class Layer:
    inputs: int
    outputs: int
    stride: int
    size: int            # side of the input map

    @property
    def out_size(self):
        return (self.size + self.stride - 1) // self.stride

    @property
    def macs(self):
        n = self.out_size ** 2
        return n * 9 * self.inputs, n * self.inputs * self.outputs


@dataclass(frozen=True)
class Profile:
    task: str
    width: float
    size: int

    @property
    def name(self):
        return f"w{round(100 * self.width)}_r{self.size}"

    def layers(self):
        t = TASKS[self.task]
        n, c = self.size, 24 if t["colours"] == 3 else 8
        out = []
        for co, s in NETS[t["net"]]:
            l = Layer(c, narrow(co, self.width), s, n)
            out.append(l)
            n, c = l.out_size, l.outputs
        return out

    @property
    def classes(self):
        return TASKS[self.task]["classes"]

    @property
    def macs(self):
        ls = self.layers()
        return sum(sum(l.macs) for l in ls) + ls[-1].out_size ** 2 * ls[-1].outputs * self.classes

    @property
    def parameters(self):
        ls = self.layers()
        return sum(9 * l.inputs + l.inputs * l.outputs for l in ls) + ls[-1].outputs * self.classes


def profiles(task):
    """All operating points of a task, the largest first."""
    return [Profile(task, w, r) for r in TASKS[task]["sizes"] for w in WIDTHS]


if __name__ == "__main__":
    for t in TASKS:
        for p in profiles(t):
            print(f"{t:13s} {p.name:9s} {p.macs / 1e6:7.2f} M MAC  {p.parameters / 1e3:6.1f} k weights  largest map {max(l.out_size ** 2 * l.outputs for l in p.layers()) / 1024:.0f} KB")
