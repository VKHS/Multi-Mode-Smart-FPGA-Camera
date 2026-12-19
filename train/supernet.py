"""The supernet in PyTorch: one set of weights for every width and input size of a task, trained together.

What is shared between the profiles of a task and what is not decides what the chip has to store:

    shared   all convolution weights and their integer scales (a narrow profile reads the first rows and columns)
    private  normalisation and activation scales: in the chip one offset, one multiplier and one shift per channel

During quantisation-aware training weights and activations are rounded to the integers of the accelerator, gradients pass through the rounding
(straight-through estimator), and the activation scales are learned (LSQ).
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fused
from camnet.nets import TASKS, Profile, profiles


def round_ste(x):
    return x + (x.round() - x).detach()


def weight_scale(w, bits):
    """One scale per output channel, from the full width. Four bits clip the largest weights, eight bits do not."""
    top = 2 ** (bits - 1) - 1
    flat = w.detach().flatten(1)
    if bits >= 8:
        return flat.abs().amax(1).clamp(min=1e-8) / top
    best, err = None, None
    for f in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):                     # the clipping point with the smallest squared error
        s = f * flat.abs().amax(1).clamp(min=1e-8) / top
        e = ((flat / s[:, None]).round().clamp(-top, top) * s[:, None] - flat).square().sum(1)
        if best is None:
            best, err = s, e
        else:
            best, err = torch.where(e < err, s, best), torch.minimum(e, err)
    return best


def fake_weight(w, bits, scale=None):
    top = 2 ** (bits - 1) - 1
    s = weight_scale(w, bits) if scale is None else scale
    s = s.view(-1, *[1] * (w.dim() - 1))
    return round_ste((w / s).clamp(-top, top)) * s


class RoundActivation(torch.autograd.Function):
    """clamp(round(x / s), 0, top) * s in one step, with the gradients of LSQ for x and for the logarithm of s."""

    @staticmethod
    def forward(ctx, x, log_s, top):
        s = log_s.exp()
        v = x / s
        ctx.save_for_backward(v, s)
        ctx.top = top
        return v.round().clamp_(0, top).mul_(s)

    @staticmethod
    def backward(ctx, g):
        v, s = ctx.saved_tensors
        q = v.round().clamp_(0, ctx.top)
        inside = (v > 0) & (v < ctx.top)
        gs = (g * torch.where(inside, q - v, q)).sum() * s * (g.numel() * ctx.top) ** -0.5
        return g.mul(inside), gs, None


class Activation(nn.Module):
    """ReLU; with quantisation on, also the rounding to 0 ... top with a learned scale."""

    def __init__(self):
        super().__init__()
        self.top = 255
        self.scale = nn.Parameter(torch.tensor(0.0))                   # logarithm of the step; 0: not set yet
        self.register_buffer("peak", torch.tensor(0.0))

    def forward(self, x, quantise):
        if quantise:
            return RoundActivation.apply(x, self.scale, self.top)
        x = F.relu(x, inplace=True)
        if self.training:
            self.observe(x)
        return x

    @torch.no_grad()
    def observe(self, x):
        """The 99.9 % point of a sample, averaged over the batches: the first value of the scale."""
        v = x.reshape(-1)[:: max(1, x.numel() // 4099)]
        k = v.kthvalue(max(1, int(0.999 * v.numel()))).values
        self.peak.mul_(0.95).add_(0.05 * k) if self.peak > 0 else self.peak.copy_(k)


class Norms(nn.Module):
    """What one layer keeps per profile: two normalisations and two activation scales."""

    def __init__(self, ci, co):
        super().__init__()
        self.bn_dw, self.bn_pw = nn.BatchNorm2d(ci), nn.BatchNorm2d(co)
        self.act_dw, self.act_pw = Activation(), Activation()

    def forward(self, x, which, quantise):
        bn, act = (self.bn_dw, self.act_dw) if which == "dw" else (self.bn_pw, self.act_pw)
        return fused.norm_act(x, bn, act, quantise) if fused.LIB else act(bn(x), quantise)


class SuperNet(nn.Module):
    def __init__(self, task, only=None):
        super().__init__()
        self.task = task
        self.profiles = [p for p in profiles(task) if only is None or p.name in only]
        full = Profile(task, 1.0, TASKS[task]["sizes"][0]).layers()
        widest = max(p.width for p in self.profiles)
        full = Profile(task, widest, TASKS[task]["sizes"][0]).layers()
        self.strides = [l.stride for l in full]
        self.dw = nn.ParameterList([nn.Parameter(nn.init.kaiming_normal_(torch.empty(l.inputs, 1, 3, 3), mode="fan_out")) for l in full])
        self.pw = nn.ParameterList([nn.Parameter(nn.init.kaiming_normal_(torch.empty(l.outputs, l.inputs, 1, 1), mode="fan_out")) for l in full])
        self.fc = nn.Parameter(torch.randn(TASKS[task]["classes"], full[-1].outputs) * 0.01)
        self.norms = nn.ModuleDict({p.name: nn.ModuleList([Norms(l.inputs, l.outputs) for l in p.layers()]) for p in self.profiles})
        self.fc_bias = nn.ParameterDict({p.name: nn.Parameter(torch.zeros(TASKS[task]["classes"])) for p in self.profiles})
        self.colour = [c % 8 % TASKS[task]["colours"] for c in range(full[0].inputs)]          # a word of the memory holds RGBRGBRG
        self.bits, self.dw_bits, self.top, self.quantise = [8] * len(full), 8, 255, False

    def weights(self):
        """Weights as the arithmetic sees them, at full width."""
        if not self.quantise:
            return list(self.dw), list(self.pw), self.fc
        one = self.fc.detach().abs().max() / 127
        return ([fake_weight(w, self.dw_bits) for w in self.dw], [fake_weight(w, b) for w, b in zip(self.pw, self.bits)], round_ste(self.fc / one) * one)

    def forward(self, x, p, weights=None):
        dw, pw, fc = weights or self.weights()
        x = x[:, self.colour]
        for l, n, s, d, w in zip(p.layers(), self.norms[p.name], self.strides, dw, pw):
            x = F.conv2d(x, d[:l.inputs], stride=s, padding=1, groups=l.inputs)
            x = n(x, "dw", self.quantise)
            x = F.conv2d(x, w[:l.outputs, :l.inputs])
            x = n(x, "pw", self.quantise)
        return F.linear(x.mean((2, 3)), fc[:, :x.shape[1]], self.fc_bias[p.name])

    @torch.no_grad()
    def start_quantisation(self, bits=None, dw_bits=8, top=255):
        """Rounding on, with the activation ranges that were seen in training as starting values. top: largest activation, 255 or 15."""
        self.set_precision(bits or self.bits, dw_bits, top)
        for m in self.modules():
            if isinstance(m, Activation) and m.scale == 0:
                m.scale.copy_((m.peak.clamp(min=1e-3) * (1 if top == 255 else 0.6) / top).log())

    def set_precision(self, bits, dw_bits=8, top=255, quantise=True):
        self.bits, self.dw_bits, self.top, self.quantise = bits, dw_bits, top, quantise
        for m in self.modules():
            if isinstance(m, Activation):
                m.top = top

    @torch.no_grad()
    def keep_signs(self):
        """The multiplier in the chip is positive, so the scale of a normalisation has to stay positive."""
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.weight.clamp_(min=1e-3)


def resize_matrix(a, b):
    """The weights of camnet.data.resize as a matrix [b, a]."""
    j, i = torch.arange(b)[:, None], torch.arange(a)[None]
    return (torch.minimum((i + 1) * b, (j + 1) * a) - torch.maximum(i * b, j * a)).clamp(min=0).float() / a


def resize(x, size):
    if x.shape[-1] == size:
        return x
    m = resize_matrix(x.shape[-1], size)
    return torch.einsum("bcyx,vy,ux->bcvu", x, m, m)
