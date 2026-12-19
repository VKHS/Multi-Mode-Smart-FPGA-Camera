"""Normalisation and activation as one operation of PyTorch, computed by fused.c. Falls back to the operations of PyTorch without a compiler."""
import ctypes
import hashlib
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _library():
    src = HERE / "fused.c"
    out = HERE.parent / "build" / "train" / f"fused_{hashlib.sha1(src.read_bytes()).hexdigest()[:10]}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        rp = Path(sys.prefix) / "lib"                              # the OpenMP library that PyTorch has loaded
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(out), f"-L{rp}", f"-Wl,-rpath,{rp}", "-lm"], check=True)
    return ctypes.CDLL(str(out))


try:
    LIB = _library()
except (OSError, subprocess.CalledProcessError):
    LIB = None

P = lambda t: ctypes.c_void_p(t.data_ptr())
N = ctypes.c_int64
R = ctypes.c_float


class NormAct(torch.autograd.Function):
    """x [n, c, h, w], channels last -> act((x - mean) / sqrt(var + eps) * gamma + beta). log_s None: ReLU; else rounding with step exp(log_s)."""

    @staticmethod
    def forward(ctx, x, gamma, beta, log_s, mean, var, eps, top):
        x = x.contiguous(memory_format=torch.channels_last)
        n, c = x.numel() // x.shape[1], x.shape[1]
        inv = (var + eps).rsqrt()
        a = (gamma * inv).contiguous()
        d = (beta - mean * a).contiguous()
        s = 0.0 if log_s is None else float(log_s.exp())
        y = torch.empty_like(x)
        LIB.forward(P(x), P(y), N(n), c, P(a), P(d), R(s), R(top))
        ctx.save_for_backward(x, gamma, beta, mean, inv)
        ctx.s, ctx.top = s, top
        return y

    @staticmethod
    def backward(ctx, g):
        x, gamma, beta, mean, inv = ctx.saved_tensors
        g = g.contiguous(memory_format=torch.channels_last)
        n, c = x.numel() // x.shape[1], x.shape[1]
        dx, dg, db = torch.empty_like(x), torch.empty_like(gamma), torch.empty_like(beta)
        dl = ctypes.c_double()
        LIB.backward(P(x), P(g), P(dx), N(n), c, P(mean), P(inv), P(gamma), P(beta), R(ctx.s), R(ctx.top), P(dg), P(db), ctypes.byref(dl))
        ds = torch.tensor(dl.value * (g.numel() * ctx.top) ** -0.5) if ctx.s else None
        return dx, dg, db, ds, None, None, None, None


def norm_act(x, bn, act, quantise):
    """What bn (BatchNorm2d) and act (supernet.Activation) compute, in one step."""
    if bn.training:
        x = x.contiguous(memory_format=torch.channels_last)
        n, c = x.numel() // x.shape[1], x.shape[1]
        m, v = torch.empty(c, dtype=torch.float64), torch.empty(c, dtype=torch.float64)
        LIB.moments(P(x), N(n), c, P(m), P(v))
        bn.num_batches_tracked += 1
        f = 1.0 / float(bn.num_batches_tracked) if bn.momentum is None else bn.momentum
        with torch.no_grad():
            bn.running_mean.mul_(1 - f).add_(m.float(), alpha=f)
            bn.running_var.mul_(1 - f).add_((v * n / (n - 1)).float(), alpha=f)
        mean, var = m.float(), v.float()
    else:
        mean, var = bn.running_mean, bn.running_var
    y = NormAct.apply(x, bn.weight, bn.bias, act.scale if quantise else None, mean, var, bn.eps, act.top)
    if bn.training and not quantise:
        act.observe(y)
    return y
