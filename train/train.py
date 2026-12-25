"""Train a supernet, or one stand-alone profile, and write the checkpoint.

    python train/train.py cifar10 --epochs 50 --quantised 8              # all profiles with shared weights
    python train/train.py cifar10 --only w25_r32 --epochs 50             # one network of its own, for comparison
    python train/train.py cifar10 --resume build/train/cifar10.pt --bits 4 --epochs 0 --quantised 10 --tag w4
    python train/train.py mnist --only w25_r32 --bits 4 --everything --tag stream   # four bits throughout
    python train/train.py mnist --epochs 8 --quantised 3 --sturdy --tag sturdy      # half of the pictures darker, paler, blurred or noisy

Every step trains the largest profile on the labels and a few others on the answers of the largest one: the smallest, and two at random.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from camnet import data, synthetic
from supernet import SuperNet, resize

ROOT = Path(__file__).resolve().parents[1]


class Loader:
    """Batches with random shifts, mirrored pictures (not for digits) and one grey square. The shapes need none of this: there are new ones in every epoch."""

    def __init__(self, x, y, name, batch, seed, sturdy=False):
        self.sturdy = sturdy
        self.x, self.y, self.batch = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(y), batch
        self.mirror, self.shift = name != "mnist", dict(mnist=3, fashion=2, cifar10=4, tinyimagenet=8, shapes=0)[name]
        self.hole = 0 if name in ("mnist", "shapes") else x.shape[1] // 4
        self.epoch = 0 if name == "shapes" else None
        self.g = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.x) // self.batch

    def __iter__(self):
        if self.epoch is not None:
            x, y, _ = synthetic.shapes(len(self.x), "train", first=self.epoch * len(self.x))
            self.x, self.y, self.epoch = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(y), self.epoch + 1
        order, g = torch.randperm(len(self.x), generator=self.g), self.g
        n, s = self.x.shape[-1], self.shift
        for k in range(len(self)):
            i = order[k * self.batch:(k + 1) * self.batch]
            b = len(i)
            dy, dx = torch.randint(-s, s + 1, (2, b), generator=g)
            flip = torch.rand(b, generator=g) < 0.5 if self.mirror else torch.zeros(b, dtype=torch.bool)
            rows, cols = torch.arange(n)[None] + dy[:, None], torch.arange(n)[None] + dx[:, None]
            cols = torch.where(flip[:, None], cols.flip(1), cols)
            inside = ((rows >= 0) & (rows < n))[:, :, None] & ((cols >= 0) & (cols < n))[:, None]
            x = self.x[i].permute(0, 2, 3, 1)[torch.arange(b)[:, None, None], rows.clamp(0, n - 1)[:, :, None], cols.clamp(0, n - 1)[:, None]].permute(0, 3, 1, 2)
            x = x.float() / 255 * inside[:, None]
            if self.hole:
                cy, cx = torch.randint(0, n, (2, b), generator=g)
                a = torch.arange(n)
                hole = ((a[None] - cy[:, None]).abs() < self.hole // 2)[:, :, None] & ((a[None] - cx[:, None]).abs() < self.hole // 2)[:, None]
                x = x.masked_fill(hole[:, None], 0.5)
            if self.sturdy:
                x = self.disturbed(x)
            yield x.contiguous(memory_format=torch.channels_last), self.y[i]

    def disturbed(self, x):
        """One half of the pictures as they are, the other half darker, paler, out of focus or noisy, an eighth each (docs/16-synthetic.md, section 16.8)."""
        b, g = len(x), self.g
        what, much = torch.randint(0, 8, (b,), generator=g), torch.rand(b, generator=g)[:, None, None, None]
        x = x.clone()
        for k, f in enumerate((lambda p, m: p * (1 - 0.9 * m), lambda p, m: (1 - 0.8 * m) * p + 0.8 * m * p.mean((1, 2, 3), keepdim=True), self.blurred,
                               lambda p, m: (p + 0.25 * m * torch.randn(p.shape, generator=g)).clamp(0, 1))):
            at = what == k
            if at.any():
                x[at] = f(x[at], much[at])
        return (x * 255).round() / 255                                # a camera delivers bytes

    @staticmethod
    def blurred(x, much):
        """Gaussian blur of 0 to 2 pixels, another width for every picture."""
        n, c = x.shape[:2]
        at = torch.arange(-5, 6).float()
        w = torch.exp(-0.5 * (at[None] / (2 * much.view(n, 1)).clamp(min=0.05)) ** 2)
        w = (w / w.sum(1, keepdim=True)).repeat_interleave(c, 0)
        for shape, pad in (((n * c, 1, 11, 1), (0, 0, 5, 5)), ((n * c, 1, 1, 11), (5, 5, 0, 0))):
            x = F.conv2d(F.pad(x.reshape(1, n * c, *x.shape[2:]), pad, mode="replicate"), w.view(shape), groups=n * c).view(n, c, *x.shape[2:])
        return x


@torch.no_grad()
def evaluate(net, x, y, p, batch=500):
    net.eval()
    w, hit = net.weights(), 0
    x = data.resize(x, p.size) if x.shape[1] != p.size else x
    for k in range(0, len(x), batch):
        b = torch.from_numpy(x[k:k + batch]).permute(0, 3, 1, 2).float().div(255).contiguous(memory_format=torch.channels_last)
        hit += (net(b, p, w).argmax(1).numpy() == y[k:k + batch]).sum()
    net.train()
    return hit / len(x)


@torch.no_grad()
def settle(net, loader, batches):
    """Statistics of every normalisation from fresh batches: a plain mean instead of a moving one."""
    old = {}
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            old[m], m.momentum = m.momentum, None
            m.reset_running_stats()
    net.train()
    w = net.weights()
    for k, (x, _) in enumerate(loader):
        if k == batches:
            break
        for p in net.profiles:
            net(resize(x, p.size), p, w)
    for m, v in old.items():
        m.momentum = v


def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    d = data.load(a.task)
    net = SuperNet(a.task, a.only).to(memory_format=torch.channels_last)
    if a.resume:
        net.load_state_dict(torch.load(a.resume, weights_only=False)["state"])
    loader = Loader(d.x_train, d.y_train, a.task, a.batch, a.seed, a.sturdy)
    out = ROOT / "build" / "train" / f"{a.task}{'_' + a.tag if a.tag else ''}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    log = []

    def phase(epochs, lr, name):
        conv = [p for n, p in net.named_parameters() if n.startswith(("pw.", "fc")) and not n.startswith("fc_bias")]
        ids = {id(p) for p in conv}
        rest = [p for p in net.parameters() if id(p) not in ids]
        opt = torch.optim.SGD([dict(params=conv, weight_decay=a.decay), dict(params=rest, weight_decay=0.0)], lr=lr, momentum=0.9, nesterov=True)
        steps, k = epochs * len(loader), 0
        warm = min(len(loader), steps // 10)
        biggest, smallest = net.profiles[0], net.profiles[-1]
        for e in range(epochs):
            t, total, seen, hit = time.time(), 0.0, 0, 0
            for x, y in loader:
                f = (k + 1) / warm if k < warm else 0.5 + 0.5 * math.cos(math.pi * (k - warm) / max(1, steps - warm))
                for g in opt.param_groups:
                    g["lr"] = lr * f
                w = net.weights()
                z = net(x, biggest, w)
                loss = F.cross_entropy(z, y, label_smoothing=a.smooth)
                total, hit, seen = total + loss.item() * len(y), hit + int((z.argmax(1) == y).sum()), seen + len(y)
                if len(net.profiles) > 1:
                    soft = z.detach().softmax(1)
                    middle = net.profiles[1:-1]
                    chosen = [smallest] + [middle[i] for i in rng.choice(len(middle), min(a.others, len(middle)), replace=False)]
                    small = {}
                    for p in chosen:
                        if p.size not in small:
                            small[p.size] = resize(x, p.size).contiguous(memory_format=torch.channels_last)
                        loss = loss - (soft * F.log_softmax(net(small[p.size], p, w), 1)).sum(1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                net.keep_signs()
                k += 1
                if a.limit and k % len(loader) == a.limit:
                    break
            last = e == epochs - 1
            row = dict(phase=name, epoch=e + 1, loss=total / seen, train=hit / seen, seconds=time.time() - t)
            if last or (e + 1) % a.check == 0:
                for p in (net.profiles if last else [biggest, smallest]):
                    row[p.name] = float(evaluate(net, d.x_test, d.y_test, p))
            log.append(row)
            print(json.dumps({q: round(v, 4) if isinstance(v, float) else v for q, v in row.items()}), flush=True)
            torch.save(dict(state=net.state_dict(), task=a.task, only=a.only, bits=net.bits, dw_bits=net.dw_bits, top=net.top, quantise=net.quantise, log=log, args=vars(a)), out)

    def finish(name):
        settle(net, loader, 60)
        acc = {p.name: float(evaluate(net, d.x_test, d.y_test, p)) for p in net.profiles}
        log.append(dict(phase=name, **acc))
        print(name, " ".join(f"{k} {100 * v:.2f}" for k, v in acc.items()), flush=True)
        torch.save(dict(state=net.state_dict(), task=a.task, only=a.only, bits=net.bits, dw_bits=net.dw_bits, top=net.top, quantise=net.quantise, log=log, args=vars(a)), out)

    if a.epochs:
        phase(a.epochs, a.lr, "float")
        finish("float, statistics settled")
        torch.save(torch.load(out, weights_only=False), out.with_name(out.stem + "_float.pt"))
    if a.quantised:
        if a.everything:                                               # weights and activations of all layers, for the design with one circuit per layer
            net.start_quantisation([a.bits] * len(net.pw), a.bits, 2 ** a.bits - 1)
        else:
            net.start_quantisation([8] + [a.bits] * (len(net.pw) - 1))   # the first layer and the depthwise weights keep eight bits
        phase(a.quantised, a.lr_quantised, "integers")
        finish("integers, statistics settled")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task")
    ap.add_argument("--only", nargs="+", help="names of profiles; default: all")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--quantised", type=int, default=8, help="epochs of quantisation-aware training")
    ap.add_argument("--sturdy", action="store_true", help="disturb half of the training pictures: light, contrast, focus, noise")
    ap.add_argument("--bits", type=int, default=8, help="bits of the pointwise weights behind the first layer")
    ap.add_argument("--everything", action="store_true", help="--bits also for the first layer, the depthwise weights and the activations")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--lr-quantised", type=float, default=0.01)
    ap.add_argument("--decay", type=float, default=5e-4)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--others", type=int, default=2, help="profiles per step besides the largest and the smallest")
    ap.add_argument("--check", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="steps per epoch, for a quick test")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--resume")
    ap.add_argument("--tag", default="")
    run(ap.parse_args())
