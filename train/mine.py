"""Your own classes, thoroughly: all layers of a trained network learn on, with the rounding of the chip in the loop.

    python train/mine.py photos/ mine.npz                # photos/<class>/*.jpg, thirty or more pictures of each class; needs PyTorch
    python3 pynq/camera.py --network mine.npz            # on the board; with --simulate on a PC

It starts with what camnet/teach.py has done in seconds: the layers of the Tiny ImageNet network and a new classifier. That integer network is turned back into
floating-point weights and normalisations that compute the same numbers, and from there the training goes on, all four modes together: the accurate one learns
the labels, the others its answers. A fifth of the pictures is kept apart, neighbours together, and both networks are examined with it, in integers, the way
the camera does it. The better one is written to the file, so a lesson that goes wrong does no harm.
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
from camnet import teach
from camnet.data import daylight
from camnet.engine import Engine, prepare
from camnet.integers import Network
from export import integers
from supernet import SuperNet, resize, resize_matrix, weight_scale

ROOM = 96                                                                # side of the stored pictures; the crops for the training come from them


@torch.no_grad()
def awaken(q, x):
    """An integer network -> the floating-point network that computes the same. x: some pictures [n, 3, s, s] from 0 to 1, for the statistics of the sums.

    A filter may have any length and a map any unit, because the normalisation behind it takes them out again. So every filter gets the length one, and every
    map the unit for which its normalisation multiplies with about one: that is where a training is at home. Only the last map is not free, since all
    modes share the classifier behind it.
    """
    net = SuperNet(q.task, list(q.own)).to(memory_format=torch.channels_last)
    for part, ints in ((net.dw, q.dw), (net.pw, q.pw)):
        for w, i in zip(part, ints):
            v = torch.from_numpy(i.astype(np.float32)).view_as(w)
            w.copy_(v / v.flatten(1).norm(dim=1).clamp(min=1).view(-1, 1, 1, 1))
    net.set_precision(q.bits, 8, q.top)
    dw, pw, _ = net.weights()
    one = None
    for p in net.profiles:
        z, step = resize(x, p.size)[:, net.colour], 1 / 255
        for i, (l, n) in enumerate(zip(p.layers(), net.norms[p.name])):
            for bn, act, w, scale, (b, m, s) in ((n.bn_dw, n.act_dw, dw[i][: l.inputs], weight_scale(net.dw[i], 8)[: l.inputs], q.own[p.name][i][:3]),
                                                 (n.bn_pw, n.act_pw, pw[i][: l.outputs, : l.inputs], weight_scale(net.pw[i], q.bits[i])[: l.outputs], q.own[p.name][i][3:])):
                a = F.conv2d(z, w, stride=l.stride, padding=1, groups=l.inputs) if bn is n.bn_dw else F.conv2d(z, w)
                mean, var = a.double().mean((0, 2, 3)), a.double().var((0, 2, 3))
                k = torch.from_numpy(m / 2.0 ** s)                          # result per unit of the sum
                gain, dev = k / (scale.double() * step), (var + bn.eps).sqrt()
                unit = 1 / float((gain * dev).mean())
                if bn is n.bn_pw and i == len(dw) - 1:
                    pixels = q.logit[p.name] * l.out_size ** 2
                    one = one or pixels / unit                              # all modes: value of a unit of the classifier's weights
                    unit = pixels / one
                bn.running_mean.copy_(mean)
                bn.running_var.copy_(var)
                bn.weight.copy_(unit * gain * dev)
                bn.bias.copy_(unit * (torch.from_numpy(b.astype(np.float64)) * k - 0.5) + unit * gain * mean)
                act.scale.fill_(math.log(unit))
                z, step = act(bn.eval()(a), True), unit
    net.fc.copy_(torch.from_numpy(q.fc.astype(np.float32)) * one)
    for p in net.profiles:
        net.fc_bias[p.name].copy_(torch.from_numpy(q.bias[p.name] * q.logit[p.name]))
    return net.train()


class Views:
    """Batches of random views: a square of 70 to 100 % of the picture, mirrored or not, in another light."""

    def __init__(self, x, y, batch, seed, side):
        self.x, self.y, self.batch, self.side, self.g = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(y), batch, side, torch.Generator().manual_seed(seed)

    def __len__(self):
        return max(1, len(self.x) // self.batch)

    def __iter__(self):
        order, g, n = torch.randperm(len(self.x), generator=self.g), self.g, self.x.shape[-1]
        for k in range(len(self)):
            i = order[k * self.batch:(k + 1) * self.batch]
            b, s = len(i), int(torch.randint(math.ceil(0.7 * n), n + 1, (1,), generator=g))
            dy, dx = torch.randint(0, n - s + 1, (2, b), generator=g)
            rows, cols = torch.arange(s)[None] + dy[:, None], torch.arange(s)[None] + dx[:, None]
            cols = torch.where(torch.rand(b, 1, generator=g) < 0.5, cols.flip(1), cols)
            x = self.x[i].permute(0, 2, 3, 1)[torch.arange(b)[:, None, None], rows[:, :, None], cols[:, None]].permute(0, 3, 1, 2).float() / 255
            m = resize_matrix(s, self.side)
            x = torch.einsum("bcyx,vy,ux->bcvu", x, m, m)
            light, contrast, colour = (1 + r * (2 * torch.rand(b, c, 1, 1, generator=g) - 1) for r, c in ((0.25, 1), (0.25, 1), (0.08, 3)))
            middle = x.mean((1, 2, 3), keepdim=True)
            x = ((middle + (x - middle) * contrast) * light * colour).clamp(0, 1)
            yield ((x * 255).round() / 255).contiguous(memory_format=torch.channels_last), self.y[i]


def learn_on(net, views, weight, epochs, lr, decay, smooth, say=print):
    conv = [p for n, p in net.named_parameters() if n.startswith(("dw.", "pw.")) or n == "fc"]
    ids = {id(p) for p in conv}
    opt = torch.optim.SGD([dict(params=conv, weight_decay=decay), dict(params=[p for p in net.parameters() if id(p) not in ids], weight_decay=0.0)], lr=lr, momentum=0.9, nesterov=True)
    steps, k, log = epochs * len(views), 0, []
    for e in range(epochs):
        t, total, hit, seen = time.time(), 0.0, 0, 0
        for x, y in views:
            for g in opt.param_groups:
                g["lr"] = lr * min(1, (k + 1) / max(1, steps // 20)) * (0.5 + 0.5 * math.cos(math.pi * k / steps))
            w, z = net.weights(), {}
            for p in net.profiles:
                z[p.name] = net(resize(x, p.size).contiguous(memory_format=torch.channels_last), p, w)
            first = z[net.profiles[0].name]
            loss = F.cross_entropy(first, y, weight, label_smoothing=smooth)
            total, hit, seen = total + loss.item() * len(y), hit + int((first.argmax(1) == y).sum()), seen + len(y)
            soft = first.detach().softmax(1) * weight[y][:, None] / weight[y].mean()
            for p in net.profiles[1:]:
                loss = loss - (soft * F.log_softmax(z[p.name], 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            net.keep_signs()
            k += 1
        if (e + 1) % max(1, epochs // 40) == 0 or e + 1 == epochs:                  # few pictures make many short epochs
            log.append(dict(epoch=e + 1, loss=total / seen, train=hit / seen, seconds=time.time() - t))
            say(f"epoch {e + 1:3d} of {epochs}: loss {total / seen:.3f}, {100 * hit / seen:.1f} % of the lesson right, {time.time() - t:.1f} s", flush=True)
    return log


def examine(net, small, y):
    """Integers, pictures prepared as the camera does it -> {mode: the answers}."""
    e = Engine(net)
    return {m: e(p, small[m]).argmax(1) for m, p in net.about["modes"].items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", help="a folder with one folder of pictures per class")
    ap.add_argument("network", nargs="?", default="mine.npz", help="the file to write (mine.npz)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=1200, help="at least so many steps, however few the pictures are")
    ap.add_argument("--each", type=int, help="only so many pictures of each class in the lesson, to see what more of them are worth")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--decay", type=float, default=5e-4)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--report", help="write the results as JSON")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    try:
        names, files = teach.folder(a.photos)
    except ValueError as e:
        ap.error(str(e))
    y = np.array([k for k, _ in files])
    rng = np.random.default_rng(a.seed)
    exam = np.zeros(len(y), bool)
    for k in range(len(names)):                                             # a fifth of each class; pictures taken one right after the other stay together
        at = np.flatnonzero(y == k)
        n = max(1, round(0.2 * len(at)))
        exam[at[rng.integers(len(at) - n + 1):][:n]] = True
    if a.each:                                                              # the exam stays the same
        use = np.sort(np.concatenate([np.flatnonzero(exam)] + [rng.permutation(np.flatnonzero((y == k) & ~exam))[: a.each] for k in range(len(names))]))
        files, y, exam = [files[i] for i in use], y[use], exam[use]
    print(f"{len(files)} pictures of {len(names)} classes, {exam.sum()} of them for the exam")

    base, stored, small, lesson = Network.load("tinyimagenet"), [], [], []
    for (_, f), later in zip(files, exam):
        frame = teach.photo(f)
        gain = daylight(frame)
        if later:
            small.append([prepare(frame, base.profiles[p].size, 3, gain) for p in teach.MODES[base.task].values()])
        else:
            stored.append(prepare(frame, ROOM, 3, gain))
            lesson.append(frame if max(frame.shape) <= 600 else stored[-1])
    small = {m: np.stack([s[k] for s in small]) for k, m in enumerate(teach.MODES[base.task])}
    first, _ = teach.learn(base, teach.Eyes(base)(lesson), y[~exam], names)
    before = {m: float((v == y[exam]).mean()) for m, v in examine(first, small, y).items()}
    print("the classifier alone: " + ", ".join(f"{m} {100 * v:.1f} %" for m, v in before.items()), flush=True)

    x, side = np.stack(stored), max(p.size for p in first.profiles.values())
    some = torch.from_numpy(x[rng.permutation(len(x))[:256]]).permute(0, 3, 1, 2).float() / 255
    net = awaken(first, resize(some, side))
    count = np.bincount(y[~exam], minlength=len(names))
    views = Views(x, y[~exam], min(a.batch, len(x)), a.seed, side)
    a.epochs = max(a.epochs, math.ceil(a.steps / len(views)))
    log = learn_on(net, views, torch.tensor(count.mean() / count, dtype=torch.float32), a.epochs, a.lr, a.decay, a.smooth)
    from train import settle

    settle(net, views, 60)
    done = integers(net)
    done.about = first.about
    answers = examine(done, small, y)
    after = {m: float((v == y[exam]).mean()) for m, v in answers.items()}
    print("all layers:           " + ", ".join(f"{m} {100 * v:.1f} %" for m, v in after.items()))
    kept = "layers" if sum(after.values()) >= sum(before.values()) else "classifier"
    if kept == "classifier":
        print("The classifier alone is better, so the file gets that network. More pictures would help.")
        done, answers = first, examine(first, small, y)
    done.accuracy = dict(exam=after if kept == "layers" else before)
    done.check()
    done.save(a.network)
    table = np.zeros((len(names), len(names)), int)
    np.add.at(table, (y[exam], answers["accurate"]), 1)
    if a.report:
        settings = {k: getattr(a, k) for k in ("epochs", "batch", "lr", "decay", "smooth", "seed")}
        Path(a.report).write_text(json.dumps(dict(names=names, pictures=np.bincount(y).tolist(), exam=int(exam.sum()), classifier=before, layers=after, kept=kept,
                                                  confusion=table.tolist(), log=log, settings=settings), indent=1) + "\n")
    print(f"-> {a.network}, for example: python3 pynq/camera.py --network {a.network}")


if __name__ == "__main__":
    main()
