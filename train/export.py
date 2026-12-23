"""Checkpoint of the training -> integer network in weights/, with its accuracy on the test pictures.

    python train/export.py build/train/cifar10.pt [weights/cifar10.npz]

The course of the training goes to results/training_<name>.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from camnet.integers import WEIGHTS, Network, fold
from camnet.nets import TASKS
from supernet import SuperNet, weight_scale


@torch.no_grad()
def integers(net):
    """Integer weights (shared) and folded normalisations (per profile)."""
    f = lambda t: t.detach().double().numpy()
    sd = [weight_scale(w, net.dw_bits) for w in net.dw]
    sp = [weight_scale(w, b) for w, b in zip(net.pw, net.bits)]
    sf = float(net.fc.abs().max() / 127)
    q = lambda w, s, b: np.clip(np.rint((w / s.view(-1, *[1] * (w.dim() - 1))).flatten(1).numpy()), -(2 ** (b - 1) - 1), 2 ** (b - 1) - 1).astype(np.int8)
    dw, pw = [q(w, s, net.dw_bits) for w, s in zip(net.dw, sd)], [q(w, s, b) for w, s, b in zip(net.pw, sp, net.bits)]
    fc = np.rint(net.fc.numpy() / sf).astype(np.int8)
    own, bias, logit = {}, {}, {}
    for p in net.profiles:
        sx, out = 1 / 255, []
        for i, (l, n) in enumerate(zip(p.layers(), net.norms[p.name])):
            row = ()
            for bn, act, s in ((n.bn_dw, n.act_dw, sd[i][:l.inputs]), (n.bn_pw, n.act_pw, sp[i][:l.outputs])):
                sw, sy, dev = f(s), float(act.scale.exp()), np.sqrt(f(bn.running_var) + bn.eps)
                gain = f(bn.weight) / dev
                row += fold(sw * sx * gain / sy, (f(bn.bias) / gain - f(bn.running_mean)) / (sw * sx))
                sx = sy
            out.append(row)
        own[p.name] = out
        px = p.layers()[-1].out_size ** 2
        logit[p.name] = sf * sx / px
        bias[p.name] = np.rint(f(net.fc_bias[p.name]) / logit[p.name]).astype(np.int32)
    return Network(net.task, dw, pw, fc, net.bits, own, bias, logit, top=net.top)


def load_checkpoint(path):
    c = torch.load(path, weights_only=False)
    net = SuperNet(c["task"], c["only"])
    net.load_state_dict(c["state"])
    net.set_precision(c["bits"], c.get("dw_bits", 8), c.get("top", 255), c["quantise"])
    net.eval()
    return net, c


if __name__ == "__main__":
    net, c = load_checkpoint(sys.argv[1])
    assert net.quantise, "this checkpoint has not seen quantisation-aware training"
    n = integers(net)
    print(f"largest sum {n.check():,} of {1 << 24:,}")
    n.accuracy = {"training": {k: v for k, v in c["log"][-1].items() if k != "phase"}}
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else WEIGHTS / f"{Path(sys.argv[1]).stem}.npz"
    n.save(out)
    print(out, f"{out.stat().st_size / 1e3:.0f} KB")
    args = {k: v for k, v in c["args"].items() if k not in ("resume", "threads", "check", "limit")}
    (Path(__file__).resolve().parents[1] / "results" / f"training_{out.stem}.json").write_text(json.dumps(dict(data=TASKS[c["task"]]["tag"], settings=args, log=c["log"]), indent=1) + "\n")
