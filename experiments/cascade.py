"""The adaptive mode: a fast profile answers, and a more accurate one is asked only when the confidence is low.

    python experiments/cascade.py mnist fashion cifar10 tinyimagenet

All profiles classify the complete test set once (C++ engine, the integers of the chip). Then every chain of profiles and every limit is a matter of
counting: accuracy against mean clocks per picture. Switching costs nothing in the logic, so the clocks of the stages simply add up.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camnet import data
from camnet.clocks import frame_clocks
from camnet.engine import Engine
from camnet.integers import WEIGHTS, Network
from camnet.nets import MODES, TASKS

LIMITS = [0, .1, .15, .2, .25, .3, .4, .5, .6, .7, .75, .8, .85, .9, .95, 1.01]


def answers(net, d):
    """Per profile: hit or miss, confidence, clocks."""
    e, out = Engine(net), {}
    for name, p in net.profiles.items():
        sums = e(name, data.resize(d.x_test, p.size))
        z = sums * net.logit[name]
        z = np.exp(z - z.max(1, keepdims=True))
        out[name] = sums.argmax(1) == d.y_test, (z / z.sum(1, keepdims=True)).max(1), frame_clocks(p)[0]
    return out


def chain(results, names, limit):
    """(accuracy, mean clocks, share of the pictures that every stage sees)"""
    hit, _, clocks = results[names[0]]
    hit, spent, open_ = hit.copy(), np.full(len(hit), float(clocks)), np.ones(len(hit), bool)
    seen = [1.0]
    for before, now in zip(names, names[1:]):
        open_ &= results[before][1] < limit
        hit[open_] = results[now][0][open_]
        spent[open_] += results[now][2]
        seen.append(float(open_.mean()))
    return float(hit.mean()), float(spent.mean()), seen


def calibration(results, bins=10):
    """Is a confidence of 80 % right in 80 % of the cases?"""
    out = {}
    for name, (hit, conf, _) in results.items():
        k = np.clip((conf * bins).astype(int), 0, bins - 1)
        rows = [dict(confidence=float(conf[k == b].mean()), accuracy=float(hit[k == b].mean()), share=float((k == b).mean())) for b in range(bins) if (k == b).any()]
        out[name] = dict(bins=rows, error=float(sum(r["share"] * abs(r["confidence"] - r["accuracy"]) for r in rows)))
    return out


if __name__ == "__main__":
    for task in sys.argv[1:]:
        net = Network.load(WEIGHTS / f"{task}.npz")
        r = answers(net, data.load(task, "test"))
        single = {n: dict(accuracy=float(h.mean()), clocks=c) for n, (h, _, c) in r.items()}
        modes = list(dict.fromkeys(MODES[task].values()))
        chains = [list(c) for k in (2, 3) for c in combinations(modes, k)]
        curves = {" > ".join(c): [dict(zip(("limit", "accuracy", "clocks", "seen"), (l, *chain(r, c, l)))) for l in LIMITS] for c in chains}
        out = dict(data=TASKS[task]["tag"], task=task, modes=MODES[task], single=single, chains=curves, calibration=calibration(r))
        (ROOT / "results" / f"cascade_{task}.json").write_text(json.dumps(out, indent=1) + "\n")
        a, f = MODES[task]["accurate"], MODES[task]["fast"]
        c = next(x for x in curves[f"{f} > {a}"] if x["limit"] == 0.8)
        print(f"{task}: {f} {100 * single[f]['accuracy']:.2f} % in {single[f]['clocks']:,} clocks, {a} {100 * single[a]['accuracy']:.2f} % in {single[a]['clocks']:,}; "
              f"chain at 0.8: {100 * c['accuracy']:.2f} % in {c['clocks']:,.0f} clocks, {100 * c['seen'][1]:.0f} % of the pictures need the second stage", flush=True)
