"""A dataset through the camera: accuracy, times, frame rate, per mode.

    from measure import measure, show
    rows = [measure(cam, "mnist", mode, images=1000) for mode in cam.modes["mnist"]]
    show(rows)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camnet import data

_sets = {}


def test_set(task):
    if task not in _sets:
        _sets[task] = data.load(task, "test")
    return _sets[task]


def measure(cam, task, mode, images=1000, processor=None, batch=50):
    """Two runs over the same pictures: one by one, as a camera delivers them, and in transfers of `batch` pictures, which shows what the logic can do.

    processor: a second SmartCamera without the logic; its answers are timed on up to 100 pictures and compared.
    """
    d = test_set(task)
    n = min(images, len(d.x_test))
    cam.select(task, mode)
    net, name = cam.nets[task], cam.profile
    hit, prepare, answer, clocks, sums = 0, 0.0, 0.0, 0, []
    for i in range(n):
        t0 = time.perf_counter()
        x = cam.prepare(d.x_test[i])
        t1 = time.perf_counter()
        s, best = cam.logic.run(task, name, x)
        t2 = time.perf_counter()
        prepare, answer, clocks = prepare + t1 - t0, answer + t2 - t1, clocks + cam.logic.clocks
        hit += best == d.y_test[i]
        sums.append(s)
    out = dict(task=task, mode=mode, profile=name, images=n, accuracy=100 * hit / n, prepare_ms=1e3 * prepare / n, answer_ms=1e3 * answer / n,
               logic_ms=clocks / n / cam.logic.mhz / 1e3 if cam.logic.mhz else None, clocks=clocks / n, macs=net.profiles[name].macs)
    x = data.resize(d.x_test[:min(n, 10 * batch)], cam.size)
    same, t = True, time.perf_counter()
    for k in range(0, len(x), batch):
        same &= bool((cam.logic.run_batch(task, name, x[k:k + batch]) == np.array(sums[k:k + batch])).all())
    out.update(batch_per_second=len(x) / (time.perf_counter() - t), batch_identical=same)
    if processor:
        processor.select(task, mode)
        m, same, t = min(n, 100), True, 0.0
        for i in range(m):
            x = processor.prepare(d.x_test[i])
            t0 = time.perf_counter()
            s, _ = processor.logic.run(task, name, x)
            t += time.perf_counter() - t0
            same &= bool((s == sums[i]).all())
        out.update(processor_ms=1e3 * t / m, processor_identical=same)
    return out


def show(rows, simulated=False):
    """Print the rows. In the simulation only clocks and accuracy mean anything, not the times of the processor."""
    ms = lambda v: "-" if v is None or simulated else f"{v:.2f} ms"
    table = [["task", "mode", "profile", "images", "accuracy", "logic", "answer", "prepare", "pictures/s, batch", "processor alone", "same sums"]]
    for r in rows:
        table.append([r["task"], r["mode"], r["profile"], f"{r['images']:,}", f"{r['accuracy']:.2f} %", f"{r['logic_ms']:.3f} ms" if r["logic_ms"] else "-", ms(r["answer_ms"]),
                      ms(r["prepare_ms"]), "-" if simulated else f"{r['batch_per_second']:,.0f}", ms(r.get("processor_ms")),
                      "yes" if r["batch_identical"] and r.get("processor_identical", True) else "NO"])
    width = [max(len(l[i]) for l in table) for i in range(len(table[0]))]
    print("\n".join("  ".join(c.ljust(w) if i < 3 else c.rjust(w) for i, (c, w) in enumerate(zip(l, width))) for l in table))


def save(rows, name):
    path = ROOT / "results" / name
    path.write_text(json.dumps(rows, indent=1) + "\n")
    return path
