"""The model file of the processor engine (ps/): shared weights, then what belongs to each profile. Little endian, 32-bit numbers, weights as bytes.

    python -m camnet.export_ps cifar10 build/ps/cifar10.bin
"""
import sys
from pathlib import Path

import numpy as np

from .integers import Network


def model_bytes(net):
    u = lambda *v: np.array(v, np.uint32).tobytes()
    i = lambda a: np.asarray(a, np.int32).tobytes()
    full = [(d.shape[0], p.shape[0]) for d, p in zip(net.dw, net.pw)]
    out = [b"CAMN", u(1, len(full), len(net.own), net.colours, net.fc.shape[0])]
    for (ci, co), l in zip(full, next(iter(net.profiles.values())).layers()):
        out.append(u(ci, co, l.stride))
    for d, p in zip(net.dw, net.pw):
        out += [d.astype(np.int8).tobytes(), p.astype(np.int8).tobytes()]
    out.append(net.fc.astype(np.int8).tobytes())
    out.append(b"\0" * (-sum(map(len, out)) % 4))
    for n, own in net.own.items():
        prof = net.profiles[n]
        out += [n.encode().ljust(16, b"\0"), u(prof.size)]
        for l, o in zip(prof.layers(), own):
            out.append(u(l.inputs, l.outputs))
            out += [i(a) for a in o]
        out.append(i(net.bias[n]))
    return b"".join(out)


def write(net, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(model_bytes(net))
    return path


if __name__ == "__main__":
    write(Network.load(sys.argv[1]), sys.argv[2])
