"""The same network in plain Python and in NumPy, for the profile of the processor (experiments/ps_profile.py runs this file with the Python of an ARM system).

    python3 ps/profile/python_versions.py loops N          # N pointwise results of 32 inputs and N depthwise results, in nested loops
    python3 ps/profile/python_versions.py numpy model.npz profile N
    python3 ps/profile/python_versions.py prepare SIZE COLOURS N              # N frames of 640 x 480 pixels -> squares of SIZE, as the camera does it
    python3 ps/profile/python_versions.py live digit N                        # what pynq/camera.py does to a frame before that: digit, garment, photo, dark, wall
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def loops(n):
    """What one multiply-accumulate costs in the interpreter: lists, no NumPy."""
    w = [[(7 * i + o) % 255 - 127 for i in range(32)] for o in range(32)]
    x = [(13 * i) % 256 for i in range(32)]
    y = []
    for o in range(n):
        row, a = w[o % 32], 0
        for i in range(32):
            a += row[i] * x[i]
        t = ((a + 1234) * 70000) >> 25
        y.append(0 if t < 0 else 255 if t > 255 else t)
    return y


def main():
    if sys.argv[1] == "processor":                                          # the folder of the compiled library, see camnet/engine.py
        from camnet.engine import processor

        print(processor())
        return
    if sys.argv[1] == "loops":
        loops(int(sys.argv[2]))
        return
    import numpy as np

    if sys.argv[1] == "prepare":
        from types import SimpleNamespace

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pynq"))
        from smartcam import SmartCamera

        size, colours, n = map(int, sys.argv[2:5])
        frame = np.random.default_rng(0).integers(0, 256, (480, 640, 3), np.uint8)
        cam = SimpleNamespace(nets={"x": SimpleNamespace(colours=colours)}, task="x", size=size)
        for _ in range(n):
            SmartCamera.prepare(cam, frame)
        return

    if sys.argv[1] == "live":
        for folder in ("pynq", "demo"):
            sys.path.insert(0, str(Path(__file__).resolve().parents[2] / folder))
        import camera
        from scenes import scene

        film, k, task = dict(digit=("digits", 2, "mnist"), garment=("belt", 6, "fashion"), photo=("dusk", 0, "cifar10"), dark=("dusk", 9, "cifar10"), wall=("dusk", 9, "cifar10"))[sys.argv[2]]
        frame = scene(film, 4).picture(k)
        for _ in range(int(sys.argv[3])):
            camera.brighten(frame) if sys.argv[2] == "wall" else camera.like_the_dataset(frame, task)
        return

    from camnet.integers import Network, run

    net = Network.load(sys.argv[2])
    p = net.profiles[sys.argv[3]]
    x = np.random.default_rng(0).integers(0, 256, (1, p.size, p.size, net.colours), np.uint8)
    for _ in range(int(sys.argv[4])):
        run(net, sys.argv[3], x)


main()
