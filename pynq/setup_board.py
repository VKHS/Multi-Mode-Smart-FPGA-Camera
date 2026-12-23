"""Prepare the board once (or a PC for the simulated board).

    python3 pynq/setup_board.py                     # compiles the processor engine, downloads the test pictures of MNIST and Fashion-MNIST (5 MB)
    python3 pynq/setup_board.py cifar10             # more datasets: cifar10 (170 MB), tinyimagenet (237 MB); only the test pictures are kept
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from camnet import data
    from camnet.engine import library

    steps = [("processor engine, C++", lambda: Path(library()._name))]
    for name in ["mnist", "fashion", *sys.argv[1:]]:
        steps.append((f"test pictures of {data.TITLES[name]}", lambda name=name: data.fetch(name, test_only=True)))
    for text, work in steps:
        t = time.time()
        print(f"{text} ...", flush=True)
        path = work()
        print(f"    {path.relative_to(ROOT)}, {path.stat().st_size / 1e6:.1f} MB, {time.time() - t:.0f} s")
    print("Does everything work? python3 pynq/smoke.py")


if __name__ == "__main__":
    main()
