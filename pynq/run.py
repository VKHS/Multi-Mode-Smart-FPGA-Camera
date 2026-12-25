"""The smart camera from the command line: datasets from simple to medium, or your own pictures.

    python3 pynq/setup_board.py                                 # once
    python3 pynq/run.py mnist                                   # all four modes on 1,000 digits
    python3 pynq/run.py mnist fashion cifar10 --processor       # and the version without the logic next to it
    python3 pynq/run.py tinyimagenet --images 500
    python3 pynq/run.py shapes                                  # computed pictures; docs/16-synthetic.md knows how good the answers can be
    python3 pynq/run.py cifar10 --photos cat.jpg truck.jpg      # your own pictures, every mode
    python3 pynq/run.py mnist --overlay overlay/smartcam_stream.bit         # another design: one circuit per layer; or a bitstream from Vivado

Run it in a terminal of the board's Jupyter page, which is root and has PYNQ's Python environment. Without a board, --simulate runs the same
program on the simulated overlay (Verilator), about a hundred pictures per second.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def networks(overlay):
    """The designs with one circuit per layer have their network in the logic, smartcam_stream_fashion.bit the one for Fashion-MNIST. For all others None."""
    name = Path(overlay).stem.replace("_hls", "")
    if "stream" not in name:
        return None
    from camnet.integers import Network

    task = name.partition("stream_")[2] or "mnist"
    return {task: Network.load(f"{task}_stream")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="+", choices=["mnist", "fashion", "cifar10", "tinyimagenet", "shapes"])
    ap.add_argument("--modes", nargs="+", help="default: all four")
    ap.add_argument("--images", type=int, default=1000)
    ap.add_argument("--photos", nargs="*", default=[])
    ap.add_argument("--processor", action="store_true", help="time the version without the logic as well and compare every sum")
    ap.add_argument("--overlay", default="overlay/smartcam.bit", help="another bitstream (default: overlay/smartcam.bit, the multi-mode engine)")
    ap.add_argument("--mhz", type=float, help="clock of the logic (default: 100, from the .hwh)")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--save", help="file name in results/")
    a = ap.parse_args()
    if a.simulate:
        os.environ["SMARTCAM_SIMULATE"] = "1"
    from measure import measure, save, show
    from smartcam import SmartCamera, open_board

    board, nets = open_board(a.overlay, **({"mhz": a.mhz} if a.mhz and not a.simulate else {})), networks(a.overlay)
    if nets and a.tasks != list(nets):
        sys.exit(f"{Path(a.overlay).name} holds the network for {next(iter(nets))} and no other")
    print(f"{'simulated overlay' if board.simulated else 'PYNQ-Z2'}, logic at {board.mhz:g} MHz")
    rows = []
    # the three smaller networks share the chip; Tiny ImageNet needs the tables for itself, and the computed shapes come alone as well
    single = ("tinyimagenet", "shapes")
    groups = [[t for t in a.tasks if t not in single], *([t] for t in a.tasks if t in single)]
    for tasks in filter(None, groups):
        cam = SmartCamera(board, tasks=tasks, nets=nets)
        alone = SmartCamera(None, tasks=tasks) if a.processor and not nets else None      # four bits: not a network for the processor's engine
        for path in a.photos:
            import numpy as np
            from PIL import Image

            photo = np.asarray(Image.open(path).convert("RGB"))
            for task in tasks:
                for mode in a.modes or cam.modes[task]:
                    print(f"{Path(path).name}: {cam.select(task, mode)(photo)}")
                print(f"{Path(path).name}: {cam.adaptive(photo)}  (adaptive)")
        if not a.photos:
            rows += [measure(cam, task, mode, a.images, alone) for task in tasks for mode in a.modes or cam.modes[task]]
    if rows:
        show(rows, board.simulated)
        if a.save:
            print(f"-> {save(rows, a.save)}")


if __name__ == "__main__":
    main()
