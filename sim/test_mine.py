"""A network with classes of its own in the simulated chip: some photos in every mode, every sum against the reference.

    python sim/test_mine.py mine.npz photos/          # two photos of each class; needs g++ and Verilator
"""
import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pynq")]
os.environ["SMARTCAM_SIMULATE"] = "1"
from camera import brighten
from smartcam import SmartCamera, open_board

from camnet import teach
from camnet.integers import Network, run


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("network")
    ap.add_argument("photos")
    ap.add_argument("--each", type=int, default=2, help="photos of each class")
    a = ap.parse_args()
    net = Network.load(a.network)
    worst = net.check()
    cam, (names, files) = SmartCamera(open_board(), nets={net.task: net}), teach.folder(a.photos)
    print(f"{a.network}: {', '.join(net.about['names'])}; modes {', '.join(cam.modes[net.task])}; largest sum {worst:,} of {1 << 24:,}")
    wrong = n = 0
    for k in range(len(names)):
        for _, f in [v for v in files if v[0] == k][:: max(1, sum(v[0] == k for v in files) // a.each)][: a.each]:
            frame, said = brighten(teach.photo(f)), []
            for mode in cam.modes[net.task]:
                answer = cam.select(mode=mode)(frame)
                x = cam.prepare(frame)
                right = run(net, cam.profile, x[None])[0]
                wrong, n = wrong + int((cam.logic.run(net.task, cam.profile, x)[0] != right).sum()), n + right.size
                said.append(f"{mode} {answer.name} {100 * answer.confidence:.0f} %, {answer.ms['logic']:.2f} ms")
            print(f"  {names[k]}/{Path(f).name}: " + "; ".join(said))
    print(f"{n} sums from the simulated chip compared with the reference, {wrong} wrong")
    return wrong > 0


if __name__ == "__main__":
    sys.exit(main())
