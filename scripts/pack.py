"""Files of this repository, packed for one purpose. For the releases and for the artifacts of the workflows.

    python scripts/pack.py 1.0.0                          # build/smartcam-1.0.0-pynq-z2.zip: everything that a PYNQ-Z2 needs
    python scripts/pack.py --dataset mnist                # build/package/mnist/: everything that belongs to one dataset, and still runs
    python scripts/pack.py --dataset mnist 1.0.0          # the same as build/smartcam-1.0.0-mnist.zip
"""
import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOARD = ("camnet/", "demo/", "pynq/", "ps/", "weights/", "LICENSE", "requirements.txt", "docs/14-board.md", "docs/17-your-classes.md")
START = """Multi-Mode Smart FPGA Camera {version}, the files for the board
https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera

Unpack this folder into /home/xilinx/jupyter_notebooks of a PYNQ-Z2 (image 2.7 or newer). Then, in a terminal of Jupyter:

    cd /home/xilinx/jupyter_notebooks/smartcam
    python3 pynq/smoke.py                      does everything work? The first step that fails names the part
    python3 pynq/camera.py                     live, with a webcam: open http://<address of the board>:8080
    python3 pynq/camera.py --source demo:digits        the same without a webcam
    python3 pynq/camera.py --network mine.npz          with things that you have taught it: docs/17-your-classes.md

The notebooks are in pynq/notebooks. If something does not work: docs/14-board.md has a table of what can go wrong.
How did it go? https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/issues/new?template=board-report.yml
"""
DATASET = """{title}: every implementation, all test pictures
https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera, tag {tag}

    results/{tag}/      the page of the dataset, every single answer, confusions, layers
    sums/               the sums of all classes for all test pictures, one file per mode: int32 [pictures, classes]. These are the numbers that are compared
    first_picture/      the first test picture and its map behind every step of every layer, one file per mode
    camnet/, ps/        the processor's side in Python and C++
    rtl/, hls/          the accelerators in Verilog and in C++ for Vitis HLS
    tb/                 test benches; tb/tb_smartcam.v is plain Verilog for any simulator, with real pictures in tb/vectors/
    overlay/, vivado/   bitstreams for the PYNQ-Z2, and the scripts for Vivado
    pynq/               the program of the board
    weights/            the trained networks

Once more, on your own computer (Ubuntu, or anything with Python 3.10, g++ and Verilator):

    pip install -r requirements.txt
    python reproduce.py {tag}

On a board: python3 pynq/run.py {task} --images 10000 --processor
"""


def tracked():
    return [f for f in subprocess.run(["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.split("\n") if f]


def zipped(folder, out, name):
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(p for p in folder.rglob("*") if p.is_file()):
            z.write(f, f"{name}/{f.relative_to(folder)}")
    print(f"{out.relative_to(ROOT)}: {out.stat().st_size / 1e6:.1f} MB")


def board(version):
    keep = [f for f in tracked() if f.startswith(BOARD) or (f.startswith("overlay/") and f.endswith((".bit", ".hwh", "SHA256SUMS")))]
    out = ROOT / "build" / f"smartcam-{version}-pynq-z2.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(keep):
            z.write(ROOT / f, f"smartcam/{f}")
        z.writestr("smartcam/START.txt", START.format(version=version))
    print(f"{out.relative_to(ROOT)}: {len(keep) + 1} files, {out.stat().st_size / 1e6:.1f} MB")


def dataset(tag, version=None, results=None, report=None):
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from camnet.data import TITLES
    from camnet.integers import run
    from reproduce import TAGS, Case

    task = next(k for k, t in TAGS.items() if t == tag)
    out = ROOT / "build" / "package" / tag
    shutil.rmtree(out, ignore_errors=True)
    folders = ("camnet/", "hls/", "overlay/rtl/", "pynq/", "ps/", "results/%s/" % tag, "rtl/", "sim/", "vivado/", "LICENSE", "requirements", "reproduce.py")
    wanted = re.compile(rf"weights/{task}(_stream)?(_classes)?\.|tb/(?!vectors/)|tb/vectors/{task}_|overlay/smartcam(_serial|_stream{'' if task == 'mnist' else '_' + task})?\.(bit|hwh)$|figures/results/dataset_{task}\.")
    for f in tracked():
        if f.startswith(folders) or wanted.match(f):
            (out / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, out / f)
    if results:                                                         # what this run has found, beside what the repository says
        shutil.copytree(results, out / "this_run", dirs_exist_ok=True)
    if report and Path(report).exists():
        shutil.copy(report, out / "report.txt")
    case = Case(task)
    for folder in ("sums", "first_picture"):
        (out / folder).mkdir()
    for mode, name in case.modes.items():
        np.save(out / "sums" / f"{mode}.npy", case.expected(mode).astype("<i4"))
        trace = []
        run(case.net(mode), name, case.pictures(mode)[:1], trace)
        maps = {f"layer{i // 2 + 1}_{'pointwise' if i % 2 else 'depthwise'}": m[0] for i, m in enumerate(trace)}
        np.savez_compressed(out / "first_picture" / f"{mode}.npz", picture=case.pictures(mode)[0], sums=case.expected(mode)[0], **maps)
    (out / "START.txt").write_text(DATASET.format(title=TITLES[task], tag=tag, task=task))
    print(f"{out.relative_to(ROOT)}/: {sum(1 for p in out.rglob('*') if p.is_file())} files")
    if version:
        zipped(out, ROOT / "build" / f"smartcam-{version}-{tag}.zip", f"smartcam-{tag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("version", nargs="?")
    ap.add_argument("--dataset", choices=["mnist", "fashion-mnist", "cifar-10", "tiny-imagenet"])
    ap.add_argument("--results", help="files of a run to put beside those of the repository")
    ap.add_argument("--report", help="a text to put beside them")
    a = ap.parse_args()
    version = a.version and a.version.lstrip("v")
    if a.dataset:
        dataset(a.dataset, version, a.results, a.report)
    elif version:
        board(version)
    else:
        ap.error("a version, or --dataset")


if __name__ == "__main__":
    main()
