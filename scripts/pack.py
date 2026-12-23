"""Everything that a PYNQ-Z2 needs, in one file: the bitstreams, the networks, the programs, the notebooks. For the releases of this repository.

    python scripts/pack.py 1.0.0              # build/smartcam-1.0.0-pynq-z2.zip
"""
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("camnet/", "demo/", "pynq/", "ps/", "weights/", "LICENSE", "requirements.txt", "docs/14-board.md", "docs/17-your-classes.md")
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


def main():
    version = sys.argv[1].lstrip("v")
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.split("\n")
    keep = [f for f in files if f.startswith(FOLDERS) or (f.startswith("overlay/") and f.endswith((".bit", ".hwh", "SHA256SUMS")))]
    out = ROOT / "build" / f"smartcam-{version}-pynq-z2.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(keep):
            z.write(ROOT / f, f"smartcam/{f}")
        z.writestr("smartcam/START.txt", START.format(version=version))
    print(f"{out.relative_to(ROOT)}: {len(keep) + 1} files, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
