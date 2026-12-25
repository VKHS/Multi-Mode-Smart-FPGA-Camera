# Taking part

A report from a real board, a question that the chapters leave open, a network with your own things, a faster circuit: all of it helps.

## Ready in two minutes

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/VKHS/Multi-Mode-Smart-FPGA-Camera) gives you a machine in the browser with everything installed. On your own PC with Ubuntu:

```bash
git clone https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera && cd Multi-Mode-Smart-FPGA-Camera
pip install -r requirements.txt && sudo apt-get install -y g++ verilator
python pynq/smoke.py --simulate          # does everything work? No board and no download needed
```

## Good first steps

| | what | where to begin | you need |
|---|---|---|---|
| 1 | **Run the smoke test on a PYNQ-Z2** and send the result. The bitstreams have been simulated down to the gates in the files, but reports from real boards are still missing, so yours is news. | [Chapter 14](docs/14-board.md), then a [board report](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/issues/new?template=board-report.yml) | a board |
| 2 | **The same on a PYNQ-Z1 or an Arty Z7-20.** They carry the same chip in the same package. Does the bitstream run as it is? | the same | such a board |
| 3 | **Teach it something of your own** and tell what you have learned about its limits. | [Chapter 17](docs/17-your-classes.md) | a webcam or a folder of photos |
| 4 | **Synthesis reports of the three HLS designs.** `scripts/amd.sh hls` makes them in one go and puts them into `results/amd/`. No report of Vitis HLS is in this repository yet. | [Chapter 18](docs/18-hls.md#188-to-the-chip) | Vitis HLS |
| 5 | **A third look.** The adaptive mode asks two networks. What do three of them gain, eco, balanced, accurate? | [`experiments/cascade.py`](experiments/cascade.py), [Chapter 9](docs/09-modes.md) | Python |
| 6 | **Networks for real scenes.** Training with disturbed pictures (`--sturdy`) has repaired the MNIST network. What does it do for CIFAR-10? | [Section 16.8](docs/16-synthetic.md#168-real-pictures-computed-disturbances), [`train/`](train/README.md) | Python, some hours of a PC |
| 7 | **Another language** for the main page or the page in the browser. | [`README.md`](README.md), [`web/`](web/README.md) | the language |
| 8 | **A second engine beside the first one.** A fifth of the DSP slices and block memories is free, and so are most look-up tables. What would you do with them? | [Chapter 7](docs/07-strategies.md), [Chapter 8](docs/08-engine.md) | Verilog |
| 9 | **Fold the windows of the chain.** The circuit made for CIFAR-10 computes the right sums but fills more than half of the chip with wide registers, and the open router gives up. Windows that keep their channels in small memories would make it small. | [Section 10.5](docs/10-streaming.md#105-in-colour-the-chain-for-cifar-10), [`rtl/cam_stream.v`](rtl/cam_stream.v) | Verilog |

Something else in mind? [Tell us](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/issues/new?template=idea.yml) before you put many hours into it.

## Which test for which change?

Every version of the arithmetic has to give the integers of [`camnet/integers.py`](camnet/integers.py), every one of them. GitHub runs all tests for a pull request. These are the ones to run at home:

| a change in | test |
|---|---|
| anything | `python -m pytest -q tests` (two minutes) |
| `rtl/` | `python sim/test_rtl.py`, `python sim/test_shapes.py`, `python sim/test_faults.py` |
| `ps/` | `python sim/test_ps.py`; then `web/build.sh` and `python sim/test_web.py`, because the page runs the same C++ |
| `hls/` | `python -m pytest -q tests/test_hls_rules.py`, `python sim/test_hls.py` |
| anything that computes | `python reproduce.py mnist`: a complete test set through every implementation ([Chapter 19](docs/19-reproduce.md)) |
| `pynq/`, `demo/` | `python pynq/smoke.py --simulate`, `python demo/play.py --simulate` |
| `web/` | `python sim/test_web.py`, `python web/build.py && node web/browser.mjs` |
| numbers in the documents | `python scripts/tables.py` writes them from `results/`; nobody types a result by hand |

A test that cannot fail proves nothing. So when you repair something, add the test that would have found it.

## Pull requests

Small ones that do one thing are read first. Say what was wrong or missing, and which test shows the difference.
