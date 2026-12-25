<!-- Written by scripts/pages.py. Do not edit. -->
# CIFAR-10: every implementation, all test pictures

[![cifar-10](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml?query=branch%3Amain) &nbsp; tag `cifar-10` &nbsp;·&nbsp; [all datasets](../README.md) &nbsp;·&nbsp; [how to repeat it](../../docs/19-reproduce.md)

Animals and vehicles, 32 × 32 pixels in colour: the first dataset with real photographs. The numbers on this page belong to the 10,000 test pictures, which no training has seen.

```bash
python reproduce.py cifar-10        # runs all of this again and compares, byte for byte
```

![CIFAR-10: pictures and answers, confusions, accuracy against speed](../../figures/results/dataset_cifar10.png)

## Accuracy

| mode | network | products | right, of 10,000 | right, % | 95 % interval | clocks per picture | per second at 100 MHz |
|---|---|---:|---:|---:|---:|---:|---:|
| `eco` | width 0.5, 16&nbsp;×&nbsp;16 | 1.49 M | 7,554 | **75.54** | 74.69 to 76.37 | 7,593 | 13,170 |
| `fast` | width 0.5, 24&nbsp;×&nbsp;24 | 3.36 M | 8,129 | **81.29** | 80.51 to 82.04 | 15,873 | 6,300 |
| `balanced` | width 0.75, 24&nbsp;×&nbsp;24 | 6.96 M | 8,465 | **84.65** | 83.93 to 85.34 | 28,132 | 3,555 |
| `accurate` | width 1, 32&nbsp;×&nbsp;32 | 21.15 M | 8,962 | **89.62** | 89.01 to 90.20 | 81,449 | 1,228 |
| `auto` | `fast`, and `accurate` for 44 % of the pictures |  | 8,925 | **89.25** | 88.63 to 89.84 | 52,036 | 1,922 |
| `stream` | width 0.25, 32&nbsp;×&nbsp;32, 4 bits | 1.91 M | 8,212 | **82.12** | 81.36 to 82.86 | 4,168 | 23,992 |

`auto` asks `fast` first, and `accurate` as well when the confidence stays below 0.8. `stream` is the design with one circuit per layer; its network has four bits everywhere and was trained on its own.

## The same integers everywhere

The tables say how many test pictures an implementation has worked on. For every one of them the sums of all 10 classes are equal to the reference, so the answers are, too:
**22 implementations, 4,852,800 sums compared, 0 differ.**

### On the processor (PS)

| implementation | code | `eco` | `fast` | `balanced` | `accurate` | `stream` |
|---|---|---:|---:|---:|---:|---:|
| Python, NumPy | [`camnet/integers.py`](../../camnet/integers.py) | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 |
| C++, plain loops, this PC | [`ps/engine.cpp`](../../ps/engine.cpp) | 10,000 | 10,000 | 10,000 | 10,000 |  |
| C++, vectors by hand, this PC | [`ps/engine.cpp`](../../ps/engine.cpp) | 10,000 | 10,000 | 10,000 | 10,000 |  |
| C++, vectors by the compiler, this PC | [`ps/engine.cpp`](../../ps/engine.cpp) | 10,000 | 10,000 | 10,000 | 10,000 |  |
| C++, plain loops, Cortex-A9 in [QEMU](https://www.qemu.org) | [`ps/engine.cpp`](../../ps/engine.cpp) | 10,000 | 10,000 | 10,000 | 10,000 |  |
| C++, vectors by hand, Cortex-A9 in [QEMU](https://www.qemu.org) | [`ps/engine.cpp`](../../ps/engine.cpp) | 10,000 | 10,000 | 10,000 | 10,000 |  |
| C++, vectors by the compiler, Cortex-A9 in [QEMU](https://www.qemu.org) | [`ps/engine.cpp`](../../ps/engine.cpp) | 10,000 | 10,000 | 10,000 | 10,000 |  |

### In the logic (PL)

| implementation | code | `eco` | `fast` | `balanced` | `accurate` | `stream` |
|---|---|---:|---:|---:|---:|---:|
| Verilog, multi-mode engine | [`rtl/cam_core.v`](../../rtl/cam_core.v) | 10,000 | 10,000 | 10,000 | 10,000 |  |
| Verilog, one multiplier | [`rtl/cam_serial.v`](../../rtl/cam_serial.v) | 10,000 | 10,000 | 10,000 | 10,000 |  |
| Verilog, one circuit per layer | [`rtl/cam_stream.v`](../../rtl/cam_stream.v) |  |  |  |  | 10,000 |
| HLS C++ with AMD's ap_int, multi-mode engine | [`hls/smart_cam.cpp`](../../hls/smart_cam.cpp) | 200 | 200 | 200 | 200 |  |
| HLS C++ with AMD's ap_int, one multiplier | [`hls/serial_cam.cpp`](../../hls/serial_cam.cpp) | 50 | 50 | 50 | 50 |  |
| HLS C++, multi-mode engine | [`hls/smart_cam.cpp`](../../hls/smart_cam.cpp) | 10,000 | 10,000 | 10,000 | 10,000 |  |
| HLS C++, one multiplier | [`hls/serial_cam.cpp`](../../hls/serial_cam.cpp) | 10,000 | 10,000 | 10,000 | 10,000 |  |
| HLS C++ with AMD's ap_int, one circuit per layer | [`hls/stream_cam.cpp`](../../hls/stream_cam.cpp) |  |  |  |  | 200 |
| HLS C++, one circuit per layer | [`hls/stream_cam.cpp`](../../hls/stream_cam.cpp) |  |  |  |  | 10,000 |

The Verilog is simulated with Verilator, clock by clock. The C++ for Vitis HLS runs as C simulation, once with plain integers and once with AMD's own `ap_int`; no synthesis report of it exists yet ([`hls/`](../../hls/README.md)).

### Both together (PS + PL)

The [program of the board](../../pynq/smartcam.py) sends the pictures through registers, DRAM and DMA of a simulated PYNQ-Z2, with each of the accelerators behind it:

| implementation | code | `eco` | `fast` | `balanced` | `accurate` | `stream` |
|---|---|---:|---:|---:|---:|---:|
| driver, DMA, HLS C++, multi-mode engine | [`tb/hls_block.sv`](../../tb/hls_block.sv) | 1,000 | 1,000 | 1,000 | 1,000 |  |
| driver, DMA, HLS C++, one multiplier | [`tb/hls_block.sv`](../../tb/hls_block.sv) | 1,000 | 1,000 | 1,000 | 1,000 |  |
| driver, DMA, Verilog, multi-mode engine | [`overlay/rtl/cam_pl.v`](../../overlay/rtl/cam_pl.v) | 1,000 | 1,000 | 1,000 | 1,000 |  |
| driver, DMA, Verilog, one multiplier | [`overlay/rtl/cam_pl.v`](../../overlay/rtl/cam_pl.v) | 20 | 20 | 20 | 20 |  |
| driver, DMA, HLS C++, one circuit per layer | [`tb/hls_block.sv`](../../tb/hls_block.sv) |  |  |  |  | 1,000 |
| driver, DMA, Verilog, one circuit per layer | [`overlay/rtl/cam_pl.v`](../../overlay/rtl/cam_pl.v) |  |  |  |  | 1,000 |

Fewer pictures than 10,000 in a cell mean that a slower simulation stopped there on purpose; they are the first ones of the test set.

### The bits in the files

The switches in the bitstreams, read back into gates and simulated with the same driver ([Section 12.4](../../docs/12-verification.md#124-the-bits-themselves)):

| file | design | modes | sums compared | differ |
|---|---|---|---:|---:|
| [`smartcam.bit`](../../overlay) | multi-mode engine | `eco`, `fast`, `balanced`, `accurate` | 240 | 0 |
| [`smartcam_stream_cifar10.bit`](../../overlay) | one circuit per layer | `stream` | 60 | 0 |

## Clocks per picture

| design | `eco` | `fast` | `balanced` | `accurate` | `stream` |
|---|---:|---:|---:|---:|---:|
| [multi-mode engine](../../rtl/cam_core.v) | 7,593<br>13,170 per second | 15,873<br>6,300 per second | 28,132<br>3,555 per second | 81,449<br>1,228 per second |  |
| [one multiplier](../../rtl/cam_serial.v) | 1,518,419<br>66 per second | 3,416,099<br>29 per second | 7,036,835<br>14 per second | 21,305,875<br>5 per second |  |
| [one circuit per layer](../../rtl/cam_stream.v) |  |  |  |  | 4,168<br>23,992 per second |

At 100 MHz, the clock of all overlays in [`overlay/`](../../overlay/README.md).

## Files

| file | content |
|---|---|
| [`predictions.csv`](predictions.csv) | all 10,000 test pictures: label, answer and confidence of every mode |
| [`classes.csv`](classes.csv) | every class: right answers, and how often the class was the answer |
| [`confusion.csv`](confusion.csv) | which class was taken for which, for every mode |
| [`layers.csv`](layers.csv) | every layer: sizes, products, clocks, and the SHA-256 of its map for the first test picture. Whoever writes another version can find the first layer that differs |
| [`implementations.csv`](implementations.csv) | the tables above, with the number of right answers and the clocks of each run |
| [`summary.json`](summary.json) | SHA-256 of the test pictures, of the weights, and of all sums of each mode |

The [artifacts of the last run](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml?query=branch%3Amain) hold the same files, made anew on GitHub's processors, with everything that belongs to CIFAR-10 in one folder: networks, sources, test bench, bitstreams, and the sums of all pictures.

## Training

| network | training | command | course |
|---|---|---|---|
| [`weights/cifar10.npz`](../../weights) | 36 epochs in floating point, 5 with rounding | `train/train.py cifar10 --epochs 36 --quantised 5` | [`training_cifar10.json`](../training_cifar10.json) |
| [`weights/cifar10_stream.npz`](../../weights) | 60 epochs in floating point, 20 with rounding | `train/train.py cifar10 --only w25_r32 --bits 4 --everything --epochs 60 --quantised 20 --lr-quantised 0.02 --tag stream` | [`training_cifar10_stream.json`](../training_cifar10_stream.json) |

A training gives slightly different weights on another machine, because floating-point sums depend on their order. Everything behind the weights is made of integers and gives the same bits everywhere.
