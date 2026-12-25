<!-- Written by scripts/pages.py. Do not edit. -->
# MNIST: every implementation, all test pictures

[![mnist](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/mnist.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/mnist.yml?query=branch%3Amain) &nbsp; tag `mnist` &nbsp;·&nbsp; [all datasets](../README.md) &nbsp;·&nbsp; [how to repeat it](../../docs/19-reproduce.md)

Handwritten digits, 28 × 28 grey pixels with a black border of two. The simplest of the four: a good place to start. The numbers on this page belong to the 10,000 test pictures, which no training has seen.

```bash
python reproduce.py mnist        # runs all of this again and compares, byte for byte
```

![MNIST: pictures and answers, confusions, accuracy against speed](../../figures/results/dataset_mnist.png)

## Accuracy

| mode | network | products | right, of 10,000 | accuracy | 95 % interval | clocks per picture | pictures per second at 100 MHz |
|---|---|---:|---:|---:|---:|---:|---:|
| `eco` | width 0.25, 16 × 16 pixels | 0.10 M | 9,789 | **97.89 %** | 97.59 to 98.15 % | 1,678 | 59,595 |
| `fast` | width 0.75, 16 × 16 pixels | 0.47 M | 9,855 | **98.55 %** | 98.30 to 98.77 % | 3,146 | 31,786 |
| `balanced` | width 0.5, 32 × 32 pixels | 0.93 M | 9,894 | **98.94 %** | 98.72 to 99.12 % | 6,872 | 14,552 |
| `accurate` | width 1, 32 × 32 pixels | 3.04 M | 9,948 | **99.48 %** | 99.32 to 99.60 % | 14,584 | 6,857 |
| `auto` | `fast`, and `accurate` for 10 % of the pictures |  | 9,948 | **99.48 %** | 99.32 to 99.60 % | 4,619 | 21,650 |
| `stream` | width 0.25, 32 × 32 pixels, 4 bits | 0.40 M | 9,873 | **98.73 %** | 98.49 to 98.93 % | 1,089 | 91,827 |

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
| [`smartcam_stream.bit`](../../overlay) | one circuit per layer | `stream` | 60 | 0 |
| [`smartcam_serial.bit`](../../overlay) | one multiplier | `eco`, `fast`, `balanced`, `accurate` | 80 | 0 |

## Clocks per picture

| design | `eco` | `fast` | `balanced` | `accurate` | `stream` |
|---|---:|---:|---:|---:|---:|
| [multi-mode engine](../../rtl/cam_core.v) | 1,678<br>59,595 per second | 3,146<br>31,786 per second | 6,872<br>14,552 per second | 14,584<br>6,857 per second |  |
| [one multiplier](../../rtl/cam_serial.v) | 111,409<br>898 per second | 491,825<br>203 per second | 991,729<br>101 per second | 3,119,601<br>32 per second |  |
| [one circuit per layer](../../rtl/cam_stream.v) |  |  |  |  | 1,089<br>91,827 per second |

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

The [artifacts of the last run](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/mnist.yml?query=branch%3Amain) hold the same files, made anew on GitHub's processors, with everything that belongs to MNIST in one folder: networks, sources, test bench, bitstreams, and the sums of all pictures.

## Training

| network | training | command | course |
|---|---|---|---|
| [`weights/mnist.npz`](../../weights) | 8 epochs in floating point, 3 with rounding | `train/train.py mnist --epochs 8 --quantised 3` | [`training_mnist.json`](../training_mnist.json) |
| [`weights/mnist_stream.npz`](../../weights) | 15 epochs in floating point, 12 with rounding | `train/train.py mnist --only w25_r32 --bits 4 --everything --epochs 15 --quantised 12 --lr-quantised 0.02 --tag stream` | [`training_mnist_stream.json`](../training_mnist_stream.json) |

A training gives slightly different weights on another machine, because floating-point sums depend on their order. Everything behind the weights is made of integers and gives the same bits everywhere.
