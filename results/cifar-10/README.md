<!-- Written by scripts/pages.py. Do not edit. -->
# CIFAR-10: every implementation, all test pictures

[![cifar-10](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml?query=branch%3Amain) &nbsp; tag `cifar-10` &nbsp;·&nbsp; [all datasets](../README.md) &nbsp;·&nbsp; [how to repeat it](../../docs/19-reproduce.md)

Animals and vehicles, 32 × 32 pixels in colour: the first dataset with real photographs. The numbers on this page belong to the 10,000 test pictures, which no training has seen.

```bash
python reproduce.py cifar-10        # runs all of this again and compares, byte for byte
```

![CIFAR-10: pictures and answers, confusions, accuracy against speed](../../figures/results/dataset_cifar10.png)

## Accuracy

| mode | network | products | right, of 10,000 | accuracy | 95 % interval | clocks per picture | pictures per second at 100 MHz |
|---|---|---:|---:|---:|---:|---:|---:|
| `eco` | width 0.5, 16 × 16 pixels | 1.49 M | 7,554 | **75.54 %** | 74.69 to 76.37 % | 7,593 | 13,170 |
| `fast` | width 0.5, 24 × 24 pixels | 3.36 M | 8,129 | **81.29 %** | 80.51 to 82.04 % | 15,873 | 6,300 |
| `balanced` | width 0.75, 24 × 24 pixels | 6.96 M | 8,465 | **84.65 %** | 83.93 to 85.34 % | 28,132 | 3,555 |
| `accurate` | width 1, 32 × 32 pixels | 21.15 M | 8,962 | **89.62 %** | 89.01 to 90.20 % | 81,449 | 1,228 |
| `auto` | `fast`, and `accurate` for 44 % of the pictures |  | 8,925 | **89.25 %** | 88.63 to 89.84 % | 52,036 | 1,922 |

`auto` asks `fast` first, and `accurate` as well when the confidence stays below 0.8. There is no `stream` here: the design with one circuit per layer has room for small networks only, and two hundred classes need a large one.

## The same integers everywhere

The tables say how many test pictures an implementation has worked on. For every one of them the sums of all 10 classes are equal to the reference, so the answers are, too:
**0 implementations, 0 sums compared, 0 differ.**

### On the processor (PS)

| implementation | code | `eco` | `fast` | `balanced` | `accurate` |
|---|---|---:|---:|---:|---:|

### In the logic (PL)

| implementation | code | `eco` | `fast` | `balanced` | `accurate` |
|---|---|---:|---:|---:|---:|

The Verilog is simulated with Verilator, clock by clock. The C++ for Vitis HLS runs as C simulation, once with plain integers and once with AMD's own `ap_int`; no synthesis report of it exists yet ([`hls/`](../../hls/README.md)).

### Both together (PS + PL)

The [program of the board](../../pynq/smartcam.py) sends the pictures through registers, DRAM and DMA of a simulated PYNQ-Z2, with each of the accelerators behind it:

| implementation | code | `eco` | `fast` | `balanced` | `accurate` |
|---|---|---:|---:|---:|---:|

### The bits in the files

The switches in the bitstreams, read back into gates and simulated with the same driver ([Section 12.4](../../docs/12-verification.md#124-the-bits-themselves)):

| file | design | modes | sums compared | differ |
|---|---|---|---:|---:|
| [`smartcam.bit`](../../overlay) | multi-mode engine | `eco`, `fast`, `balanced`, `accurate` | 240 | 0 |

## Clocks per picture

| design | `eco` | `fast` | `balanced` | `accurate` |
|---|---:|---:|---:|---:|
| [multi-mode engine](../../rtl/cam_core.v) | 7,593<br>13,170 per second | 15,873<br>6,300 per second | 28,132<br>3,555 per second | 81,449<br>1,228 per second |
| [one multiplier](../../rtl/cam_serial.v) | 1,518,419<br>66 per second | 3,416,099<br>29 per second | 7,036,835<br>14 per second | 21,305,875<br>5 per second |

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

A training gives slightly different weights on another machine, because floating-point sums depend on their order. Everything behind the weights is made of integers and gives the same bits everywhere.
