<!-- Written by scripts/pages.py. Do not edit. -->
# Tiny ImageNet: every implementation, all test pictures

[![tiny-imagenet](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/tiny-imagenet.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/tiny-imagenet.yml?query=branch%3Amain) &nbsp; tag `tiny-imagenet` &nbsp;·&nbsp; [all datasets](../README.md) &nbsp;·&nbsp; [how to repeat it](../../docs/19-reproduce.md)

Two hundred classes of ImageNet, 64 × 64 pixels in colour. The hardest of the four for networks of this size. The numbers on this page belong to the 10,000 test pictures, which no training has seen.

```bash
python reproduce.py tiny-imagenet        # runs all of this again and compares, byte for byte
```

![Tiny ImageNet: pictures and answers, confusions, accuracy against speed](../../figures/results/dataset_tinyimagenet.png)

## Accuracy

| mode | network | products | right, of 10,000 | accuracy | 95 % interval | right among the first five | clocks per picture | pictures per second at 100 MHz |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `eco` | width 0.75, 32 × 32 pixels | 3.68 M | 3,248 | **32.48 %** | 31.57 to 33.40 % | 59.60 % | 18,721 | 5,342 |
| `fast` | width 0.75, 48 × 48 pixels | 8.28 M | 3,887 | **38.87 %** | 37.92 to 39.83 % | 65.88 % | 38,848 | 2,574 |
| `balanced` | width 1, 48 × 48 pixels | 13.65 M | 4,218 | **42.18 %** | 41.22 to 43.15 % | 69.54 % | 58,924 | 1,697 |
| `accurate` | width 1, 64 × 64 pixels | 24.26 M | 4,780 | **47.80 %** | 46.82 to 48.78 % | 74.35 % | 102,569 | 975 |
| `auto` | `fast`, and `accurate` for 94 % of the pictures |  | 4,781 | **47.81 %** | 46.83 to 48.79 % |  | 135,058 | 740 |

`auto` asks `fast` first, and `accurate` as well when the confidence stays below 0.8. There is no `stream` here: the design with one circuit per layer has room for small networks only, and two hundred classes need a large one.

## The same integers everywhere

The tables say how many test pictures an implementation has worked on. For every one of them the sums of all 200 classes are equal to the reference, so the answers are, too:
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

The bitstreams were tried with the other datasets; the circuit is the same, only the tables change.

## Clocks per picture

| design | `eco` | `fast` | `balanced` | `accurate` |
|---|---:|---:|---:|---:|
| [multi-mode engine](../../rtl/cam_core.v) | 18,721<br>5,342 per second | 38,848<br>2,574 per second | 58,924<br>1,697 per second | 102,569<br>975 per second |
| [one multiplier](../../rtl/cam_serial.v) | 3,718,263<br>27 per second | 8,365,223<br>12 per second | 13,755,431<br>7 per second | 24,453,559<br>4 per second |

At 100 MHz, the clock of all overlays in [`overlay/`](../../overlay/README.md).

## Files

| file | content |
|---|---|
| [`predictions.csv`](predictions.csv) | all 10,000 test pictures: label, answer and confidence of every mode |
| [`classes.csv`](classes.csv) | every class: right answers, and how often the class was the answer |
| [`layers.csv`](layers.csv) | every layer: sizes, products, clocks, and the SHA-256 of its map for the first test picture. Whoever writes another version can find the first layer that differs |
| [`implementations.csv`](implementations.csv) | the tables above, with the number of right answers and the clocks of each run |
| [`summary.json`](summary.json) | SHA-256 of the test pictures, of the weights, and of all sums of each mode |

The [artifacts of the last run](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/tiny-imagenet.yml?query=branch%3Amain) hold the same files, made anew on GitHub's processors, with everything that belongs to Tiny ImageNet in one folder: networks, sources, test bench, bitstreams, and the sums of all pictures.

## Training

| network | training | command | course |
|---|---|---|---|
| [`weights/tinyimagenet.npz`](../../weights) | 18 epochs in floating point, 3 with rounding | `train/train.py tinyimagenet --epochs 18 --quantised 3 --others 1` | [`training_tinyimagenet.json`](../training_tinyimagenet.json) |

A training gives slightly different weights on another machine, because floating-point sums depend on their order. Everything behind the weights is made of integers and gives the same bits everywhere.
