# 13 · Results

All accuracies are those of the integer networks on the complete test sets, 10,000 pictures each. Clocks come from the simulated Verilog, processor times from the model of [Section 6.7](06-processor.md#67-how-the-times-were-obtained). What was not measured is said in [Section 12.5](12-verification.md#125-what-remains-open).

This chapter compares. The numbers of a single dataset, with every answer, the confusions and all implementations, stand on its own page: [MNIST](../results/mnist/README.md), [Fashion-MNIST](../results/fashion-mnist/README.md), [CIFAR-10](../results/cifar-10/README.md), [Tiny ImageNet](../results/tiny-imagenet/README.md).

## 13.1 Accuracy against time

<p align="center"><img src="../figures/results/pareto.png" alt="Right answers against milliseconds per picture in the logic, every profile on the four datasets; the four modes are marked." width="100%"></p>

Every point is a network that the chip can compute at any moment. The grey lines connect the four widths at one input size; the four modes are the points worth having.

<!-- table:accuracy -->
**MNIST**

| input | width 0.25 | width 0.5 | width 0.75 | width 1 |
|---|---:|---:|---:|---:|
| 32 × 32 | 98.20 %, 0.050 ms | 98.94 %, 0.069 ms `balanced` | 99.22 %, 0.106 ms | 99.48 %, 0.146 ms `accurate` |
| 16 × 16 | 97.89 %, 0.017 ms `eco` | 98.19 %, 0.022 ms | 98.55 %, 0.031 ms `fast` | 98.66 %, 0.042 ms |

**Fashion-MNIST**

| input | width 0.25 | width 0.5 | width 0.75 | width 1 |
|---|---:|---:|---:|---:|
| 32 × 32 | 86.96 %, 0.050 ms | 89.52 %, 0.069 ms `balanced` | 91.02 %, 0.106 ms | 92.40 %, 0.146 ms `accurate` |
| 16 × 16 | 86.57 %, 0.017 ms `eco` | 87.40 %, 0.022 ms | 88.59 %, 0.031 ms `fast` | 88.65 %, 0.042 ms |

**CIFAR-10**

| input | width 0.25 | width 0.5 | width 0.75 | width 1 |
|---|---:|---:|---:|---:|
| 32 × 32 | 73.67 %, 0.140 ms | 82.88 %, 0.274 ms | 86.07 %, 0.490 ms | 89.62 %, 0.814 ms `accurate` |
| 24 × 24 | 73.98 %, 0.083 ms | 81.29 %, 0.159 ms `fast` | 84.65 %, 0.281 ms `balanced` | 86.67 %, 0.464 ms |
| 16 × 16 | 71.49 %, 0.042 ms | 75.54 %, 0.076 ms `eco` | 78.13 %, 0.132 ms | 80.00 %, 0.213 ms |

**Tiny ImageNet**

| input | width 0.25 | width 0.5 | width 0.75 | width 1 |
|---|---:|---:|---:|---:|
| 64 × 64 | 26.43 %, 0.244 ms | 33.68 %, 0.409 ms | 40.09 %, 0.670 ms | 47.80 %, 1.026 ms `accurate` |
| 48 × 48 | 27.57 %, 0.147 ms | 32.89 %, 0.241 ms | 38.87 %, 0.388 ms `fast` | 42.18 %, 0.589 ms `balanced` |
| 32 × 32 | 26.62 %, 0.078 ms | 28.49 %, 0.120 ms | 32.48 %, 0.187 ms `eco` | 34.89 %, 0.277 ms |
<!-- end -->

Two observations hold for all four datasets.

**Shrink the picture first, then the network.** No network with a quarter of the width and the full picture lies on the upper edge of the curves. In the same time, a wider network with a smaller picture is better: for CIFAR-10, half the width at 24 × 24 pixels gives 81.3 % where a quarter of the width at 32 × 32 gives 73.7 %. There are two reasons. Narrow networks pay most
for the shared weights ([Section 4.6](04-training.md#46-the-price-of-sharing)), and the engine is less busy with narrow layers ([Section 3.4](03-networks.md#34-what-the-shape-does-to-the-hardware)), so their small number of products does not turn into speed. Whoever counts only products would choose the wrong profiles.

**The modes are worth more, the harder the task is.** Between `eco` and `accurate` lie 1.6 points for digits, 5.8 for clothes, 14 for CIFAR-10 and 15 for Tiny ImageNet, and a factor of five to eleven in time. A camera that only reads digits hardly needs modes. A camera that looks at the world does.

## 13.2 Processor against logic

<!-- table:speed -->
| dataset | mode | accuracy, % | two cores, ms | clocks in the logic | logic, ms | pictures per second | times faster |
|---|---|---:|---:|---:|---:|---:|---:|
| MNIST | `eco` | 97.89 | 0.11 | 1,678 | 0.017 | 59,595 | 6 |
|  | `fast` | 98.55 | 0.29 to 0.30 | 3,146 | 0.031 | 31,786 | 9 to 10 |
|  | `balanced` | 98.94 | 0.67 to 0.68 | 6,872 | 0.069 | 14,552 | 10 |
|  | `accurate` | 99.48 | 1.5 to 1.6 | 14,584 | 0.146 | 6,857 | 10 to 11 |
| Fashion-MNIST | `eco` | 86.57 | 0.11 | 1,678 | 0.017 | 59,595 | 6 |
|  | `fast` | 88.59 | 0.29 to 0.30 | 3,146 | 0.031 | 31,786 | 9 to 10 |
|  | `balanced` | 89.52 | 0.67 to 0.68 | 6,872 | 0.069 | 14,552 | 10 |
|  | `accurate` | 92.40 | 1.5 to 1.6 | 14,584 | 0.146 | 6,857 | 10 to 11 |
| CIFAR-10 | `eco` | 75.54 | 0.71 to 0.78 | 7,593 | 0.076 | 13,170 | 9 to 10 |
|  | `fast` | 81.29 | 1.6 to 1.7 | 15,873 | 0.159 | 6,300 | 10 to 11 |
|  | `balanced` | 84.65 | 3.0 to 4.0 | 28,132 | 0.281 | 3,555 | 11 to 14 |
|  | `accurate` | 89.62 | 8.3 to 12.0 | 81,449 | 0.814 | 1,228 | 10 to 15 |
| Tiny ImageNet | `eco` | 32.48 | 1.4 to 1.9 | 18,721 | 0.187 | 5,342 | 8 to 10 |
|  | `fast` | 38.87 | 3.1 to 4.1 | 38,848 | 0.388 | 2,574 | 8 to 11 |
|  | `balanced` | 42.18 | 4.8 to 7.0 | 58,924 | 0.589 | 1,697 | 8 to 12 |
|  | `accurate` | 47.80 | 8.4 to 12.2 | 102,569 | 1.026 | 975 | 8 to 12 |
<!-- end -->

The engine is about ten times faster than two cores with hand-written NEON code, and the factor hardly depends on the network: both machines are built for the same arithmetic, and both lose time with narrow layers. Two things change with the logic. The classifier stops being the slowest part of the camera, and the processor is free: for the picture, the web page, the
network, or a second task.

The other two designs mark the ends of the scale. With one multiplier the MNIST network of the mode `eco` takes 1.1 ms, ten times as long as the two cores. One circuit per layer takes <!-- v:chain mnist pace -->1,089<!-- /v --> clocks for a digit and <!-- v:chain cifar10 pace -->4,168<!-- /v --> for a photo of CIFAR-10, <!-- v:chain mnist fps -->92,000<!-- /v --> and <!-- v:chain cifar10 fps -->24,000<!-- /v -->
pictures per second, but knows only one network each ([Section 10.5](10-streaming.md#105-in-colour-the-chain-for-cifar-10)).

## 13.3 Resources

<p align="center"><img src="../figures/results/resources.png" alt="Look-up tables, flip-flops, DSP slices and block memories of four designs, and their share of the chip." width="100%"></p>

<!-- table:resources -->
| block | module | look-up tables | flip-flops | DSP slices | block memories |
|---|---|---:|---:|---:|---:|
| multi-mode engine | [`cam_core`](../rtl) | 9,280 | 9,046 | 176 | 114 |
| control | [`cam_control`](../rtl) | 588 | 801 | 0 | 0 |
| front end | [`cam_front`](../rtl) | 2,739 | 2,772 | 32 | 12 |
| back end | [`cam_back`](../rtl) | 5,977 | 5,302 | 144 | 70 |
| feature memory | [`cam_feature`](../rtl) | 0 | 0 | 0 | 32 |
| one chain of eight slices | [`cam_chain`](../rtl) | 67 | 255 | 8 | 0 |
| one requantiser | [`cam_lane`](../rtl) | 52 | 44 | 1 | 0 |
| one multiplier | [`cam_serial`](../rtl) | 2,570 | 1,655 | 2 | 114 |
| one circuit per layer, MNIST | [`cam_stream`](../rtl) | 14,237 | 10,442 | 76 | 0 |
| one circuit per layer, CIFAR-10 | [`cam_stream`](../rtl) | 25,487 | 15,520 | 82 | 0 |
| DMA | [`cam_dma`](../overlay/rtl) | 621 | 717 | 0 | 0 |
| register port | [`cam_regs`](../overlay/rtl) | 33 | 122 | 0 | 0 |
| **the chip** | XC7Z020 | **53,200** | **106,400** | **220** | **140** |
<!-- end -->

The engine is limited by memory, not by logic. A wide weight memory is the price for 256 products per clock, and 114 of 140 block memories are in use. Four fifths of the look-up tables are free. The streaming circuit is the mirror image: no block memory at all, and everything in look-up tables.

## 13.4 What the modes are good for

| situation | mode | why |
|---|---|---|
| one frame at a time from a webcam | `accurate` | the camera needs 33 ms per frame; no mode is the bottleneck |
| the same, with the best accuracy for the least work | `auto` | the fast network answers most frames, the accurate one the rest; with 200 classes too few of them ([Section 9.4](09-modes.md#94-the-adaptive-mode)) |
| many windows per frame: where is it? | `fast`, `eco` | 15 windows in the time of three accurate pictures |
| a large archive of pictures | `balanced` or `eco` | thousands of pictures per second; the accuracy decides |
| battery | `eco`, then `auto` | the work per answer falls by a factor of five to eleven |

## 13.5 What we learned

1. **One engine is enough for all shapes, but not equally good for all.** The widest CIFAR-10 network keeps 85 % of the multipliers busy, the narrowest 45 %. The unit that waits changes with the width, so a design that is balanced for one profile is unbalanced for the others.
2. **What cannot be shared is small.** Weights dominate the memory and can be shared between widths and input sizes. The normalisation cannot, and costs 48 bits per channel and profile.
3. **Configuration belongs into the data stream.** The engine has no mode register. A picture brings its own program, so there is no moment at which the mode is wrong, nothing to synchronise, and nothing to wait for.
4. **The fastest circuit is not the best camera.** One circuit per layer is several times faster on a small network, but it cannot change, and it cannot hold a large network.
5. **Comparing integers finds what comparing accuracies hides.** Every error of this project showed as a difference in the first picture; hardly any would have shown in the accuracy of ten pictures.
6. **The processor is better than its reputation.** From the textbook loop in C++ to good NEON code lies a factor of six to eight, nearly as much as from there to the logic.
7. **Wires run out before logic does.** The first chain for CIFAR-10 took little more than half of the look-up tables and could not be routed. What helped was not a smaller multiplier but [windows that come in parts](10-streaming.md#106-windows-in-parts).

## 13.6 Possible next steps

* Three kernel rows per clock with a line buffer, or four pixels per clock: <!-- v:sweep 8 8 4 1 all -->17<!-- /v --> to <!-- v:sweep 16 8 2 3 all -->29<!-- /v --> % more speed from the 44 unused DSP slices ([Section 7.3](07-strategies.md#73-other-sizes)).
* Skipping zeros: a quarter of the weights can be removed for 0.3 points ([Section 3.5](03-networks.md#35-pruning-zeros-do-not-make-a-layer-shorter)), but the engine spends a clock on each of them.
* Sums per channel before the classifier: saves most of the 14 % that 200 classes cost.
* Weights from the external memory, layer by layer, for networks beyond 256 KB.
* A detector instead of a classifier: the same layers, with the maps read back instead of the sums. The companion project [YOLOv8 detection head on the PYNQ-Z2](https://github.com/VKHS/FPGA-Acceleration-of-the-YOLOv8-Detection-Head) shows the other half.

---
[Contents](README.md) · previous: [12 · Verification](12-verification.md) · next: [14 · On the board](14-board.md)
