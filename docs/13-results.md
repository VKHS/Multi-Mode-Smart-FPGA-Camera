# 13 · Results

All accuracies are those of the integer networks on the complete test sets, 10,000 pictures each. Clocks come from the simulated Verilog, processor times from the model of [Section 6.7](06-processor.md#67-how-the-times-were-obtained). What was not measured is said in [Section 12.5](12-verification.md#125-what-remains-open).

## 13.1 Accuracy against time

<p align="center"><img src="../figures/results/pareto.png" width="100%"></p>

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
<!-- end -->

<!-- pareto-text -->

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
<!-- end -->

The engine is about ten times faster than two cores with hand-written NEON code, and the factor hardly depends on the network: both machines are built for the same arithmetic, and both lose time with narrow layers. Two things change with the logic. The classifier stops being the slowest part of the camera, and the processor is free: for the picture, the web page, the
network, or a second task.

## 13.3 Resources

<p align="center"><img src="../figures/results/resources.png" width="100%"></p>

<!-- table:resources -->
<!-- end -->

The engine is limited by memory, not by logic. A wide weight memory is the price for 256 products per clock, and 114 of 140 block memories are in use. A third of the logic is free. The streaming circuit is the mirror image: no block memory at all, and everything in look-up tables.

## 13.4 What the modes are good for

| situation | mode | why |
|---|---|---|
| one frame at a time from a webcam | `accurate` | the camera needs 33 ms per frame; no mode is the bottleneck |
| the same, with the best accuracy for the least work | `auto` | the fast network answers most frames, the accurate one the rest |
| many windows per frame: where is it? | `fast`, `eco` | 15 windows in the time of three accurate pictures |
| a large archive of pictures | `balanced` or `eco` | thousands of pictures per second; the accuracy decides |
| battery | `eco`, then `auto` | the work per answer falls by a factor of ten |

## 13.5 What we learned

1. **One engine is enough for all shapes, but not equally good for all.** Wide layers use 85 % of the multipliers, narrow ones 45 %. The unit that waits changes with the width, so a design that is balanced for one profile is unbalanced for the others.
2. **What cannot be shared is small.** Weights dominate the memory and can be shared between widths and input sizes. The normalisation cannot, and costs 48 bits per channel and profile.
3. **Configuration belongs into the data stream.** The engine has no mode register. A picture brings its own program, so there is no moment at which the mode is wrong, nothing to synchronise, and nothing to wait for.
4. **The fastest circuit is not the best camera.** One circuit per layer is several times faster on a small network, but it cannot change, and it cannot hold a large network.
5. **Comparing integers finds what comparing accuracies hides.** Every error of this project showed as a difference in the first picture; hardly any would have shown in the accuracy of ten pictures.
6. **The processor is better than its reputation.** From the textbook loop to good NEON code lies a factor of eight, as much as from there to the logic.

## 13.6 Possible next steps

* Three kernel rows per clock with a line buffer, or four pixels per clock: 26 to 35 % more speed from the 44 unused DSP slices ([Section 7.3](07-strategies.md#73-other-sizes)).
* Sums per channel before the classifier: saves most of the 14 % that 200 classes cost.
* Weights from the external memory, layer by layer, for networks beyond 256 KB.
* A detector instead of a classifier: the same layers, with the maps read back instead of the sums. The companion project [YOLOv8 detection head on the PYNQ-Z2](https://github.com/VKHS/FPGA-Acceleration-of-the-YOLOv8-Detection-Head) shows the other half.

---
[Contents](README.md) · previous: [12 · Verification](12-verification.md) · next: [14 · On the board](14-board.md)
