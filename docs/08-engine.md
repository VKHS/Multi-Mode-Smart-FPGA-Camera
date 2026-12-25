# 8 · The multi-mode engine

One engine for every layer of every profile: that is what makes the modes free. This chapter follows a layer through it.

<p align="center"><img src="../figures/diagrams/engine.png" alt="Block diagram of the multi-mode engine: control, feature memory, a front end with 48 and a back end with 256 products per clock." width="100%"></p>

| file | content |
|---|---|
| [`rtl/cam_core.v`](../rtl/cam_core.v) | the top: control, feature memory, both halves |
| [`rtl/cam_control.v`](../rtl/cam_control.v) | reads the stream of commands |
| [`rtl/cam_front.v`](../rtl/cam_front.v) | front end: addresses, windows, depthwise step |
| [`rtl/cam_back.v`](../rtl/cam_back.v) | back end: ring, pointwise step, classes |
| [`rtl/cam_chain.v`](../rtl/cam_chain.v) | a cascade of DSP slices with two products each |
| [`rtl/cam_lane.v`](../rtl/cam_lane.v) | from a sum to the next activation |
| [`rtl/cam_mem.v`](../rtl/cam_mem.v) | block memories |

## 8.1 The unit of everything: two pixels, eight channels

A word of the feature memory has 128 bits: eight channels of two neighbouring pixels. Maps are stored row by row, pair by pair, group by group. All loops count in these units, so a narrow profile means a smaller limit for the loop over the groups, a small picture means smaller limits for rows and pairs, and nothing else changes.

The memory holds 8,192 such words, 128 KB. A layer reads one map and writes another, so both have to fit. The compiler puts them alternately at the two ends of the memory. For larger pictures that is not enough, and a trick helps: the result may be written over the input, as long as it stays behind the reading. While output row *y* is
written, the rows of the input above its window are no longer needed. The compiler computes the smallest safe distance for every layer and solves the chain of conditions for all maps together ([`camnet/program.py`](../camnet/program.py), `place`).

<p align="center"><img src="../figures/diagrams/feature_memory.png" alt="Where the input map and the output map of every layer lie in the feature memory, for CIFAR-10 and for Tiny ImageNet at two sizes." width="100%"></p>

## 8.2 The front end: windows without a line buffer

A circuit that receives its pixels from outside needs a line buffer, because it sees every pixel only once. Here the whole map is on the chip. So the front end simply reads the three rows of a window one after the other:

<p align="center"><img src="../figures/diagrams/front.png" alt="How the front end reads the three rows of a window one after the other, for steps of one and of two pixels." width="100%"></p>

In one clock it handles one kernel row of two neighbouring windows for eight channels: 3 × 2 × 8 = 48 products in 24 slices. Three clocks later the windows of this group are complete, two requantised pixels leave, and the next group follows. The window moves by two pixels per step; what the next step needs again, three pixels per row and
group, waits in look-up tables. The border of zeros is a matter of masks: rows above and below the map and pairs beyond its end are replaced by zeros on the way.

With stride 2 only every second step completes windows, and the kernel rows move by two.

## 8.3 The ring between the halves

Finished pairs go into a ring of 64 words. A pair of a layer with 256 channels takes 32 words, so two pairs fit; with 64 channels it is eight. The back end reads every pair once for each group of sixteen outputs, then releases its place. The front end stops when the ring is full, the back end when it is empty. This one counter is the
whole synchronisation, and it is what allows every ratio of depthwise to pointwise work.

## 8.4 The back end: a matrix product

Sixteen outputs are computed at once. Each has a cascade of eight DSP slices for eight inputs, and every slice does two products, one per pixel: 256 products per clock.

A cascade has a property that looks like a problem. Its slices add one after the other, so slice *i* needs its operands *i* clocks later than slice 0. The textbook solution is a triangle of delay registers. But operands come from memories, and the memory of every slice position has its own address anyway:

<p align="center"><img src="../figures/diagrams/skew.png" alt="Which group of inputs each of the eight slices of a cascade sees in which clock, and how few flip-flops it takes to delay the addresses instead of the data." width="100%"></p>

After `gi` clocks (one per group of eight inputs) the sums of sixteen outputs and two pixels are complete. They leave in two halves through sixteen lanes, eight outputs of two pixels per clock: exactly one word of the feature memory.

## 8.5 Who waits for whom

A pair of pixels costs the front end three clocks per group of inputs, the back end one clock per group of inputs *and* group of outputs:

```math
t_{front} = 3\,\lceil C/8 \rceil, \qquad t_{back} = \lceil C/8 \rceil \lceil D/16 \rceil
```

So the pointwise step sets the pace as soon as a layer has more than 48 outputs. Below that the large array waits:

<p align="center"><img src="../figures/diagrams/timeline.png" alt="When the depthwise and the pointwise half work: a wide layer keeps the large array busy, in a narrow one it waits for pixels." width="100%"></p>

This is where the shape of a network meets the shape of the hardware. Halving the width of a wide layer makes it four times faster. Halving it again makes it only twice as fast, because now the depthwise step decides. `camnet/clocks.py` replays this schedule for every pair of pixels; its prediction equals the simulated Verilog **in every one of the runs**,
to the clock.

## 8.6 The classes

The last layer is a pointwise layer whose results are not stored: the sums keep growing over all pixels of the map. Afterwards the offsets of the classes are added, the largest sum is found, and all sums leave the chip, 32 bits each. Sixteen classes take one command, so 200 classes take thirteen. For ten classes this is 1 % of the time; for the
200 classes of Tiny ImageNet it is 14 %, because the same pixels are read thirteen times. Adding up every channel first would avoid that at the price of another bank of adders.

## 8.7 Four-bit weights

With the flag `w4` a byte of the weight memory holds two weights of neighbouring groups. One bit of the address, delayed like the address itself, selects the half. The weights of a layer take half the rows, the clocks do not change. So this is a knob for the size of networks, not for their speed.

## 8.8 To 100 MHz

Place and route is the part of the work in which a good block diagram meets the geometry of the chip. Three rules made the difference here:

* **Registers belong into the hard blocks.** Every DSP slice uses its input, product and output registers; the cascade stays in its column.
* **Copies instead of long wires.** Signals that steer all sixteen chains exist sixteen times (`(* keep *)` in `cam_back.v`).
* **Distance to the processor.** The processing system occupies one corner of the chip, and the wires along its edge are scarce. The first attempts placed the accelerator right beside it, and the router gave up with 20,000 conflicts. The final flow assigns a region to every part ([`overlay/floorplan.txt`](../overlay/floorplan.txt)) and tells
  the placer to leave more space between cells. Then the router converges in <!-- v:build multi rounds -->6<!-- /v --> rounds.

<p align="center"><img src="../figures/diagrams/floorplan.png" alt="Four designs on the same chip, every used look-up table, flip-flop, memory and DSP slice: one multiplier, the multi-mode engine, the chain for MNIST, the chain for CIFAR-10." width="100%"></p>

<!-- table:timing -->
| engine after routing, 114 MHz | table outputs used | flip-flops | DSP slices | block memories |
|---|---:|---:|---:|---:|
| DMA and registers | 1,651 | 1,297 |  |  |
| control | 1,196 | 972 |  |  |
| feature memory | 0 | 0 |  | 32 |
| front end | 3,678 | 2,772 | 32 | 12 |
| back end | 8,356 | 5,302 | 144 | 70 |
<!-- end -->

The rest is luck. The placer begins with random numbers, and the same netlist gives clocks that differ by a fifth from one seed to the next. So [`overlay/build.sh`](../overlay/build.sh) names a seed for each design, the best one of several, and with it the file comes out [the same to the last bit](19-reproduce.md#196-the-bitstreams-from-the-verilog-to-the-last-bit):

<!-- table:seeds -->
| design | seeds tried | slowest | median | fastest, the one in the file |
|---|---:|---:|---:|---:|
| multi-mode engine | 8 | 94 MHz | 109 MHz | 114 MHz (seed 5) |
| one multiplier | 17 | 93 MHz | 105 MHz | 112 MHz (seed 14) |
| one circuit per layer, CIFAR-10 | 5 | 97 MHz | 103 MHz | 123 MHz (seed 6) |
<!-- end -->

## 8.9 The same engine in HLS C++

[`hls/smart_cam.cpp`](../hls/smart_cam.cpp) describes the engine in C++ for Vitis HLS. It reads the same stream and gives the same words. Two pipelined loops take the place of the front end and the back end, copies of their bodies the place of the chains, and the detour modulo 8 of the packing is four lines. One difference remains: in C++ the two
steps of a layer follow each other, row by row, because two loops that use the same memory cannot overlap in HLS without a second copy of the map. The loops then need <!-- v:hls iterations -->114,736<!-- /v --> iterations for a CIFAR-10 picture where the Verilog needs <!-- v:clocks cifar10 accurate -->81,449<!-- /v --> clocks.

[Chapter 18](18-hls.md) goes through the code, together with the C++ of the other two designs.

---
[Contents](README.md) · previous: [7 · Strategies for the logic](07-strategies.md) · next: [9 · Modes at run time](09-modes.md)
