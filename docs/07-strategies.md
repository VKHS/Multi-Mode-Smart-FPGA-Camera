# 7 · Strategies for the logic

The processor needs 8 to 12 ms for a CIFAR-10 picture with the largest network. What can the logic do with the same integers? This chapter goes step by step from the simplest circuit to the engine of [chapter 8](08-engine.md), and then looks at the opposite idea, a circuit for every layer. All three designs exist as Verilog, as
HLS C++ ([chapter 18](18-hls.md)), as bitstream, and behind the same Python driver.

<p align="center"><img src="../figures/diagrams/strategies.png" alt="The three strategies side by side, one multiplier, one large engine, one circuit per layer: products per clock, clocks and pictures per second for MNIST, and what another mode or another network takes." width="100%"></p>

## 7.1 One multiplier: the program in logic

`rtl/cam_serial.v` is the loop nest of the processor program, written as a state machine: one multiplier, one adder, one requantiser, and the maps and weights in block memory. It is pipelined, so one product starts in every clock, and it needs 2 of 220 DSP slices.

It takes 213 ms. The processor is twenty times faster, although the circuit wastes nothing: at 100 MHz it does a hundred million products per second, and the NEON units of the two cores do billions. This is the first lesson about FPGAs. **Logic is not fast, it is wide.** A clock of 100 MHz against 650 MHz has to be made up by doing
many things at once.

It is still a useful circuit. It reads the same commands as the large engine, so it was the first test of the command format, the memory layout and the driver, and it takes a twentieth of the look-up tables.

## 7.2 Which loop to unroll

A pointwise layer is four loops: pixels, outputs, inputs, and the sum over the inputs. Executing several iterations of a loop at once is called *unrolling*. Each choice shares something else:

| unrolled loop | the copies share | consequence |
|---|---|---|
| **inputs** | the output value | the products have to be added: a cascade of DSP slices does it for nothing |
| **outputs** | the pixel | every copy needs its own weight per clock: the weight memory gets wider |
| **pixels** | the weight | two products fit one DSP slice; the feature memory gets wider |
| **kernel positions** (depthwise) | nothing but the sum | a window of pixels per clock |

<p align="center"><img src="../figures/results/pl_ladder.png" alt="From one multiplier to the finished engine in five steps: milliseconds per picture in the logic for a wide and a narrow CIFAR-10 network." width="100%"></p>

**Eight inputs** give a factor of seven. The eight pixel bytes are one word of the memory, the eight weights another one.

**Sixteen outputs** give 13 more. Now the engine reads 128 weights per clock, and this decides the memory: 64 block memories side by side, each delivering two weights. The chip has 140.

**Two pixels** double the speed without a single additional multiplier, because two products that share a weight fit one slice ([Section 5.3](05-integers.md#53-two-products-in-one-dsp-slice)). This is the only step that is free in DSP slices.

**Overlap.** Until here a layer is two commands: depthwise over the whole map, then pointwise over the whole map. While one unit works, the other rests. If the pointwise step starts as soon as the first pixels are ready, both work at the same time, and the time of a layer is the longer of the two instead of the sum. That saves another 29 %. The
intermediate map disappears as well: only a ring of 64 words lies between the two units.

Together: 262 times faster than one multiplier, with 304 multipliers. The rest, a seventh, is lost at the edges: filling pipelines, incomplete groups, and layers in which the depthwise step sets the pace.

## 7.3 Other sizes

Is 8 inputs × 16 outputs × 2 pixels the right shape? The clock model of this repository equals the simulated Verilog clock for clock, so it can answer for engines that do not exist:

<p align="center"><img src="../figures/results/sweep.png" alt="Speed against DSP slices for many shapes of the engine that could have been built; the one of this design and the limit of the chip are marked." width="100%"></p>

Three things can be read off:

* **Pixels are the best direction.** At the same number of slices, more pixels beat more channels: they speed up the depthwise step too, and they bring the packing.
* **The depthwise step is the weak point** of this engine in narrow networks. Three kernel rows per clock instead of one would raise the mean speed over all modes by <!-- v:sweep 8 16 2 3 all -->23<!-- /v --> %, that of the narrowest by <!-- v:sweep 8 16 2 3 narrowest -->48<!-- /v --> %, but the engine would need 224 slices, four more than the chip has.
* Within 220 slices, 8 × 8 with four pixels would be <!-- v:sweep 8 8 4 1 all -->17<!-- /v --> % faster than this design, and 16 × 8 with three kernel rows <!-- v:sweep 16 8 2 3 all -->29<!-- /v --> %. The first needs a feature memory of 256 bits and windows of four pixels, the second a line buffer, because three rows have to arrive at once.

The design in this repository takes the simplest memory system, one read port of 128 bits and no line buffer, and leaves 44 slices unused. The figure says what the next version should try first.

## 7.4 One circuit per layer

The engine computes one layer after the other on one array. The alternative gives every layer its own array, sized so that all need the same time, and connects them like stations of an assembly line. All layers work at the same time on different parts of the picture, or on different pictures; nothing is stored but a few lines per
layer. FINN [[21]](references.md) and hls4ml [[22]](references.md) generate such designs.

[Chapter 10](10-streaming.md) builds one for the narrow MNIST network, and later one for CIFAR-10, with four-bit numbers, whose products fit look-up tables. A picture every 1,089 clocks: 4.6 times faster than the engine on the same network, 92,000 pictures per second. The price is written in the last rows of the first figure: the network is part of the circuit. Another mode is another
bitstream.

## 7.5 Side by side

<!-- table:designs -->
|  | one multiplier | multi-mode engine | one circuit per layer |
|---|---:|---:|---:|
| bitstream | `smartcam_serial.bit` | `smartcam.bit` | `smartcam_stream.bit` (MNIST) |
| products per clock | 1 | 304 | 368 |
| bits of weights, activations | 8 or 4, 8 | 8 or 4, 8 | 4, 4 |
| look-up tables, of 53,200 | 3,473 (7 %) | 10,379 (20 %) | 15,424 (29 %) |
| flip-flops, of 106,400 | 2,977 (3 %) | 10,343 (10 %) | 11,751 (11 %) |
| DSP slices, of 220 | 2 (1 %) | 176 (80 %) | 76 (35 %) |
| block memories, of 140 | 114 (81 %) | 114 (81 %) | 0 (0 %) |
| highest clock after routing | 112 MHz | 114 MHz | 134 MHz |
| MNIST, width 0.25, per second at 100 MHz | 225 | 19,849 | 91,827 |
| CIFAR-10, width 0.25, per second at 100 MHz | 50 | 7,138 | 23,992 |
| CIFAR-10, width 1, per second at 100 MHz | 4.7 | 1,228 | does not fit |
| another mode | next command | next command | another bitstream |
| another network | new tables | new tables | another bitstream |
<!-- end -->

For a camera with several modes the engine in the middle is the right choice: its speed is enough for any camera, and everything that makes up a mode is data. The assembly line wins when one fixed network has to run as fast as the pixels arrive.

---
[Contents](README.md) · previous: [6 · The network on the processor](06-processor.md) · next: [8 · The multi-mode engine](08-engine.md)
