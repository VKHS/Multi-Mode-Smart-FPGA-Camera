# 10 · One circuit per layer

The engine of [chapter 8](08-engine.md) is one large array that does everything in turn. This chapter builds the opposite: a chain of small circuits, one per layer, through which the picture flows.

<p align="center"><img src="../figures/diagrams/stream.png" width="100%"></p>

## 10.1 Folding

All layers see the same stream of pictures, so the slowest one sets the pace for all. A fast layer in front of a slow one is wasted logic. The art is to give every layer exactly the number of multipliers with which it needs the same time.

The target follows from the input. A 3 × 3 window has to walk over (32 + 1) × (32 + 1) positions, one per clock: 1,089 clocks per picture. Layer 1 has 1,024 output pixels, so it has one clock per pixel and needs all its 72 + 64 products at once. Layer 6 works on 8 × 8 pixels, so it has 16 clocks for each, and a sixteenth of its products is enough.
`camnet/streaming.py` goes through the layers and picks the cheapest shape of every array that keeps the pace. One number, the clocks per picture, defines the whole circuit.

## 10.2 Four bits

Every layer now needs its own weights in every clock, and 368 multipliers that work all the time. With eight bits this would exceed the DSP slices. With four bits for weights and activations a product is a small function of eight bits, made of look-up tables. The circuit still uses 76 DSP slices: 35 bring the sums back to four bits, 40 multiply in the first layer, whose pixels have eight bits, and one works for the classes. The network is trained for four bits ([Section 4.5](04-training.md#45-four-bits-everywhere)):

<!-- table:fourbit -->
|  | profile of the engine: 8 bits, shared weights | the same network alone, floating point | circuit of this chapter: alone, 4 bits |
|---|---:|---:|---:|
| MNIST, width 0.25, 32 × 32 | 98.20 % | 99.13 % | **98.73 %** |
| Fashion-MNIST, width 0.25, 32 × 32 | 86.96 % | 89.66 % | **88.75 %** |
<!-- end -->

The 4-bit network is *better* than the 8-bit profile of the same size. The reason is not the bits. It is trained alone, while the narrow profile shares its weights with three wider ones: that is the price of sharing, measured.

## 10.3 The parts

[`rtl/cam_stream.v`](../rtl/cam_stream.v) contains four modules, and the generator writes [`rtl/cam_stream_net.v`](../rtl/cam_stream_net.v), which connects them:

| module | task |
|---|---|
| `st_window` | two lines of the map in look-up tables; gives 3 × 3 windows with a border of zeros |
| `st_layer` | sums of products, folded; the weights are constants that the synthesis turns into logic |
| `st_queue` | a small queue between the stations |
| `st_classes` | sums per channel, one product per clock for the classes |

The links use *valid* and *ready*. A station that is not ready stops the one before it, and the queues absorb short differences. Their size is not arbitrary: a layer with stride 2 produces its windows in bursts, in every second row. Without room for a burst the whole chain waited for it, and a picture took 1,860 clocks. With a queue
of 16 windows a picture follows the other every 1,089 clocks: exactly the limit.

## 10.4 Same driver, other chip

The circuit understands the command stream of the engine: it takes the pixels, skips tables and layer commands, and answers with the same sums and the same status word. `SmartCamera` does not notice the difference. One picture takes 2,319 clocks from the first pixel to the last sum, because it has to pass all stations; in a row, a picture is
finished every 1,089 clocks, since two or three of them are under way at the same time:

<p align="center"><img src="../figures/results/chain_schedule.png" width="100%"></p>

Latency and throughput are two different things here, for the first time. A camera that waits for every answer before it sends the next picture sees only the latency and gets 2.2 times the speed of the engine. A dataset that is sent in one piece sees the throughput: 4.6 times.

## 10.5 In colour: the chain for CIFAR-10

A photo asks for more than a digit: three colours, seven layers instead of six, twice the channels. The same generator makes its chain from the same modules, with two small additions.

**Three bytes, one pixel.** Red, green and blue arrive one after the other; `st_pixel` puts them together. So a pixel takes at least three clocks, and one pixel per clock is out of reach. That fits, because it would need more than 1,800 products per clock. The chain is made for four clocks per pixel, 4,096 per picture, and gets along with <!-- v:chain cifar10 products -->?<!-- /v -->.

**Colours for 24 channels.** The first layer has three groups of eight filters that read RGBRGBRG ([Section 3.2](03-networks.md#32-the-first-layer-needs-no-special-unit)). In a chain this order costs nothing: `st_colours` is only wiring.

The first version needed 4,286 clocks per picture, not 4,096. While the last row of windows leaves the first station, it takes no pixels; so the next picture could not begin, and later the stations waited for its first row. A queue of 64 pixels at the entrance lets it begin in time: <!-- v:chain cifar10 pace -->?<!-- /v --> clocks. The remaining 65 are the first row and the
borders, in which there is no window yet.

| | MNIST | CIFAR-10 |
|---|---:|---:|
| products per clock, requantisers | <!-- v:chain mnist products -->?<!-- /v -->, <!-- v:chain mnist lanes -->?<!-- /v --> | <!-- v:chain cifar10 products -->?<!-- /v -->, <!-- v:chain cifar10 lanes -->?<!-- /v --> |
| clocks from picture to picture | <!-- v:chain mnist pace -->?<!-- /v --> | <!-- v:chain cifar10 pace -->?<!-- /v --> |
| clocks of one picture alone | <!-- v:chain mnist alone -->?<!-- /v --> | <!-- v:chain cifar10 alone -->?<!-- /v --> |
| pictures per second at 100 MHz | <!-- v:chain mnist fps -->?<!-- /v --> | <!-- v:chain cifar10 fps -->?<!-- /v --> |
| faster than the engine on a network of the same size | <!-- v:chain mnist times -->?<!-- /v --> times | <!-- v:chain cifar10 times -->?<!-- /v --> times |
| look-up tables, flip-flops, DSP slices after synthesis | <!-- v:synth cam_stream -->?<!-- /v --> | <!-- v:synth cam_stream_cifar10 -->?<!-- /v --> |
| accuracy, four bits everywhere | <!-- v:chain mnist accuracy -->?<!-- /v --> % | <!-- v:chain cifar10 accuracy -->?<!-- /v --> % |

**More than half of the chip, for 15,000 weights of four bits.** The weights are not the reason. A window of the last layers holds nine pixels of 64 channels at once, 2,304 bits, although the depthwise step behind it takes 36 of them per clock, and between the stations run links of 256 bits. A chain for larger networks would fold the windows as well, channel by channel. The
open-source router has not found a way for all these wires, so this chain has no bitstream here; the two for MNIST and Fashion-MNIST have one. Everything before the router is there: the Verilog, the C++, all 10,000 test photos in simulation, and a script for [Vivado](../vivado/README.md). Folding the windows is one of the [good first steps](../CONTRIBUTING.md#good-first-steps).

## 10.6 The same chain in C++

A chain of parts with streams between them is what high-level synthesis is made for. [`hls/stream_parts.h`](../hls/stream_parts.h) contains the modules of Section 10.3 as functions, and the generator writes their connection, [`hls/stream_net.h`](../hls/stream_net.h), with the same folding. [Chapter 18](18-hls.md#184-one-circuit-per-layer-processes-and-streams)
explains it.

## 10.7 When is it the right design?

* One network, fixed for a long time, at the speed of the pixels: yes.
* Several modes: each needs its own chain. Two chains for two small networks would fit this chip; four modes of the CIFAR-10 network would not, and the largest alone, with fourteen times the weights of this one, would fill the logic several times.
* Change the network by changing the bitstream: possible, see [Section 9.3](09-modes.md#93-the-alternative-reconfiguring-the-fpga).

```bash
python -m camnet.streaming mnist                                      # writes rtl/cam_stream_net.v and hls/stream_net.h; also fashion, cifar10
python -m camnet.streaming my.npz --clocks 2048 --verilog my.v --hls my.h        # another network, another pace
python sim/test_stream.py                                             # five random networks, five foldings, grey and in colour
python sim/test_stream.py --trained cifar10 200                       # the circuit with real photos; also mnist, fashion
python reproduce.py cifar-10 --parts stream                           # all 10,000 of them
```

---
[Contents](README.md) · previous: [9 · Modes at run time](09-modes.md) · next: [11 · The system](11-system.md)
