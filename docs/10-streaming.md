# 10 · One circuit per layer

The engine of [chapter 8](08-engine.md) is one large array that does everything in turn. This chapter builds the opposite: a chain of small circuits, one per layer, through which the picture flows.

<p align="center"><img src="../figures/diagrams/stream.png" alt="The chain for MNIST: six layers, each with its window, its depthwise products and its pointwise products." width="100%"></p>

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
| CIFAR-10, width 0.25, 32 × 32 | 73.67 % | 83.64 % | **82.12 %** |
<!-- end -->

The 4-bit network is *better* than the 8-bit profile of the same size. The reason is not the bits. It is trained alone, while the narrow profile shares its weights with three wider ones: that is the price of sharing, measured.

## 10.3 The parts

[`rtl/cam_stream.v`](../rtl/cam_stream.v) contains the parts, and the generator writes [`rtl/cam_stream_net.v`](../rtl/cam_stream_net.v), which connects them:

| module | task |
|---|---|
| `st_window` | two lines of the map in look-up tables; gives 3 × 3 windows with a border of zeros, all channels at once |
| `st_fold` | the same windows a few channels at a time, for stations that cannot use more per clock ([Section 10.6](#106-windows-in-parts)) |
| `st_layer` | sums of products, folded; the weights are constants that the synthesis turns into logic |
| `st_queue` | a small queue between the stations |
| `st_classes` | sums per channel, one product per clock for the classes |

The links use *valid* and *ready*. A station that is not ready stops the one before it, and the queues absorb short differences. Their size is not arbitrary: a layer with stride 2 produces its windows in bursts, in every second row. Without room for a burst the whole chain waited for it, and a picture took 1,860 clocks. With a queue
of 16 windows a picture follows the other every 1,089 clocks: exactly the limit.

## 10.4 Same driver, other chip

The circuit understands the command stream of the engine: it takes the pixels, skips tables and layer commands, and answers with the same sums and the same status word. `SmartCamera` does not notice the difference. One picture takes <!-- v:chain mnist alone -->2,317<!-- /v --> clocks from the first pixel to the last sum, because it has to pass all stations; in a row, a picture is
finished every 1,089 clocks, since two or three of them are under way at the same time:

<p align="center"><img src="../figures/results/chain_schedule.png" alt="Four digits in the chain at the same time: which part of which layer works on which picture." width="100%"></p>

Latency and throughput are two different things here, for the first time. A camera that waits for every answer before it sends the next picture sees only the latency and gets 2.2 times the speed of the engine. A dataset that is sent in one piece sees the throughput: 4.6 times.

## 10.5 In colour: the chain for CIFAR-10

A photo asks for more than a digit: three colours, seven layers instead of six, twice the channels. The same generator makes its chain from the same modules, with three small additions.

**Three bytes, one pixel.** Red, green and blue arrive one after the other; `st_pixel` puts them together. So a pixel takes at least three clocks, and one pixel per clock is out of reach. That fits, because it would need more than 1,800 products per clock. The chain is made for four clocks per pixel, 4,096 per picture, and gets along with <!-- v:chain cifar10 products -->462<!-- /v -->.

**Colours for 24 channels.** The first layer has three groups of eight filters that read RGBRGBRG ([Section 3.2](03-networks.md#32-the-first-layer-needs-no-special-unit)). In a chain this order costs nothing: `st_colours` is only wiring.

**Long sums in two steps.** The last stations add 64 products, and six floors of adders between two clocks would have made them the slowest part of the chip. Sums of more than sixteen products therefore take two clocks: sums of eight first, then the sum of these. The picture arrives a few clocks later and as often as before.

The first version needed 4,286 clocks per picture, not 4,096. While the last row of windows leaves the first station, it takes no pixels; so the next picture could not begin, and later the stations waited for its first row. A queue of 64 pixels at the entrance lets it begin in time. The clocks that remain above 4,096 are steps in which a walk over a map completes
no window: its first row, and one step behind its end.

| | MNIST | CIFAR-10 |
|---|---:|---:|
| products per clock, requantisers | <!-- v:chain mnist products -->368<!-- /v -->, <!-- v:chain mnist lanes -->35<!-- /v --> | <!-- v:chain cifar10 products -->462<!-- /v -->, <!-- v:chain cifar10 lanes -->27<!-- /v --> |
| clocks from picture to picture | <!-- v:chain mnist pace -->1,089<!-- /v --> | <!-- v:chain cifar10 pace -->4,168<!-- /v --> |
| clocks of one picture alone | <!-- v:chain mnist alone -->2,317<!-- /v --> | <!-- v:chain cifar10 alone -->7,772<!-- /v --> |
| pictures per second at 100 MHz | <!-- v:chain mnist fps -->92,000<!-- /v --> | <!-- v:chain cifar10 fps -->24,000<!-- /v --> |
| faster than the engine on a network of the same size | <!-- v:chain mnist times -->4.6<!-- /v --> times | <!-- v:chain cifar10 times -->3.4<!-- /v --> times |
| look-up tables, flip-flops, DSP slices after synthesis | <!-- v:synth cam_stream -->14,237, 10,442, 76<!-- /v --> | <!-- v:synth cam_stream_cifar10 -->25,487, 15,520, 82<!-- /v --> |
| accuracy, four bits everywhere | <!-- v:chain mnist accuracy -->98.73<!-- /v --> % | <!-- v:chain cifar10 accuracy -->82.12<!-- /v --> % |

## 10.6 Windows in parts

The first version of the CIFAR-10 chain computed the right sums and never became a bitstream. A window of its last stations holds nine pixels of 64 channels, 2,304 bits, and it stands still for 64 clocks while the depthwise step takes 36 of them in each. So 2,304 flip-flops needed 2,304 wires to a handful of multiplexers, twice, and half as many in a third station, and the router
gave up. The weights were not the problem, and neither were the multipliers. The wires were.

<p align="center"><img src="../figures/diagrams/window_parts.png" alt="Two ways to build the window of a late layer, all 64 channels at once or one channel per clock with a delay line, and the look-up tables and flip-flops of both." width="100%"></p>

`st_fold` chooses first and stores afterwards. In clock k it takes channel k of the new pixel and of the two pixels above it from the stored lines. The two columns to the left come out of a delay line, a small memory in look-up tables: it gives back what went in 64 clocks ago, when channel k had its last turn. Nothing is computed twice, the depthwise
step still gets nine values per channel and clock, and the walk over the picture is as long as before, N + (N² + 1) · C / P clocks instead of (N + 1)². For the smallest maps that is a little more, and it sets the pace of the CIFAR-10 chain now: 4,168 clocks instead of 4,161.

Layers with stride 2 keep their whole windows. There all windows come in every second row and wait in a queue for the depthwise step, so they have to be complete.

| after synthesis | windows of all channels at once | windows in parts |
|---|---:|---:|
| chain for MNIST: look-up tables, flip-flops, DSP slices | <!-- v:synth cam_stream_whole -->14,887, 12,930, 76<!-- /v --> | <!-- v:synth cam_stream -->14,237, 10,442, 76<!-- /v --> |
| chain for CIFAR-10 | <!-- v:synth cam_stream_cifar10_whole -->27,852, 23,332, 82<!-- /v --> | <!-- v:synth cam_stream_cifar10 -->25,487, 15,520, 82<!-- /v --> |

The table does not show the largest gain, because wires are not counted in it. With whole windows the router was still in its second round after eight minutes, and it was stopped there. With windows in parts every wire has found its way after <!-- v:build stream_cifar10 rounds -->15<!-- /v --> rounds, and the chain can run at <!-- v:build stream_cifar10 mhz -->123<!-- /v --> MHz:
[`smartcam_stream_cifar10.bit`](../overlay/README.md).

The older version is still there for comparison: `python -m camnet.streaming cifar10 --whole-windows --verilog whole.v --hls whole.h`.

## 10.7 The same chain in C++

A chain of parts with streams between them is what high-level synthesis is made for. [`hls/stream_parts.h`](../hls/stream_parts.h) contains the modules of Section 10.3 as functions, and the generator writes their connection, [`hls/stream_net.h`](../hls/stream_net.h), with the same folding. [Chapter 18](18-hls.md#184-one-circuit-per-layer-processes-and-streams)
explains it.

## 10.8 When is it the right design?

* One network, fixed for a long time, at the speed of the pixels: yes.
* Several modes: each needs its own chain. Two chains for two small networks would fit this chip; four modes of the CIFAR-10 network would not, and the largest alone, with fourteen times the weights of this one, would fill the logic several times.
* Change the network by changing the bitstream: possible, see [Section 9.3](09-modes.md#93-the-alternative-reconfiguring-the-fpga).

```bash
# writes rtl/cam_stream_net.v and hls/stream_net.h; also fashion, cifar10
python -m camnet.streaming mnist
# another network, another pace
python -m camnet.streaming my.npz --clocks 2048 --verilog my.v --hls my.h
# five random networks, five foldings, grey and in colour
python sim/test_stream.py
# the circuit with real photos; also mnist, fashion
python sim/test_stream.py --trained cifar10 200
# all 10,000 of them
python reproduce.py cifar-10 --parts stream
```

---
[Contents](README.md) · previous: [9 · Modes at run time](09-modes.md) · next: [11 · The system](11-system.md)
