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
of 16 windows it is 1,091, two above the limit.

## 10.4 Same driver, other chip

The circuit understands the command stream of the engine: it takes the pixels, skips tables and layer commands, and answers with the same sums and the same status word. `SmartCamera` does not notice the difference. One picture takes 2,319 clocks from the first pixel to the last sum, because it has to pass all stations; in a row, a picture is
finished every 1,091 clocks, since six of them are under way at the same time.

Latency and throughput are two different things here, for the first time. A camera that waits for every answer before it sends the next picture sees only the latency and gets 2.2 times the speed of the engine. A dataset that is sent in one piece sees the throughput: 4.6 times.

## 10.5 When is it the right design?

* One network, fixed for a long time, at the speed of the pixels: yes.
* Several modes: each needs its own chain. Two chains for two small networks would fit this chip; four modes of the CIFAR-10 network would not, not even the largest alone, whose weights would fill the logic several times.
* Change the network by changing the bitstream: possible, see [Section 9.3](09-modes.md#93-the-alternative-reconfiguring-the-fpga).

```bash
python -m camnet.streaming weights/mnist_stream.npz --clocks 1089     # writes rtl/cam_stream_net.v
python sim/test_stream.py                                             # three random networks, three foldings
python sim/test_stream.py --trained mnist 500                         # the circuit in rtl/ with real digits
```

---
[Contents](README.md) · previous: [9 · Modes at run time](09-modes.md) · next: [11 · The system](11-system.md)
