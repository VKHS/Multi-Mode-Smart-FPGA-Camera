# 5 · Integers: the arithmetic that every version computes

A trained network consists of floating-point numbers. Neither the NEON unit nor a DSP slice is at its best with them, so the network is translated into integers once, and from then on nothing is rounded differently anywhere. `camnet/integers.py` is the definition; the C++ engine, the Verilog, the HLS code and the
bitstream have to reproduce it bit by bit.

## 5.1 One formula

Activations are bytes, 0 to 255. Weights are signed, −127 to 127 (or −7 to 7 with four bits). A layer adds products to a sum *a* and then maps it back to a byte:

```math
y = \mathrm{clamp}\left(\left\lfloor \frac{(a+b)\,m}{2^{s}} \right\rfloor,\ 0,\ 255\right)
```

<p align="center"><img src="../figures/diagrams/arithmetic.png" alt="From a sum to the next activation: add an offset, multiply by a scale, shift to the right, limit to 0 to 255. Addition and multiplication fit one DSP slice." width="100%"></p>

In the trained network three things stand between the sum and the next activation: the normalisation $`(a' - \mu)\,\gamma/\sigma + \beta`$, the ReLU, and the division by the step of the next activation. All of them are linear or a clamp, so they collapse into one scale and one offset per channel, $`y = \mathrm{round}(c\,(a + d))`$, and

```math
m = \mathrm{round}(c\,2^{s}), \qquad b = \mathrm{round}\left(d + \frac{1}{2c}\right)
```

The term $1/2c$ deserves a look: adding half a unit of the *result* to the sum turns the cut-off of the shift into a rounding to the nearest integer. The chip needs no adder for rounding. And the clamp at zero is the ReLU.

| number | bits | why |
|---|---:|---|
| sum *a*, offset *b* | 25, signed | the pre-adder of a DSP slice has 25 bits. The largest possible sum of the trained networks is far below: `Network.check()` proves it for any picture, not only for the test set |
| multiplier *m* | 17 | the second input of a DSP slice has 18 bits with sign, and *m* is positive. Its relative error is below 2⁻¹⁷ |
| shift *s* | 17 to 31 | 15 values, four bits. Scales below 2⁻¹⁶ belong to channels that are constant; they keep their value through *b* |

25 + 17 + 4 bits fit in 48, the word of the constant memory. One DSP slice and a shifter compute the formula in seven clocks, one result per clock.

## 5.2 Why one multiplier per channel

Weights of different channels have very different sizes. With one common scale the small ones would use only a few of their 255 steps. So every output channel has a scale of its own, and its largest weight becomes 127. The hardware pays with a table: one entry per channel and **per profile**. The weights are shared between the
widths, but a narrow network adds fewer inputs, so its sums have another mean and another spread, and it needs other constants ([chapter 4](04-training.md)).

## 5.3 Two products in one DSP slice

The multiplier of a DSP slice takes 25 × 18 bits. One product of two bytes uses a third of it. Two neighbouring pixels of a pointwise layer meet the **same** weight, so both can enter the same multiplication, 16 bits apart:

```math
(x_1 \cdot 2^{16} + x_0)\,w \;=\; x_1 w \cdot 2^{16} + x_0 w
```

Eight slices form a cascade: each adds its product to the sum of the slice below, over dedicated wires. At the end there is one 48-bit number with both sums in it, and here a problem appears. The lower sum $S_0$ has up to 19 bits, not 16, so it runs into the field of the upper one.

<p align="center"><img src="../figures/diagrams/dsp_packing.png" alt="Two products in one DSP slice: two pixels and a weight in the ports of the slice, the sum of eight slices, and the sum modulo 8 beside them that separates the two results again." width="100%"></p>

The usual answers cost a lot: separate the fields after every product (and add in look-up tables), or use bits 18 apart (then $x_1$ no longer fits the 25-bit port). The answer here costs six look-up tables per product. What the upper field contains is $S_1 + k$ with $k = \lfloor S_0 / 2^{16} \rfloor$, a number between −4 and 3.
Three bits are enough to say which one. So a second, tiny column beside the cascade computes $S_1$ once more, **modulo 8**: three bits of each factor, three bits of sum. The difference of the two is $k$:

```math
k \equiv \left\lfloor P / 2^{16} \right\rfloor - S_1 \pmod 8
```

With it both sums are exact. Nothing is approximated, and `tests/test_arithmetic.py` checks it with the extreme values. 128 slices give 256 products per clock for the pointwise step, and 24 slices give 48 for the depthwise step, whose two windows also share their weights.

## 5.4 Which section needs its bits?

The command of a layer has a flag for four-bit weights. They halve the memory of a layer; the clocks stay the same. Which layers tolerate it? `experiments/bits.py` coarsens one section of the finished CIFAR-10 network at a time, without training:

<p align="center"><a href="../experiments/bits.py"><img src="../figures/results/bits.png" alt="Right answers with fewer bits for the weights of the finished CIFAR-10 network: in all sections together, and in one section at a time." width="100%"></a></p>

In the accurate mode seven bits everywhere cost almost nothing, six cost two points, and with four the network falls from 90 to 71 %. The right half shows why: nearly all of the loss comes from the depthwise weights. They are 4 % of all weights, but a filter has only nine of them, and an error in one of the nine stays in every value of its channel. A
pointwise layer adds up hundreds of products, and their rounding errors cancel each other: four bits cost 0.2 to 1 point, and the two largest layers, two thirds of all weights, only 0.5 and 0.2. **The bits belong where nine numbers decide, and can be saved where hundreds are added.**

So the variant `cifar10_w4` uses four bits for the pointwise layers 2 to 7, 94 % of the weights. Its weights need 782 rows of the memory instead of 1,526. Only rounded, these layers together cost three points. Training with the coarse weights in the loop recovers nearly all of them:

<!-- table:bits -->
| CIFAR-10 | 8 bits | 4 bits, only rounded | 4 bits, trained | cost |
|---|---:|---:|---:|---:|
| `eco`: width 0.5, 16 × 16 | 75.54 | 72.69 | 75.18 | −0.36 |
| `fast`: width 0.5, 24 × 24 | 81.29 | 78.41 | 81.16 | −0.13 |
| `balanced`: width 0.75, 24 × 24 | 84.65 | 81.63 | 84.55 | −0.10 |
| `accurate`: width 1, 32 × 32 | 89.62 | 86.75 | 89.44 | −0.18 |
<!-- end -->

The depthwise weights, the first pointwise layer and the classifier keep eight bits: together they are 6 % of the weights, so there is little to gain from them. The network of [chapter 10](10-streaming.md) goes further, with four bits for **all** weights and activations.

## 5.5 Pictures in integers, too

The profiles need pictures of 16, 24, 32, 48 or 64 pixels. A library function for scaling would give slightly different bytes on every machine, and every comparison would end there. `camnet/data.py` contains an area average with whole numbers: output pixel *j* covers an interval of the input line, every input pixel contributes the
length of its overlap, the weights of a row add up to a constant, and one division with rounding follows. The same bytes come out everywhere, on the board as well.

---
[Contents](README.md) · previous: [4 · Training](04-training.md) · next: [6 · The network on the processor](06-processor.md)
