# 3 · Networks and profiles

## 3.1 Separable convolutions

A standard 3 × 3 convolution with C input and D output channels needs 9 · C multiplications for every output value: it looks at nine positions *and* at all channels at once. MobileNets [[1]](references.md) split the question. A **depthwise** step looks at nine positions of each
channel alone, and a **pointwise** step, a 1 × 1 convolution, mixes the channels of one pixel:

```math
\frac{9\,C + C\,D}{9\,C\,D} = \frac{1}{D} + \frac{1}{9}
```

<p align="center"><img src="../figures/diagrams/separable.png" alt="A standard convolution beside a depthwise and a pointwise step, and how many products one layer needs with each of them." width="100%"></p>

For 256 output channels this is nearly nine times less work. It also changes what the hardware sees: 97 % of the products of a wide layer are pointwise, a plain matrix product, and only the remaining 3 % need windows of pixels. [Chapter 8](08-engine.md) builds two units of very different size for the two steps.

Every layer of this project has the same form, and so does the hardware:

    depthwise 3 × 3 (stride 1 or 2) → normalisation → ReLU → pointwise 1 × 1 → normalisation → ReLU

At the end the maps are averaged over all pixels, and one fully connected layer gives a score per class.

## 3.2 The first layer needs no special unit

MobileNets begin with a standard convolution, because there is no point in looking at red, green and blue separately. For the hardware that is bad news: a third kind of layer, used once. Here the first layer is a separable layer like all others. A colour picture is stored with the bytes R G B R G B R G
for every pixel, eight channels that fill one half of a memory word, and the depthwise step reads them three times with different weights: 24 filters, nine on red, nine on green, six on blue.

Nothing is lost for red and green: a 3 × 3 filter has nine weights, so nine different depthwise filters on one colour span every possible 3 × 3 filter, and the pointwise step combines them. A grey picture is stored eight times and gets eight filters.

## 3.3 Three networks, four widths, two or three sizes

<p align="center"><img src="../figures/diagrams/network.png" alt="The networks S, M and L layer by layer, with the channels of the four widths and the sizes of the maps." width="100%"></p>

The channel numbers are multiples of eight, because the memory and the arithmetic work in groups of eight. A narrow profile uses the **first** channels of every layer. That is the decisive detail: the weights of all four widths are the same numbers in the same memory, and a narrow network is a shorter walk through it.

<!-- table:profiles -->
| dataset | mode | width | input | weights used | million products | clocks in the engine |
|---|---|---:|---:|---:|---:|---:|
| MNIST | `eco` | 0.25 | 16 × 16 | 3,160 | 0.10 | 1,678 |
|  | `fast` | 0.75 | 16 × 16 | 20,912 | 0.47 | 3,146 |
|  | `balanced` | 0.5 | 32 × 32 | 9,952 | 0.93 | 6,872 |
|  | `accurate` | 1 | 32 × 32 | 35,448 | 3.04 | 14,584 |
| Fashion-MNIST | `eco` | 0.25 | 16 × 16 | 3,160 | 0.10 | 1,678 |
|  | `fast` | 0.75 | 16 × 16 | 20,912 | 0.47 | 3,146 |
|  | `balanced` | 0.5 | 32 × 32 | 9,952 | 0.93 | 6,872 |
|  | `accurate` | 1 | 32 × 32 | 35,448 | 3.04 | 14,584 |
| CIFAR-10 | `eco` | 0.5 | 16 × 16 | 53,384 | 1.49 | 7,593 |
|  | `fast` | 0.5 | 24 × 24 | 53,384 | 3.36 | 15,873 |
|  | `balanced` | 0.75 | 24 × 24 | 115,680 | 6.96 | 28,132 |
|  | `accurate` | 1 | 32 × 32 | 201,784 | 21.15 | 81,449 |
| Tiny ImageNet | `eco` | 0.75 | 32 × 32 | 152,160 | 3.68 | 18,721 |
|  | `fast` | 0.75 | 48 × 48 | 152,160 | 8.28 | 38,848 |
|  | `balanced` | 1 | 48 × 48 | 250,424 | 13.65 | 58,924 |
|  | `accurate` | 1 | 64 × 64 | 250,424 | 24.26 | 102,569 |
<!-- end -->

The work varies by a factor of 30 to 45 between the largest and the smallest profile of a task, and no weight is stored twice.

## 3.4 What the shape does to the hardware

The four widths are the same network on paper. For an engine with a fixed number of multipliers they are four different problems:

* With the width, the pointwise work falls with the **square**, the depthwise work only **linearly**. In the widest profile the pointwise array is the bottleneck; in the narrowest one it waits for the depthwise unit ([Section 8.5](08-engine.md#85-who-waits-for-whom)).
* Groups of sixteen outputs are natural for the array. A layer with eight or twenty-four channels leaves half of it idle for one group.
* Smaller maps mean the same work per pixel, but the fixed costs of a layer (filling and emptying the pipelines, reading the command) are spread over fewer pixels.

<p align="center"><img src="../figures/results/utilisation.png" alt="Products per clock in every layer of the CIFAR-10 network for four widths, and where the clocks go." width="100%"></p>

The engine does 260 products per clock in the widest CIFAR-10 profile and 137 in the narrowest, of 304 possible. The narrow network is still almost six times faster, but not eleven times, as the number of its products suggests. Whoever compares networks by multiplications alone will be surprised by the
clock.

## 3.5 Pruning: zeros do not make a layer shorter

A width multiplier leaves out whole channels. The other kind of pruning removes single weights, the smallest ones, wherever they are. `experiments/pruning.py` tries it on the finished CIFAR-10 network, with the same share of zeros in every output channel and without training afterwards:

<p align="center"><a href="../experiments/pruning.py"><img src="../figures/results/pruning.png" alt="Right answers against the products that are left and against the time in the engine: narrower layers and smaller pictures save time, zeros in the weights do not." width="100%"></a></p>

A quarter of the weights can go for 0.3 points. Half of them cost five points, and with more zeros the network breaks down; training afterwards would move this border. The right half shows the real difference. The engine multiplies by a zero as fast as by any other number, so its time does not change at all. To gain something it would have to know where the zeros
are: an index for every weight, queues in front of the multipliers, and chains that wait for each other, because the zeros stand at different places in every row. A smaller width and a smaller picture make the loops themselves shorter, for nothing. So these two are the knobs of this camera.

## 3.6 What the layers compute

<p align="center"><img src="../figures/results/maps.png" alt="Four pictures, one of each dataset, on their way through the accurate network: maps of four layers and the three best answers." width="100%"></p>

Each small square is one channel, the six with the most structure per layer. The first layer finds edges and surfaces; one channel prefers strokes, another the background. Deeper layers trade place for meaning: the maps shrink to 8 × 8 pixels, and their channels answer questions such as "is there a straight upper edge?". The classifier at the end
only needs to know how much of every answer there is, not where, so it adds up all pixels.

The first [notebook](../pynq/notebooks/1_first_steps.ipynb) reads these maps back from the chip.

---
[Contents](README.md) · previous: [2 · The PYNQ-Z2](02-pynq-z2.md) · next: [4 · Training](04-training.md)
