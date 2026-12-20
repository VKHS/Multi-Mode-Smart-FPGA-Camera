# 9 · Modes at run time

## 9.1 What does the chip need to know?

To run a layer, the engine needs to know how large it is, where its data lie, and how its numbers are scaled. The first two fit four words of 64 bits; the scales lie in a table, and the command says where.

<p align="center"><img src="../figures/diagrams/words.png" width="100%"></p>

Nothing about a network is built into the logic: not the number of layers, not the widths, the strides, the input size, the bits of the weights, or the number of classes. A profile is a list of seven or eight such commands.

The DMA sends one continuous stream: the header of the picture, its pixels, the commands of the layers, the end. The engine does not know that "modes" exist. It executes what comes next:

<p align="center"><img src="../figures/diagrams/modes.png" width="100%"></p>

For every mode there is one buffer in the external memory. Its commands are written once, when the program starts; per picture only the pixels change. `select("fast")` in Python stores a name. The next picture then goes into another buffer, and the DMA gets another start address. The change costs **zero clocks in the logic** and nothing is
written into any table.

## 9.2 What is shared between the profiles

| part of the hardware or memory | shared by the profiles? |
|---|---|
| multipliers, requantisers, control, DMA | all of it, one after the other in time |
| feature memory | all of it |
| weights | between the widths and sizes of one task: one set. Between tasks: side by side |
| constants (offset, multiplier, shift) | own ones for every profile, 48 bits per channel |
| commands | own ones, 33 words per picture |

<p align="center"><img src="../figures/diagrams/tables.png" width="100%"></p>

The table of the weights is full: MNIST, Fashion-MNIST and CIFAR-10 together need exactly its 2,048 rows. The tables of the constants have 512 rows, and twelve modes would need 681. So the compiler lets three modes be *guests*: their constants travel with every picture, 776 to 1,520 words, which is 2 to 5 % of their time. It chooses the
guests so that there are as few as possible. A camera with only one or two tasks has no guests.

Tiny ImageNet needs the tables for itself. Changing to it loads 34,158 words, 0.34 ms. That is a change of the *task*, not of the mode.

## 9.3 The alternative: reconfiguring the FPGA

An FPGA can load another circuit while it runs. Would it be better to have a special circuit for each mode, and to swap it?

The configuration of the XC7Z020 has 4.05 MB. The port through which the processor writes it takes 400 MB/s at most, and 145 MB/s have been measured with the usual driver [[20]](references.md). During that time the logic does nothing.

<p align="center"><img src="../figures/results/switching.png" width="100%"></p>

<!-- table:switching -->
<!-- end -->

Partial reconfiguration replaces only a region. The two streaming circuits of [chapter 10](10-streaming.md), one for digits and one for clothes, were built with the same tools and fill the same area, so they show what such a region would cost:

<!-- reconfiguration-text -->

When does swapping pay? Let the special circuit save $\Delta t$ per picture and the swap cost $T$. It needs at least $T/\Delta t$ pictures in the same mode before it wins. For the narrow MNIST network the circuit of chapter 10 saves 39 µs per picture against the engine, so a swap of 28 ms pays after 700 pictures. A camera that changes its
mode because *this* frame looks difficult changes hundreds of times per second. For it, time-sharing one engine is right by a factor of a thousand; for a camera that learns in the morning what it has to do for the rest of the day, a special circuit can be worth it.

## 9.4 The adaptive mode

Since a change costs nothing, it can happen inside a frame:

<p align="center"><img src="../figures/diagrams/adaptive.png" width="100%"></p>

The sums of the classes become probabilities with a softmax, scaled by a constant that the training provides. The largest probability is the confidence. Below a limit, the same frame goes through the accurate network:

$$\bar t = t_{fast} + q\,t_{accurate}, \qquad q = \text{share of pictures below the limit}$$

<p align="center"><img src="../figures/results/cascade.png" width="100%"></p>

<!-- table:cascade -->
| dataset | `fast` | `accurate` | adaptive, limit 0.8 | pictures with a second look |
|---|---:|---:|---:|---:|
| MNIST | 98.55 %, 0.031 ms | 99.48 %, 0.146 ms | **99.48 %, 0.046 ms** | 10 % |
| Fashion-MNIST | 88.59 %, 0.031 ms | 92.40 %, 0.146 ms | **92.23 %, 0.077 ms** | 31 % |
<!-- end -->

<!-- cascade-text -->

The method is old; cascades of classifiers are known from face detection and have been studied for networks as "I don't know" cascades [[11]](references.md) and as early exits [[12]](references.md). What makes it attractive here is that both stages are in the chip at the same time and share their weights.

It only works if the confidence means something. The figure compares it with the share of correct answers: all networks are a little *too modest*. They were trained with smoothed labels [[9]](references.md), which forbid complete certainty. That costs a few unnecessary second looks, but no wrong answers.

<p align="center"><img src="../figures/results/calibration.png" width="100%"></p>

## 9.5 In Python

```python
from smartcam import SmartCamera, open_board

cam = SmartCamera(open_board(), tasks=("mnist", "fashion", "cifar10"))

cam.select("cifar10", "fast")            # from the next picture on
a = cam(frame)                           # a.name, a.confidence, a.top, a.ms
cam.select(mode="accurate")              # no transfer, no waiting
a = cam(frame)
a = cam.adaptive(frame, limit=0.8)       # fast first; a.mode says who answered
p = cam.many(tiles)                      # several views of one frame in one transfer
```

New modes are entries in a table (`MODES` in [`camnet/nets.py`](../camnet/nets.py)), or an argument of `SmartCamera`. Each of the 8 to 12 trained profiles of a task can be one.

---
[Contents](README.md) · previous: [8 · The multi-mode engine](08-engine.md) · next: [10 · One circuit per layer](10-streaming.md)
