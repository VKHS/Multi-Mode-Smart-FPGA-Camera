# 6 · The network on the processor alone

Before any logic is designed, the processor gets its chance. It is the honest reference: an accelerator that is compared with a slow program proves little. This chapter goes from a Python loop to code that does not waste a clock, a factor of three thousand on the same silicon.

<p align="center"><img src="../figures/results/ps_ladder.png" alt="From loops in Python to NEON by hand on two cores, and the logic: milliseconds per picture for a wide and a narrow CIFAR-10 network." width="100%"></p>

## 6.1 Python, loop by loop

The network is seven nested loops. Written in Python, a single multiply-accumulate costs about 725 machine instructions: the interpreter fetches its byte code, looks up objects, checks types, counts references. For 21 million of them the board needs the better part of a minute per picture.

## 6.2 NumPy

`camnet/integers.py` computes whole maps with array operations. The depthwise step is nine shifted copies of the map, each multiplied by one weight per channel; the pointwise step is a matrix product. The interpreter now runs a few hundred operations instead of millions, and the picture takes a third to two thirds of a second. The rest is
overhead of another kind: NumPy has no fast path for a matrix product of 32-bit integers, and every intermediate result goes through the memory.

This version has a second life as the **reference** for everything that follows.

## 6.3 C++, as written in a textbook

`ps/plain.inc` contains the loops once more, in C++: for every pixel, for every channel, nine products; then for every output, a sum over the inputs. Compiled without vectorisation it does one product per four clocks. With `-O3` the compiler turns the inner loop into NEON code by itself and gains a factor of 1.7: it has to guess,
it reloads values that it needs again, and it widens every byte to 32 bits before it multiplies.

## 6.4 Five decisions

<p align="center"><img src="../figures/diagrams/ps_engine.png" alt="The engine on the two ARM cores: each core takes half of the rows, computes the depthwise step into one row in its cache and the pointwise step from there." width="100%"></p>

**A border.** A window at the edge of the picture leaves it. Instead of asking at every pixel, the engine stores every map with a frame of zeros.

**Row by row.** Done one after the other, the two steps of a layer would write an intermediate map of up to 32 KB, the size of the whole level-1 cache, and read it back. Done row by row, the intermediate result is a single row of one or two KB that never leaves the cache.

**Two pixels, four outputs.** The pointwise step loads 16 input bytes of two pixels and the weights of four outputs. Every loaded register is used several times, and 128 products follow from eight clocks of loading.

**Signed pixels.** The Cortex-A9 has no instruction that multiplies signed by unsigned bytes. The engine stores $x - 128$ instead of $x$. The error, $128\sum w$, is the same for every pixel, so it disappears in the offset *b* when the network is loaded.

**One instruction for three operations.** `vqdmulh` multiplies two 32-bit numbers, doubles, and keeps the upper half: $\lfloor 2 p q / 2^{32} \rfloor$. With $q = m \cdot 2^{31-s}$, computed once, this *is* $`\lfloor p\,m/2^{s} \rfloor`$: multiplication, shift and rounding of eight-bit results, four at a time. This works for shifts up to 31, which is why the
integers of [chapter 5](05-integers.md) stop there.

## 6.5 The inner loop, clock by clock

The NEON unit of the Cortex-A9 issues one instruction per clock, in order, and the result of a multiplication is ready six clocks later. A loop that asks for it earlier waits. The hand-written loop always has something else to do in the meantime:

<p align="center"><img src="../figures/diagrams/neon.png" alt="The inner loop in NEON, clock by clock: loads, multiplications, additions and folds of 128 products fill 32 clocks without a gap." width="100%"></p>

`vmull` and `vmlal` put two products into a 16-bit number, which is safe: $2 \cdot 127 \cdot 128 < 2^{15}$. Then `vpadal` folds pairs of them into 32 bits. 32 clocks, 128 products, no gap. The complete network reaches 2.4 products per clock in the widest profile and 1.2 in the narrowest, because the depthwise step (about one product per clock: every product
needs its own pixel and its own weight) and the requantisation weigh more there.

## 6.6 Two cores

The rows of a layer are divided between the cores. A second thread waits in a loop for the next layer, so no thread has to be started, and each core has its own row buffer. On a PYNQ-Z1, which has the same chip, the second core sped up the eight-bit convolutions of four networks by 1.92 on average [[16]](references.md); the estimates here use this factor.

## 6.7 How the times were obtained

No board was available, so the ARM program itself is executed in QEMU, with a plugin that counts how often every block of instructions runs and simulates both data caches. `ps/profile/a9model.py` then schedules every block on a model of the pipeline with the issue, operand and result clocks of ARM's manual for the NEON unit [[17]](references.md). Cache misses are
charged with a low and a high latency, both measured on Zynq-7000 chips; they give the ranges in the figure. For Python only the number of instructions is known, and the range assumes one half to one instruction per clock.

<!-- table:processor -->
| CIFAR-10, 32 × 32 pixels | width 1 | width 0.5 | width 0.25 |
|---|---:|---:|---:|
| Python loops | 24 to 47 s | 7 to 13 s | 2 to 4 s |
| NumPy | 348 to 696 ms | 119 to 238 ms | 51 to 103 ms |
| C++, no vectors | 131.4 to 146.5 ms | 45.0 to 47.5 ms | 19.3 to 19.4 ms |
| C++, vectorised by the compiler | 78.8 to 94.0 ms | 31.6 to 34.2 ms | 15.1 to 15.2 ms |
| NEON by hand, one core | 15.9 to 23.0 ms | 5.4 to 5.8 ms | 2.5 to 2.6 ms |
| **NEON by hand, two cores** | **8.3 to 12.0 ms** | **2.8 to 3.0 ms** | **1.3 to 1.4 ms** |
<!-- end -->

The result is a fast classifier, without any logic: 80 to 120 CIFAR-10 pictures per second with the largest network, more than 700 with the smallest at full resolution. For a webcam that is enough. The logic has to offer more than "it runs": ten times the speed, a processor that is free for other work, and room for several looks per frame.

```bash
python sim/test_ps.py               # all versions, on the PC and as ARM code
python experiments/ps_profile.py    # the times of this chapter; needs QEMU with plugins
```

---
[Contents](README.md) · previous: [5 · Integers](05-integers.md) · next: [7 · Strategies for the logic](07-strategies.md)
