# 2 · The PYNQ-Z2: what the chip offers

The PYNQ-Z2 carries a Zynq-7000 XC7Z020: two ARM Cortex-A9 cores (the *processing system*, PS) and an FPGA of the Artix-7 generation (the *programmable logic*, PL) on one piece of silicon. PYNQ is a Linux for this board in which Python can load a
configuration into the logic, called an *overlay*, and talk to it.

<p align="center"><img src="../figures/diagrams/zynq.png" alt="The PYNQ-Z2: two processor cores with their caches, the memory, the programmable logic with its four resources, and the ports between them." width="100%"></p>

## 2.1 Budgets

Before any design, a few divisions show what is possible.

**Arithmetic in the logic.** A DSP slice multiplies 25 by 18 bits once per clock. With 220 slices at 100 MHz that is 22 billion multiplications per second. A convolution with eight-bit numbers wastes most of those bits, and [chapter 5](05-integers.md) shows how one slice can do two useful
products: 44 billion.

**Arithmetic on the processor.** The NEON unit of a Cortex-A9 has registers of 128 bits and issues one instruction per clock. The best loop of [chapter 6](06-processor.md) reaches four products per clock and core: 2 × 650 MHz × 4 = 5.2 billion per second. So the logic can win by a factor of about eight, if it is kept busy. One multiplier
in the logic, on the other hand, does 0.1 billion: logic is not fast in itself.

**Memory on the chip.** 140 block memories of 36 Kb are 630 KB. The weights of the CIFAR-10 network (202 KB) and its largest pair of feature maps (96 KB) fit, so the external memory is not needed during the computation. That is the most important consequence of choosing small networks: no layer waits for the DDR3.

**Ports.** A block memory has two ports. A design that wants 128 weights per clock needs 64 memories side by side (each delivers 16 bits), no matter how few weights there are. Width is expensive, depth is free. That is why the weight memory has room for three networks at once.

**Transfer.** The high-performance port moves 64 bits per clock and direction, 800 MB/s at 100 MHz. A CIFAR-10 picture is 3 KB: 384 clocks, half a percent of the time that the network needs.

| resource | available | the multi-mode engine uses |
|---|---:|---|
| look-up tables | 53,200 | a fifth |
| flip-flops | 106,400 | a tenth |
| DSP slices | 220 | 176 |
| block memories of 36 Kb | 140 | 114 |

## 2.2 What this means for the camera

* **The network must fit on the chip**, weights and maps. This limits it to a few hundred thousand weights, which is enough for small pictures.
* **Multipliers are scarce, so they must not wait.** The question of chapters 7 and 8 is not how to add more of them, but how to keep them busy for every profile: wide and narrow, large and small maps.
* **The processor has a job of its own**: the webcam speaks USB and JPEG, which nobody wants to build in logic. Cutting and scaling a frame stays there too. The logic gets finished squares of pixels.
* **Changing the configuration of the FPGA is slow**: the bitstream has four megabytes and takes tens of milliseconds to load. A mode change must not need one. [Chapter 9](09-modes.md) compares the alternatives.

---
[Contents](README.md) · previous: [1 · The task](01-task.md) · next: [3 · Networks and profiles](03-networks.md)
