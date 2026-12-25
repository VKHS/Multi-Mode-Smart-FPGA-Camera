# 1 · The task: what a smart camera has to decide

A camera delivers pixels. A *smart* camera delivers a word: "truck", "ankle boot", "7". This repository builds such a camera on a PYNQ-Z2, a board with two small processor cores and a small FPGA in one chip, and it builds it twice:
first **entirely on the processor**, then with the neural network **in programmable logic**, where three different strategies are tried.

The second half of the title is *multi-mode*. A single network is a single compromise between speed and accuracy. A camera that watches an empty corridor should spend little; the moment something appears, it should look carefully. So the camera carries
several networks, called **profiles**, and changes between them from one frame to the next, without loading anything into the chip.

<p align="center"><img src="../figures/diagrams/overview.png" alt="A frame of the webcam on its way through processor and logic to the answer, and what the four modes change: size of the picture, width, products, time, right answers." width="100%"></p>

## 1.1 Image classification in five steps

| step | what happens | where | chapter |
|---|---|---|---|
| 1 | a frame arrives from the webcam, for example 640 × 480 pixels | processor | [11](11-system.md) |
| 2 | the middle square is cut out and averaged down to the size that the profile wants: 16 to 64 pixels | processor | [11](11-system.md) |
| 3 | six or seven separable convolution layers turn the picture into maps of features | processor or logic | [3](03-networks.md), [6](06-processor.md), [8](08-engine.md) |
| 4 | the last maps are summed up, and one weighted sum per class follows | processor or logic | [5](05-integers.md) |
| 5 | the largest sum wins; a softmax turns the sums into probabilities, which decide whether a second look is worth it | processor | [9](09-modes.md) |

Step 3 is nearly all of the arithmetic. For the largest profile of CIFAR-10 it is 21 million multiplications per picture: half a minute in a Python loop on this board, about ten milliseconds in good ARM code on both cores, eight tenths of a millisecond in the logic.

## 1.2 A profile, a mode

A **profile** is one network. It has three knobs:

* the **width multiplier**: every layer has 100, 75, 50 or 25 % of its channels. The work falls with the square of it;
* the **input size**: 32 × 32 pixels or fewer. The work falls with the number of pixels;
* the **bits of the weights**, per layer: eight, or four. This knob changes the memory, not the clocks.

Pruning whole channels is the same as the first knob, so it is not a fourth one. Pruning single weights saves products on paper, but no time on this engine ([Section 3.5](03-networks.md#35-pruning-zeros-do-not-make-a-layer-shorter)).

A **mode** is a name for a profile: `eco`, `fast`, `balanced`, `accurate`. Every dataset has its own assignment, chosen from the measured curve of accuracy against time ([chapter 13](13-results.md)). A fifth mode, `auto`, combines two of them: the fast network answers, and
the accurate one is asked when the fast one is not sure.

## 1.3 From simple to medium

A system with a processor, a DMA, an accelerator and a trained network has many places for an error. So the difficulty rises step by step. Every step uses the same programs; only the pictures change.

<p align="center"><img src="../figures/results/samples.png" alt="Pictures of MNIST, Fashion-MNIST, CIFAR-10 and Tiny ImageNet, and the sizes at which the profiles read them." width="100%"></p>

| step | dataset | why |
|---|---|---|
| 1 | one picture, one layer | registers, DMA, memory, arithmetic: does the chip compute what it should? |
| 2 | **MNIST**, handwritten digits | simple; a network with 35,000 weights gets 99.5 % right, so any bug shows at once |
| 3 | **Fashion-MNIST**, clothes | the same format, but harder: shirts look like coats; the modes begin to differ |
| 4 | **CIFAR-10**, animals and vehicles in colour | medium: seven layers, 200,000 weights, the weight memory of the chip is full |
| 5 | **Tiny ImageNet**, 200 classes, 64 × 64 pixels | medium: more pixels and many classes; the network has the tables for itself |

## 1.4 What is measured, and how

For every profile: the share of correct answers on the **complete test set** (10,000 pictures each), clocks and milliseconds per picture, pictures per second, and the resources of the chip. No board was available while this repository was made, so it matters where a number comes from:

| number | source |
|---|---|
| accuracy | the integer network on the test set, computed by the C++ engine, which gives the same integers as the chip |
| clocks in the logic | cycle-accurate simulation of the Verilog, and of the gates in the bitstream |
| clock frequency, resources | place and route for the XC7Z020 |
| time on the processor | the ARM code, executed instruction by instruction in an emulator and scheduled on a model of the Cortex-A9 pipeline |
| time of the Python program around both | not simulated; [chapter 14](14-board.md) says how to measure it on the board |

Everything is an integer from the first pixel to the last sum, and all versions compute the same integers. That makes the comparison of versions simple: either every number is equal, or there is a bug.

---
[Contents](README.md) · next: [2 · The PYNQ-Z2](02-pynq-z2.md)
