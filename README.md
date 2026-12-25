<h1 align="center">Multi-Mode Smart FPGA Camera</h1>

<p align="center"><b>One circuit on a PYNQ-Z2, a whole family of neural networks.</b><br>
Fast or accurate is decided anew for every picture, and nothing is loaded into the chip for it.</p>

<p align="center">
<a href="#every-strategy-in-every-language"><b>Code: PS, RTL, HLS</b></a> &nbsp;|&nbsp;
<a href="results/README.md"><b>Results: MNIST to Tiny ImageNet</b></a> &nbsp;|&nbsp;
<a href="docs/README.md"><b>19 chapters</b></a> &nbsp;|&nbsp;
<a href="docs/14-board.md"><b>On the board</b></a> &nbsp;|&nbsp;
<a href="docs/17-your-classes.md"><b>Own classes</b></a>
</p>

<p align="center"><a href="web/README.md"><img src="figures/page.gif" width="100%" alt="The page in the browser: a digit is written, the chip lights up layer by layer, and the small network answers. For a difficult picture the large one is asked too."></a></p>

<p align="center">
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/mnist.yml?query=branch%3Amain"><img alt="mnist" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/mnist.yml/badge.svg?branch=main"></a>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/fashion-mnist.yml?query=branch%3Amain"><img alt="fashion-mnist" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/fashion-mnist.yml/badge.svg?branch=main"></a>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml?query=branch%3Amain"><img alt="cifar-10" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml/badge.svg?branch=main"></a>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/tiny-imagenet.yml?query=branch%3Amain"><img alt="tiny-imagenet" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/tiny-imagenet.yml/badge.svg?branch=main"></a>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/synthetic.yml?query=branch%3Amain"><img alt="synthetic data" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/synthetic.yml/badge.svg?branch=main"></a><br>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/ci.yml?query=branch%3Amain"><img alt="verification" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/ci.yml/badge.svg?branch=main"></a>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/bitstreams.yml?query=branch%3Amain"><img alt="bitstreams" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/bitstreams.yml/badge.svg?branch=main"></a>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/smoke.yml?query=branch%3Amain"><img alt="smoke test" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/smoke.yml/badge.svg?branch=main"></a>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/demo.yml?query=branch%3Amain"><img alt="demonstrations" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/demo.yml/badge.svg?branch=main"></a>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/page.yml?query=branch%3Amain"><img alt="page" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/page.yml/badge.svg?branch=main"></a>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
</p>

A configurable quantized CNN for real-time vision, explained step by step and built several times: first entirely on the processor of the PYNQ-Z2, then in its programmable logic, with three strategies, each in Verilog and in HLS C++. All versions compute the same integers, and one command proves it.

## Every strategy in every language

| | PS: processor | PL: RTL in [`rtl/`](rtl/README.md) | PL: HLS in [`hls/`](hls/README.md) | [bitstream](overlay/README.md) |
|---|---|---|---|---|
| **processor alone** | [`camnet/integers.py`](camnet/integers.py), NumPy: the definition<br>[`ps/engine.cpp`](ps/engine.cpp), C++ and NEON | | | |
| **one multiplier** | [`pynq/smartcam.py`](pynq/smartcam.py), the driver | [`cam_serial.v`](rtl/cam_serial.v) | [`serial_cam.cpp`](hls/serial_cam.cpp) | [`smartcam_serial.bit`](overlay/smartcam_serial.bit) |
| **multi-mode engine**, 304 products per clock | the same driver | [`cam_core.v`](rtl/cam_core.v) | [`smart_cam.cpp`](hls/smart_cam.cpp) | [`smartcam.bit`](overlay/smartcam.bit) |
| **one circuit per layer**, for MNIST, Fashion-MNIST, CIFAR-10 | the same driver | [`cam_stream.v`](rtl/cam_stream.v) | [`stream_cam.cpp`](hls/stream_cam.cpp) | [`smartcam_stream.bit`](overlay/smartcam_stream.bit)<br>[`..._fashion.bit`](overlay/smartcam_stream_fashion.bit)<br>[`..._cifar10.bit`](overlay/smartcam_stream_cifar10.bit) |
| **around them** | camera, notebooks: [`pynq/`](pynq/README.md) | DMA, registers: [`overlay/rtl/`](overlay/rtl) | [`run_hls.tcl`](hls/run_hls.tcl) | open tools: [`build.sh`](overlay/build.sh)<br>AMD's tools: [`amd.sh`](scripts/amd.sh) |

<p align="center"><a href="docs/07-strategies.md"><img src="figures/diagrams/strategies.png" alt="The three strategies side by side, one multiplier, one large engine, one circuit per layer: products per clock, clocks and pictures per second for MNIST, and what another mode or another network takes." width="100%"></a></p>

## Results, dataset by dataset

All 10,000 test pictures of each dataset, through every implementation above, and the right answers in per cent. Behind each name is a page with every single answer, confusion matrices and clocks; behind each tag are the runs on GitHub with their artifacts:

<!-- table:datasets_front -->
| dataset,&nbsp;tag,&nbsp;last&nbsp;run | `eco` % | `fast` % | `balanced` % | `accurate` % | `stream` % | sums compared, all equal |
|---|---:|---:|---:|---:|---:|---:|
| **[MNIST](results/mnist/README.md)**<br>[![mnist](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/mnist.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/mnist.yml?query=branch%3Amain) | 97.89 | 98.55 | 98.94 | 99.48 | 98.73 | 4,852,800 |
| **[Fashion-MNIST](results/fashion-mnist/README.md)**<br>[![fashion-mnist](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/fashion-mnist.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/fashion-mnist.yml?query=branch%3Amain) | 86.57 | 88.59 | 89.52 | 92.40 | 88.75 | 4,852,800 |
| **[CIFAR-10](results/cifar-10/README.md)**<br>[![cifar-10](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml?query=branch%3Amain) | 75.54 | 81.29 | 84.65 | 89.62 | 82.12 | 4,852,800 |
| **[Tiny ImageNet](results/tiny-imagenet/README.md)**<br>[![tiny-imagenet](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/tiny-imagenet.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/tiny-imagenet.yml?query=branch%3Amain) | 32.48 | 38.87 | 42.18 | 47.80 |  | 90,616,000 |
<!-- end -->

```bash
sudo apt-get install -y g++ verilator qemu-user g++-arm-linux-gnueabihf
pip install -r requirements.txt
python reproduce.py mnist                # the same on your computer, compared bit for bit
```

<p align="center"><a href="results/cifar-10/README.md"><img src="figures/results/dataset_cifar10.png" alt="CIFAR-10 at a glance: the surest right answers, the surest mistakes, which class is taken for which, and right answers against pictures per second on the processor and in the logic." width="100%"></a></p>

## What you will find here and seldom elsewhere

* **The whole way, step by step.** Nineteen chapters and five notebooks lead from a Python loop to 304 multiplications per clock and to the bits in the file. Every number in them comes from a script in this repository.
* **Modes that cost nothing.** A picture brings its own program of seven or eight commands. So the next picture can go through another network, with another width and another input size, without a single clock of waiting.
* **Results that anybody can repeat.** Behind the training everything is made of integers. [One command per dataset](docs/19-reproduce.md) compares <!-- v:reproduced sums -->105,174,400<!-- /v --> of them, and a [test bench in plain Verilog](tb/tb_smartcam.v) with real pictures runs in any simulator.
* **Your own classes on the same bitstream.** [Show it a few things or add photos to a fork](docs/17-your-classes.md): a network is data, and the circuit stays as it is.
* **No Vivado needed.** The [bitstreams](overlay/README.md) are built with Yosys, nextpnr and Project X-Ray, on [GitHub's processors](docs/19-reproduce.md#196-the-bitstreams-from-the-verilog-to-the-last-bit) the same to the last bit, then read back into gates and simulated. Scripts for Vitis HLS and Vivado are there as well.
* **No board needed.** The programs for the board run on a simulated chip on your PC, and a [page for browsers](web/README.md) computes the same integers.
* **Nothing is taken on trust.** Planted errors show that the tests would notice, and [synthetic data](docs/16-synthetic.md) with a known truth shows how good the answers could be.

You have a finished network and want a circuit made for it? Then [FINN](https://github.com/Xilinx/finn) or [hls4ml](https://github.com/fastmachinelearning/hls4ml) are what you are looking for. This project is for seeing, measuring and changing every part, and for a camera that changes its network from picture to picture.

## Start

**On a PC**, with the simulated chip (Ubuntu; or [in GitHub Codespaces](https://codespaces.new/VKHS/Multi-Mode-Smart-FPGA-Camera), where everything is installed):

```bash
git clone https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera smartcam && cd smartcam
pip install -r requirements.txt && sudo apt-get install -y g++ verilator
python pynq/smoke.py --simulate                         # does everything work? One minute
python pynq/camera.py --source demo:digits --simulate   # live camera: localhost:8080
python demo/play.py digits cameras --simulate --films   # two films in build/demo/
python web/build.py --serve                             # the page above: localhost:8000
```

**On a PYNQ-Z2**, in a terminal of its Jupyter page ([over ssh](docs/14-board.md#141-prepare-the-board-once) there is one step more):

```bash
cd /home/xilinx/jupyter_notebooks
git clone https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera smartcam && cd smartcam
python3 pynq/smoke.py                           # the first step that fails names the part
python3 pynq/camera.py                          # live: http://<address of the board>:8080
python3 pynq/setup_board.py                     # once: compiles, fetches test pictures
python3 pynq/run.py mnist fashion --processor   # all modes, with and without the logic
```

**With your own things**, from a folder with one folder of photos per class (on a PC the camera needs `--simulate`):

```bash
python -m camnet.teach photos/ mine.npz         # seconds: only the classifier learns
python3 pynq/camera.py --network mine.npz       # the same bitstream, your classes
```

<p align="center"><img src="figures/diagrams/overview.png" alt="A frame of the webcam on its way through processor and logic to the answer, and what the four modes change: size of the picture, width, products, time, right answers." width="100%"></p>

The web page that the board itself serves, here with four of the demonstrations on the simulated chip: digits on paper, clothes on a belt, a photo somewhere on a wall, and a room that gets dark. The bars show who had the last word, the fast network (blue) or the accurate one (orange):

<p align="center"><a href="docs/15-tests.md"><img src="figures/results/camera.gif" alt="The page of the camera during the demonstrations: the picture, what the network sees, the probabilities, and a button for every mode and every network." width="90%"></a></p>

## Results at a glance

<!-- table:glance -->
| dataset | mode | accuracy | two ARM cores, NEON | logic, 100 MHz | pictures per second |
|---|---|---:|---:|---:|---:|
| MNIST, 10 classes | `fast` | 98.6 % | 0.29 to 0.30 ms | **0.03 ms** | 31,786 |
|  | `accurate` | 99.5 % | 1.5 to 1.6 ms | **0.15 ms** | 6,857 |
| Fashion-MNIST, 10 classes | `fast` | 88.6 % | 0.29 to 0.30 ms | **0.03 ms** | 31,786 |
|  | `accurate` | 92.4 % | 1.5 to 1.6 ms | **0.15 ms** | 6,857 |
| CIFAR-10, 10 classes | `fast` | 81.3 % | 1.6 to 1.7 ms | **0.16 ms** | 6,300 |
|  | `accurate` | 89.6 % | 8.3 to 12.0 ms | **0.81 ms** | 1,228 |
| Tiny ImageNet, 200 classes | `fast` | 38.9 % | 3.1 to 4.1 ms | **0.39 ms** | 2,574 |
|  | `accurate` | 47.8 % | 8.4 to 12.2 ms | **1.03 ms** | 975 |
<!-- end -->

Accuracies are those of the integer networks on the complete test sets. Clocks come from the cycle-accurate simulation of the Verilog, processor times from a model of the Cortex-A9 that executes the real machine code. No board was available: the bitstreams have been [read back into gates and simulated](docs/12-verification.md#124-the-bits-themselves) with the driver, but
not yet loaded into a chip. [Chapter 14](docs/14-board.md) is the recipe for doing so.

<p align="center"><a href="docs/13-results.md"><img src="figures/results/pareto.png" alt="Right answers against milliseconds per picture in the logic, every profile on the four datasets; the four modes are marked." width="100%"></a></p>

## Step by step: from one digit to a live camera

| step | input | question | run it |
|---|---|---|---|
| 0 | thirty stored pictures | does everything work, from the files to the web page? | [`pynq/smoke.py`](docs/15-tests.md#151-the-smoke-test) |
| 1 | one digit, one layer | do registers, DMA and arithmetic work? | [`1_first_steps.ipynb`](pynq/notebooks/1_first_steps.ipynb) |
| 2 | **MNIST**, **Fashion-MNIST** (simple) | does the logic give the same answers as the processor, and how much faster? | [`2_simple_datasets.ipynb`](pynq/notebooks/2_simple_datasets.ipynb), `pynq/run.py mnist fashion --processor` |
| 3 | **CIFAR-10**, **Tiny ImageNet** (medium) | what does each mode cost and gain; does the adaptive mode pay? | [`3_medium_datasets.ipynb`](pynq/notebooks/3_medium_datasets.ipynb), `pynq/run.py cifar10 tinyimagenet` |
| 4 | films with known content, a webcam | the smart camera | [`4_live_camera.ipynb`](pynq/notebooks/4_live_camera.ipynb), `demo/play.py`, `pynq/camera.py` |
| 5 | computed pictures, no download | are the numbers right, and how good could the answers be? | [`5_synthetic_data.ipynb`](pynq/notebooks/5_synthetic_data.ipynb), `pynq/run.py shapes` |
| 6 | your own things | what can it learn from a few photos? | [the page in the browser](web/README.md), [`camnet/teach.py`](docs/17-your-classes.md), `pynq/camera.py --network mine.npz` |

<p align="center"><a href="docs/01-task.md#13-from-simple-to-medium"><img src="figures/results/samples.png" alt="Pictures of MNIST, Fashion-MNIST, CIFAR-10 and Tiny ImageNet, and the sizes at which the profiles read them." width="100%"></a></p>

## Contents

| | chapter | question |
|---|---|---|
| 1 | [The task](docs/01-task.md) | what does a smart camera have to decide, and what is measured? |
| 2 | [The PYNQ-Z2](docs/02-pynq-z2.md) | what does the chip offer, and which budgets follow? |
| 3 | [Networks and profiles](docs/03-networks.md) | what do the networks compute, and what do width, resolution and pruning change? |
| 4 | [Training](docs/04-training.md) | how does one set of weights serve twelve networks? |
| 5 | [Integers](docs/05-integers.md) | which arithmetic do all versions share, and how do two products fit one DSP slice? |
| 6 | [The network on the processor](docs/06-processor.md) | how fast are two Cortex-A9 cores, from a Python loop to NEON? |
| 7 | [Strategies for the logic](docs/07-strategies.md) | what is each kind of parallelism worth? |
| 8 | [The multi-mode engine](docs/08-engine.md) | how does one engine keep busy with every shape of network? |
| 9 | [Modes at run time](docs/09-modes.md) | what does a mode change cost, and when should the camera change its mode? |
| 10 | [One circuit per layer](docs/10-streaming.md) | what does the opposite design gain and lose? |
| 11 | [The system](docs/11-system.md) | how do a webcam, Python, a DMA and the engine work together? |
| 12 | [Verification](docs/12-verification.md) | how do we know that the bits in the file compute the network? |
| 13 | [Results](docs/13-results.md) | accuracy, speed, resources, from MNIST to Tiny ImageNet |
| 14 | [On the board](docs/14-board.md) | how do I run it? |
| 15 | [Smoke test, demonstrations, and a harder look](docs/15-tests.md) | does it work here and now, what can it do, and would the tests notice if it did not? |
| 16 | [Synthetic data](docs/16-synthetic.md) | who checks the reference, how good could the answers be, and what do the modes stand? |
| 17 | [Your own classes](docs/17-your-classes.md) | how does the same circuit learn to see other things? |
| 18 | [The three accelerators in HLS C++](docs/18-hls.md) | what does the same hardware look like as a C++ program? |
| 19 | [Every result once more](docs/19-reproduce.md) | can I get the same numbers on my own computer? |
| | [References](docs/references.md) | papers, manuals, datasets, tools |

## A short tour

### The network on the processor alone

The reference that the logic has to beat is not a slow program. From a Python loop to NEON code in which no clock is wasted lies a factor of three thousand:

<p align="center"><a href="docs/06-processor.md"><img src="figures/results/ps_ladder.png" alt="From loops in Python to NEON by hand on two cores, and the logic: milliseconds per picture for a wide and a narrow CIFAR-10 network." width="100%"></a></p>
<p align="center"><a href="docs/06-processor.md#65-the-inner-loop-clock-by-clock"><img src="figures/diagrams/neon.png" alt="The inner loop in NEON, clock by clock: loads, multiplications, additions and folds of 128 products fill 32 clocks without a gap." width="100%"></a></p>

### Three strategies for the logic

What each kind of parallelism is worth, for a wide and for a narrow network:

<p align="center"><a href="docs/07-strategies.md#72-which-loop-to-unroll"><img src="figures/results/pl_ladder.png" alt="From one multiplier to the finished engine in five steps: milliseconds per picture in the logic for a wide and a narrow CIFAR-10 network." width="100%"></a></p>

### One engine for every layer of every profile

<p align="center"><a href="docs/08-engine.md"><img src="figures/diagrams/engine.png" alt="Block diagram of the multi-mode engine: control, feature memory, a front end with 48 and a back end with 256 products per clock." width="100%"></a></p>

Two products share one DSP slice, exactly:

<p align="center"><a href="docs/05-integers.md#53-two-products-in-one-dsp-slice"><img src="figures/diagrams/dsp_packing.png" alt="Two products in one DSP slice: two pixels and a weight in the ports of the slice, the sum of eight slices, and the sum modulo 8 beside them that separates the two results again." width="100%"></a></p>

### The same in C++

<p align="center"><a href="docs/18-hls.md"><img src="figures/diagrams/hls.png" alt="The three accelerators as C++ programs, with their loops, memories and streams, and the Verilog modules that do the same." width="100%"></a></p>

### Modes

Changing the mode means sending other commands. The alternative, another circuit, costs milliseconds:

<p align="center"><a href="docs/09-modes.md"><img src="figures/diagrams/modes.png" alt="The four modes as lists of commands in the memory, and on the wire: the layers of a new mode follow the last word of the old one without a gap." width="100%"></a></p>
<p align="center"><a href="docs/09-modes.md#93-the-alternative-reconfiguring-the-fpga"><img src="figures/results/switching.png" alt="What a change costs, from nothing to milliseconds: another mode, a guest mode, another task, another circuit in a part of the chip or in the whole chip." width="100%"></a></p>

So the camera can decide within a frame: the fast network answers, and the accurate one is asked only when the fast one is not sure.

<p align="center"><a href="docs/09-modes.md#94-the-adaptive-mode"><img src="figures/results/cascade.png" alt="Right answers against the mean time per picture: the adaptive mode for every limit of the confidence, beside the four modes, on the four datasets." width="100%"></a></p>

### On the chip

<p align="center"><a href="docs/08-engine.md#88-to-100-mhz"><img src="figures/diagrams/floorplan.png" alt="Four designs on the same chip, every used look-up table, flip-flop, memory and DSP slice: one multiplier, the multi-mode engine, the chain for MNIST, the chain for CIFAR-10." width="100%"></a></p>

### What a camera meets

Test pictures are cut out, bright and in the middle. The world is not. [Chapter 15](docs/15-tests.md) lets the camera look at films, finds three weak points, and repairs them:

<p align="center"><a href="docs/15-tests.md#153-what-the-demonstrations-have-found"><img src="figures/results/live.png" alt="What the camera stands, with and without the steps that prepare a frame: small objects beside the middle, less light, a photo on seven walls." width="100%"></a></p>

### How good could the answers be?

For photographs nobody can say. For computed pictures it is known to the last pixel, and [Chapter 16](docs/16-synthetic.md) makes use of it: networks whose sums follow from a formula check the reference that everything else is compared with, and a dataset with a best possible observer shows what each mode leaves on the table. The label in the corner marks everything that comes from synthetic data.

<p align="center"><a href="docs/16-synthetic.md#165-how-far-from-the-best"><img src="figures/results/synthetic_limit.png" alt="Fainter and fainter shapes in the same noise: right answers of the four modes below the line of the best possible observer, and the contrast that each of them needs." width="100%"></a></p>

## The repository

| folder | content |
|---|---|
| [`docs/`](docs/README.md) | the nineteen chapters |
| `camnet/` | the networks, their integers, the compiler from a network to commands, the clock model, the generator of the streaming circuit; networks with known answers and synthetic pictures; the lesson for your own classes |
| [`train/`](train/README.md) | training of the supernets, with rounding in the loop |
| [`ps/`](ps/README.md) | the processor-only engine in C++ and NEON |
| [`rtl/`](rtl/README.md), [`hls/`](hls/README.md) | the three accelerators in Verilog, and the same three in HLS C++ |
| [`overlay/`](overlay/README.md), [`vivado/`](vivado/README.md) | bitstreams, the circuit around the accelerators, two ways to build them |
| [`pynq/`](pynq/README.md) | the program on the board: smoke test, driver, live camera, notebooks |
| [`web/`](web/README.md) | the page for browsers, with the same integers |
| [`demo/`](demo/README.md) | films with known content for the camera, each with marks to meet |
| [`reproduce.py`](docs/19-reproduce.md), [`results/`](results/README.md) | every dataset through every implementation; pages, answers and numbers |
| [`sim/`](sim/README.md), [`tb/`](tb), `tests/` | every version against the reference; accidents, networks drawn by lot, changed circuits, networks with known answers; a test bench for any simulator |
| [`experiments/`](experiments/README.md) | the scripts behind the other numbers |
| [`figures/`](figures/scripts) | the scripts that draw every figure |
| [`data/`](data/README.md), `weights/` | datasets (downloaded or computed), trained integer networks |

## Run everything

```bash
make mnist             # also fashion-mnist, cifar-10, tiny-imagenet
make test              # the tests of all parts
scripts/run_all.sh     # everything, with tables and figures: twelve hours on two cores
make container         # a Docker image with fixed versions of all tools
```

GitHub repeats the checks on every push and keeps the results as artifacts: the datasets under their tags [mnist](.github/workflows/mnist.yml), [fashion-mnist](.github/workflows/fashion-mnist.yml), [cifar-10](.github/workflows/cifar-10.yml) and [tiny-imagenet](.github/workflows/tiny-imagenet.yml); the [smoke test](.github/workflows/smoke.yml) with Python 3.8 to 3.15, through three versions of PYNQ and as 32-bit ARM code; the [demonstrations](.github/workflows/demo.yml) with their films; the [synthetic data](.github/workflows/synthetic.yml) with every single answer; the [page](.github/workflows/page.yml) in a real browser; the [bitstreams](.github/workflows/bitstreams.yml), built again from the Verilog; and the [verification](.github/workflows/ci.yml), from the arithmetic through the simple and the medium datasets to
the gates in the bitstreams.

## Take part

Have you run it on a board, taught it something, or found a mistake? [Tell us](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/issues/new/choose). [CONTRIBUTING](CONTRIBUTING.md) lists seven good first steps, from half an hour without programming to a new circuit, and says which test belongs to which change. If the project is useful to you, a star helps others to find it.

## Author

**Abdolvahab Khalili Sadaghiani**, Department of Electrical Engineering, Linköping University. ORCID [0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768).

To cite the project: Abdolvahab Khalili Sadaghiani, *Multi-Mode Smart FPGA Camera: Configurable Quantized CNN for Real-Time Vision*, 2026. GitHub's button *Cite this repository* has it as BibTeX, from [`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE). The datasets belong to their owners, see [references](docs/references.md#datasets).
