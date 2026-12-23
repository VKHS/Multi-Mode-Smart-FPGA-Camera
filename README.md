<h1 align="center">Multi-Mode Smart FPGA Camera</h1>

<p align="center"><b>One circuit on a PYNQ-Z2, a whole family of neural networks.</b><br>
Fast or accurate is decided anew for every picture, and nothing is loaded into the chip for it.</p>

<p align="center">
<a href="https://vkhs.github.io/Multi-Mode-Smart-FPGA-Camera/"><b>Try it in your browser</b></a> &nbsp;&nbsp;|&nbsp;&nbsp;
<a href="docs/17-your-classes.md"><b>Teach it your own things</b></a> &nbsp;&nbsp;|&nbsp;&nbsp;
<a href="docs/README.md"><b>Read the seventeen chapters</b></a> &nbsp;&nbsp;|&nbsp;&nbsp;
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/releases/latest"><b>Get the files for the board</b></a>
</p>

<p align="center"><a href="https://vkhs.github.io/Multi-Mode-Smart-FPGA-Camera/"><img src="figures/page.gif" width="100%" alt="The page in the browser: a digit is written, the chip lights up layer by layer, and the small network answers. For a difficult picture the large one is asked too."></a></p>

<p align="center">
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/ci.yml"><img alt="verification" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/ci.yml/badge.svg?branch=main"></a>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/smoke.yml"><img alt="smoke test" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/smoke.yml/badge.svg?branch=main"></a>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/demo.yml"><img alt="demonstrations" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/demo.yml/badge.svg?branch=main"></a>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/synthetic.yml"><img alt="synthetic data" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/synthetic.yml/badge.svg?branch=main"></a>
<a href="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/page.yml"><img alt="page" src="https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/page.yml/badge.svg?branch=main"></a>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
</p>

<p align="center"><b>English</b> | <a href="README.zh-CN.md">简体中文</a></p>

Configurable quantized CNN for real-time vision, explained and built twice: first entirely on the processor of the PYNQ-Z2, then in its programmable logic. What you will find here and seldom elsewhere:

* **The whole way, step by step.** Seventeen chapters and five notebooks lead from a Python loop to 304 multiplications per clock and to the bits in the file. Every number in them comes from a script in this repository.
* **Modes that cost nothing.** A picture brings its own program of seven or eight commands. So the next picture can go through another network, with another width and another input size, without a single clock of waiting.
* **Your own classes on the same bitstream.** [Show the page a few things](https://vkhs.github.io/Multi-Mode-Smart-FPGA-Camera/#teach) or [fork this repository and add photos](docs/17-your-classes.md): a network is data, and the circuit stays as it is.
* **No Vivado needed.** The [bitstreams](overlay/README.md) were built with Yosys, nextpnr and Project X-Ray, then read back into gates and simulated. A script for Vivado is there as well.
* **No board needed.** The programs for the board run on a simulated chip on your PC, and the page computes the same integers in the browser.
* **Three strategies to compare**, with the same driver: one multiplier, one large engine, one circuit per layer with 92,000 pictures per second. In Verilog, the engine also in HLS C++.
* **Nothing is taken on trust.** Every version computes the same integers, and every integer is compared; planted errors show that the tests would notice, and [synthetic data](docs/16-synthetic.md) with a known truth shows how good the answers could be.

You have a finished network and want a circuit made for it? Then [FINN](https://github.com/Xilinx/finn) or [hls4ml](https://github.com/fastmachinelearning/hls4ml) are what you are looking for. This project is for seeing, measuring and changing every part, and for a camera that changes its network from picture to picture.

## Start

**In the browser**, on a PC or a telephone: [write a digit, open a photo, or teach it something](https://vkhs.github.io/Multi-Mode-Smart-FPGA-Camera/). Nothing leaves your device.

**On a PC**, with the simulated chip (Ubuntu; or [in GitHub Codespaces](https://codespaces.new/VKHS/Multi-Mode-Smart-FPGA-Camera), where everything is installed):

```bash
git clone https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera smartcam && cd smartcam
pip install -r requirements.txt && sudo apt-get install -y g++ verilator
python pynq/smoke.py --simulate                            # does everything work? Needs no download
python pynq/camera.py --source demo:digits --simulate      # the live camera: open http://localhost:8080
python demo/play.py digits cameras --simulate --films      # two demonstrations, with a film of each in build/demo/
```

**On a PYNQ-Z2**, in a terminal of its Jupyter page ([over ssh](docs/14-board.md#141-prepare-the-board-once) there is one step more):

```bash
cd /home/xilinx/jupyter_notebooks
git clone https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera smartcam && cd smartcam
python3 pynq/smoke.py                           # does everything work? The first step that fails names the part
python3 pynq/camera.py                          # live, with a webcam: open http://<address of the board>:8080
python3 pynq/setup_board.py                     # once: compiles the processor engine, downloads the test pictures
python3 pynq/run.py mnist fashion --processor   # all modes, with and without the logic
```

**With your own things**, from a folder with one folder of photos per class:

```bash
python -m camnet.teach photos/ mine.npz         # seconds: the layers stay, the classifier learns
python3 pynq/camera.py --network mine.npz       # the same bitstream, your classes; on a PC with --simulate
```

<p align="center"><img src="figures/diagrams/overview.png" width="100%"></p>

The web page that the board itself serves, here with four of the demonstrations on the simulated chip: digits on paper, clothes on a belt, a photo somewhere on a wall, and a room that gets dark. The bars show who had the last word, the fast network (blue) or the accurate one (orange):

<p align="center"><a href="docs/15-tests.md"><img src="figures/results/camera.gif" width="90%"></a></p>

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

<p align="center"><a href="docs/13-results.md"><img src="figures/results/pareto.png" width="100%"></a></p>

## Step by step: from one digit to a live camera

| step | input | question | run it |
|---|---|---|---|
| 0 | thirty stored pictures | does everything work, from the files to the web page? | [`pynq/smoke.py`](docs/15-tests.md#151-the-smoke-test) |
| 1 | one digit, one layer | do registers, DMA and arithmetic work? | [`1_first_steps.ipynb`](pynq/notebooks/1_first_steps.ipynb) |
| 2 | **MNIST**, **Fashion-MNIST** (simple) | does the logic give the same answers as the processor, and how much faster? | [`2_simple_datasets.ipynb`](pynq/notebooks/2_simple_datasets.ipynb), `pynq/run.py mnist fashion --processor` |
| 3 | **CIFAR-10**, **Tiny ImageNet** (medium) | what does each mode cost and gain; does the adaptive mode pay? | [`3_medium_datasets.ipynb`](pynq/notebooks/3_medium_datasets.ipynb), `pynq/run.py cifar10 tinyimagenet` |
| 4 | films with known content, a webcam | the smart camera | [`4_live_camera.ipynb`](pynq/notebooks/4_live_camera.ipynb), `demo/play.py`, `pynq/camera.py` |
| 5 | computed pictures, no download | are the numbers right, and how good could the answers be? | [`5_synthetic_data.ipynb`](pynq/notebooks/5_synthetic_data.ipynb), `pynq/run.py shapes` |
| 6 | your own things | what can it learn from a few photos? | [the page in the browser](https://vkhs.github.io/Multi-Mode-Smart-FPGA-Camera/#teach), [`camnet/teach.py`](docs/17-your-classes.md), `pynq/camera.py --network mine.npz` |

<p align="center"><a href="docs/01-task.md#13-from-simple-to-medium"><img src="figures/results/samples.png" width="100%"></a></p>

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
| | [References](docs/references.md) | papers, manuals, datasets, tools |

## A short tour

### The network on the processor alone

The reference that the logic has to beat is not a slow program. From a Python loop to NEON code in which no clock is wasted lies a factor of three thousand:

<p align="center"><a href="docs/06-processor.md"><img src="figures/results/ps_ladder.png" width="100%"></a></p>
<p align="center"><a href="docs/06-processor.md#65-the-inner-loop-clock-by-clock"><img src="figures/diagrams/neon.png" width="100%"></a></p>

### Three strategies for the logic

<p align="center"><a href="docs/07-strategies.md"><img src="figures/diagrams/strategies.png" width="100%"></a></p>

What each kind of parallelism is worth, for a wide and for a narrow network:

<p align="center"><a href="docs/07-strategies.md#72-which-loop-to-unroll"><img src="figures/results/pl_ladder.png" width="100%"></a></p>

### One engine for every layer of every profile

<p align="center"><a href="docs/08-engine.md"><img src="figures/diagrams/engine.png" width="100%"></a></p>

Two products share one DSP slice, exactly:

<p align="center"><a href="docs/05-integers.md#53-two-products-in-one-dsp-slice"><img src="figures/diagrams/dsp_packing.png" width="100%"></a></p>

### Modes

Changing the mode means sending other commands. The alternative, another circuit, costs milliseconds:

<p align="center"><a href="docs/09-modes.md"><img src="figures/diagrams/modes.png" width="100%"></a></p>
<p align="center"><a href="docs/09-modes.md#93-the-alternative-reconfiguring-the-fpga"><img src="figures/results/switching.png" width="100%"></a></p>

So the camera can decide within a frame: the fast network answers, and the accurate one is asked only when the fast one is not sure.

<p align="center"><a href="docs/09-modes.md#94-the-adaptive-mode"><img src="figures/results/cascade.png" width="100%"></a></p>

### On the chip

<p align="center"><a href="docs/08-engine.md#88-to-100-mhz"><img src="figures/diagrams/floorplan.png" width="100%"></a></p>

### What a camera meets

Test pictures are cut out, bright and in the middle. The world is not. [Chapter 15](docs/15-tests.md) lets the camera look at films, finds three weak points, and repairs them:

<p align="center"><a href="docs/15-tests.md#153-what-the-demonstrations-have-found"><img src="figures/results/live.png" width="100%"></a></p>

### How good could the answers be?

For photographs nobody can say. For computed pictures it is known to the last pixel, and [Chapter 16](docs/16-synthetic.md) makes use of it: networks whose sums follow from a formula check the reference that everything else is compared with, and a dataset with a best possible observer shows what each mode leaves on the table. The label in the corner marks everything that comes from synthetic data.

<p align="center"><a href="docs/16-synthetic.md#165-how-far-from-the-best"><img src="figures/results/synthetic_limit.png" width="100%"></a></p>

## The repository

| folder | content |
|---|---|
| [`docs/`](docs/README.md) | the seventeen chapters |
| `camnet/` | the networks, their integers, the compiler from a network to commands, the clock model, the generator of the streaming circuit; networks with known answers and synthetic pictures; the lesson for your own classes |
| [`train/`](train/README.md) | training of the supernets, with rounding in the loop |
| [`ps/`](ps/README.md) | the processor-only engine in C++ and NEON |
| [`rtl/`](rtl/README.md), [`hls/`](hls/README.md) | the accelerators in Verilog, the engine in HLS C++ |
| [`overlay/`](overlay/README.md), [`vivado/`](vivado/README.md) | bitstreams, the circuit around the accelerators, two ways to build them |
| [`pynq/`](pynq/README.md) | the program on the board: smoke test, driver, live camera, notebooks |
| [`web/`](web/README.md) | the page for browsers, with the same integers |
| [`demo/`](demo/README.md) | films with known content for the camera, each with marks to meet |
| [`sim/`](sim/README.md), `tb/`, `tests/` | every version against the reference; accidents, networks drawn by lot, changed circuits, networks with known answers |
| [`experiments/`](experiments/README.md), `results/` | the scripts behind the numbers, and the numbers |
| [`figures/`](figures/scripts) | the scripts that draw every figure |
| [`data/`](data/README.md), `weights/` | datasets (downloaded or computed), trained integer networks |

## Run everything

```bash
scripts/run_all.sh          # tests, simulations, experiments, tables, figures; about four hours on two cores
```

GitHub repeats the checks on every push and keeps the results as artifacts: the [smoke test](.github/workflows/smoke.yml) with Python 3.8 to 3.15, through three versions of PYNQ and as 32-bit ARM code; the [demonstrations](.github/workflows/demo.yml) with their films; the [synthetic data](.github/workflows/synthetic.yml) with every single answer; the [page](.github/workflows/page.yml) in a real browser; and the [verification](.github/workflows/ci.yml), from the arithmetic through the simple and the medium datasets to
the gates in the bitstreams.

## Take part

Have you run it on a board, taught it something, or found a mistake? [Tell us](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/issues/new/choose). [CONTRIBUTING](CONTRIBUTING.md) lists eight good first steps, from half an hour without programming to a new circuit, and says which test belongs to which change. If the project is useful to you, a star helps others to find it.

## Cite

Abdolvahab Khalili Sadaghiani, *Multi-Mode Smart FPGA Camera: Configurable Quantized CNN for Real-Time Vision*, Department of Electrical Engineering, Linköping University, 2026. ORCID [0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768). GitHub's button *Cite this repository* has it as BibTeX, from [`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE). The datasets belong to their owners, see [references](docs/references.md#datasets).
