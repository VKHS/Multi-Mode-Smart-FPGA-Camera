# 19 · Every result once more

*Can I get the same numbers on my own computer?*

Yes, and not only similar ones: the same integers, bit for bit. One command takes a dataset through every implementation of this project and compares.

```bash
sudo apt-get install -y g++ verilator qemu-user g++-arm-linux-gnueabihf
pip install -r requirements.txt
python reproduce.py mnist               # or fashion-mnist, cifar-10, tiny-imagenet
```

<p align="center"><img src="../figures/diagrams/reproduce.png" alt="What reproduce.py does: the test pictures go through the processor versions, the Verilog, the HLS C++ and the complete system, every sum is compared, and pages, badges and artifacts follow." width="100%"></p>

## 19.1 What runs

| part | side | implementations | pictures per mode |
|---|---|---|---|
| `reference` | PS | Python with NumPy: the definition of the arithmetic | 10,000 |
| `ps` | PS | C++ three times, plain loops, vectors by the compiler, vectors by hand; on this PC, and as machine code of the board's Cortex-A9 in QEMU | 10,000 |
| `rtl` | PL | Verilog, multi-mode engine | 10,000 |
| `serial` | PL | Verilog, one multiplier; up to 24 million clocks per picture, so by default it stops earlier (`--serial 10000` for all, `--share 1/2` and `--share 2/2` for two machines; the pages in [`results/`](../results/README.md) have all) | 1,000 |
| `stream` | PL | Verilog, one circuit per layer | 10,000 |
| `hls` | PL | C++ for Vitis HLS, all three designs, with plain integers; the first 200 pictures (one multiplier: 50) again with AMD's `ap_int` | 10,000 |
| `system` | PS + PL | the program of the board, DMA and accelerator on a simulated PYNQ-Z2, designs in Verilog and in C++; the Verilog with one multiplier gets 20 pictures | 1,000 |

`--parts` and `--modes` choose, `--pictures 200` gives a quick look at everything in four minutes on two cores (`make quick`). A part whose tools are missing says so and is left out.

## 19.2 What is compared

The chain has no gap in which a wrong number could hide:

1. **The pictures.** The test set comes from its official server or a mirror; the SHA-256 of its pixels has to be the one in [`camnet/data.py`](../camnet/data.py).
2. **The weights.** The files in [`weights/`](../weights) have the SHA-256 that stands in `results/<dataset>/summary.json`.
3. **The sums.** Every implementation gives the sums of all classes for every picture: a hundred thousand integers per mode for ten classes. Each of them is compared, and the whole block (picture after picture, 32 bits per sum, the lowest byte first) has a SHA-256, too.
4. **Everything else.** Answers, confidence, confusion matrices and accuracy follow from the sums. `reproduce.py` computes them again and compares the files in `results/<dataset>/` byte for byte.
5. **The clocks.** The counters in the Verilog have to show what the [model](08-engine.md#85-who-waits-for-whom) says, to the clock.

The verdict stands in the last line: `reproduced`, or `NOT reproduced` with the reasons.

## 19.3 The four datasets: tag, page, artifact

Every dataset has a tag, and under this name everything that belongs to it: a page with the results, a workflow that runs all of the above on GitHub's processors, a badge, and an artifact.

<!-- table:datasets -->
| dataset,&nbsp;tag,&nbsp;last&nbsp;run | `eco` % | `fast` % | `balanced` % | `accurate` % | `stream` % | sums compared, all equal |
|---|---:|---:|---:|---:|---:|---:|
| **[MNIST](../results/mnist/README.md)**<br>[![mnist](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/mnist.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/mnist.yml?query=branch%3Amain) | 97.89 | 98.55 | 98.94 | 99.48 | 98.73 | 4,852,800 |
| **[Fashion-MNIST](../results/fashion-mnist/README.md)**<br>[![fashion-mnist](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/fashion-mnist.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/fashion-mnist.yml?query=branch%3Amain) | 86.57 | 88.59 | 89.52 | 92.40 | 88.75 | 4,852,800 |
| **[CIFAR-10](../results/cifar-10/README.md)**<br>[![cifar-10](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml?query=branch%3Amain) | 75.54 | 81.29 | 84.65 | 89.62 | 82.12 | 4,852,800 |
| **[Tiny ImageNet](../results/tiny-imagenet/README.md)**<br>[![tiny-imagenet](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/tiny-imagenet.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/tiny-imagenet.yml?query=branch%3Amain) | 32.48 | 38.87 | 42.18 | 47.80 |  | 90,616,000 |
<!-- end -->

| under the tag, for example `cifar-10` | what it is |
|---|---|
| [`results/cifar-10/`](../results/cifar-10/README.md) | the page, all 10,000 answers of every mode, confusions, layers |
| [`.github/workflows/cifar-10.yml`](../.github/workflows/cifar-10.yml) | runs when something changes that could change a result, or by hand: *Actions, cifar-10, Run workflow* |
| artifact `cifar-10` of each run | one folder with everything: networks, sources in Python, C++, Verilog and HLS C++, bitstreams, the sums of all pictures, the maps of the first picture. It runs on its own |
| `smartcam-<version>-cifar-10.zip` in every [release](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/releases), and the tag `cifar-10-v<version>` | the same folder as a file, and the repository in the same state |

The tags `synthetic` and `real` stand above them: `synthetic` for computed pictures whose truth is known ([chapter 16](16-synthetic.md)), `real` for these four.

## 19.4 In any simulator

The simulations of this project use Verilator, driven from Python. Whoever has another simulator can do without both: [`tb/tb_smartcam.v`](../tb/tb_smartcam.v) is a test bench in plain Verilog that reads its words from memory files and judges itself.

```bash
# Icarus Verilog
iverilog -g2005 -s tb_smartcam -o build/sim rtl/*.v tb/tb_smartcam.v && vvp build/sim
# Vivado
xvlog rtl/*.v tb/tb_smartcam.v && xelab tb_smartcam -s sim && xsim sim -R
# ModelSim, Questa
vlog rtl/*.v tb/tb_smartcam.v && vsim -c tb_smartcam -do "run -all; quit"
```

| files in [`tb/vectors/`](../tb/vectors) | accelerator | pictures |
|---|---|---|
| `mnist_in.hex`, `mnist_out.hex` | multi-mode engine | the first test picture of MNIST, in all four modes |
| `fashion_...`, `cifar10_...` | multi-mode engine | the same for Fashion-MNIST and CIFAR-10: `vvp build/sim +in=tb/vectors/cifar10_in.hex +out=tb/vectors/cifar10_out.hex` |
| `mnist_serial_...` | one multiplier, compiled with `-DSERIAL` | the first digit, mode `eco` |
| `mnist_stream_...` | one circuit per layer, `-DSTREAM` | the first three digits, one behind the other |
| `fashion_stream_...`, `cifar10_stream_...` | the same with `rtl/nets/fashion.v` or `cifar10.v` in the place of `rtl/cam_stream_net.v` | the first two garments, the first two photos |

`+gaps` makes sender and receiver pause at random, `+vcd` writes the waves of the ports. [`sim/test_plain.py`](../sim/test_plain.py) writes the files and runs all of them with Icarus and Verilator, in Verilator also with random numbers in all registers and memories before the reset.

The second simulator has paid for itself. The first run in Icarus gave wrong sums in every layer, although Verilator, Yosys and the gates in the bitstream agreed. A sum with 20 bits was connected to a port with 25; Icarus 12 fills the missing bits of such an expression with zeros, the others with its sign, as the standard asks. One line with an
explicit width ended the argument, and now a warning about a width counts as an error.

## 19.5 Your own version, layer by layer

You write the engine in VHDL, or in Rust, or you change the Verilog? Then the sums at the end say only *that* something is wrong. [`results/mnist/layers.csv`](../results/mnist/layers.csv) says *where*: for every layer of every mode it holds the sum of all bytes and the SHA-256 of the map that the first test picture leaves there. The maps themselves are in the artifact,
`first_picture/<mode>.npz`, or a few lines away:

```python
from camnet import data
from camnet.integers import Network, run

net, maps = Network.load("mnist"), []
x = data.load("mnist", "test").x_test[:1]
sums = run(net, "w100_r32", x, maps)
# maps[0]: behind the depthwise step of layer 1, maps[1]: behind the pointwise step, ...
```

## 19.6 The bitstreams, from the Verilog to the last bit

The files in [`overlay/`](../overlay/README.md) can be made again as well, and they come out with the same SHA-256:

```bash
export NEXTPNR=/path/to/nextpnr-himbaechel PRJXRAY_DB=/path/to/prjxray-db
overlay/build.sh serial          # or multi, stream, stream_fashion, stream_cifar10
cd build/overlay/serial && grep serial ../../../overlay/SHA256SUMS | sha256sum -c
```

[`overlay/README.md`](../overlay/README.md#build-them-again) says where the tools come from. The workflow [`bitstreams`](../.github/workflows/bitstreams.yml) does it on GitHub's processors for all five files: it compiles nextpnr from its source, goes from the Verilog to the bits, and compares.

Equal bits do not come by themselves. Three things had to be arranged:

* **Each design reads its own files only.** Yosys numbers its cells, and one more line in a file that the design does not even use gives other numbers, another order, another placement.
* **One quarter after the other.** The router of nextpnr divides the chip into quarters and works on them at the same time. Long wires belong to two quarters, and who comes first is a matter of luck. Of three designs that were built on two machines, two came out equal and the largest did not. With [`nextpnr.patch`](../overlay/nextpnr.patch) the quarters take turns.
* **No clock on the wall.** The date in the files is fixed.

## 19.7 What is not the same everywhere

* **Training.** A sum of floating-point numbers depends on the order of its terms, and the order depends on the processor. Training again gives networks that are as good, but not equal. That is why the weights are part of the repository, and everything behind them is made of integers. The commands stand on the page of each dataset.
* **Other versions of the tools.** Another Yosys or nextpnr gives another circuit with the same function. For that case there is a check that needs no equal bits: it [reads them back into gates](12-verification.md#124-the-bits-themselves) and compares sums.
* **Times of the processor.** Clocks of the logic are exact. Milliseconds on the Cortex-A9 come from a [model with two ends](06-processor.md#67-how-the-times-were-obtained), until somebody measures them on a board.

## 19.8 The same machine

[`requirements.lock`](../requirements.lock) holds the exact versions of all Python packages, and the [`Dockerfile`](../Dockerfile) a complete machine: Ubuntu 24.04 with Verilator, Icarus Verilog, Yosys, QEMU and the ARM compiler.

```bash
docker build -t smartcam . && docker run --rm -v "$PWD/data:/smartcam/data" smartcam mnist
```

---
[Contents](README.md) · previous: [18 · The three accelerators in HLS C++](18-hls.md) · [References](references.md)
