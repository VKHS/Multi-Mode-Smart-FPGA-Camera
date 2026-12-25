# Changes

## 1.0.0

The first complete version: one circuit for a whole family of quantized networks, on the processor and in the logic of a PYNQ-Z2.

**For a board**, take the file `smartcam-1.0.0-pynq-z2.zip`. It holds the five bitstreams with their `.hwh` files, the trained networks, the programs and the notebooks. `START.txt` in it has the first commands. Nothing else is needed, and no Vivado.

**For one dataset**, take its file: `smartcam-1.0.0-mnist.zip`, `-fashion-mnist.zip`, `-cifar-10.zip` or `-tiny-imagenet.zip`. One folder with everything: every answer, all sums, networks, sources in Python, C++, Verilog and HLS C++, test bench, bitstreams. The repository in the same state has the tags `mnist-v1.0.0`, `fashion-mnist-v1.0.0`, `cifar-10-v1.0.0` and `tiny-imagenet-v1.0.0`.

* Four modes, changed from one picture to the next without a clock of waiting, for four datasets: MNIST, Fashion-MNIST, CIFAR-10 and Tiny ImageNet with 200 classes.
* Three strategies for the logic with one driver: one multiplier, one large engine, one circuit per layer. Each of them in Verilog and in HLS C++, and the same networks on the two ARM cores with NEON.
* `python reproduce.py <dataset>` takes all 10,000 test pictures through every implementation and compares every sum with the published ones.
* A test bench in plain Verilog with real pictures, for any simulator; scripts for Vitis HLS and Vivado; a container with fixed versions.
* Five bitstreams from open tools. GitHub's processors build them again from the Verilog, the same to the last bit.
* Your own classes on the same bitstream, taught in the browser, on a PC, or in a fork on GitHub's processors.
* [A page](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/blob/main/web/README.md) that computes the same integers in a browser.
* Nineteen [chapters](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/blob/main/docs/README.md) and five notebooks; every number in them comes from a script.

The bitstreams have been read back into gates and simulated together with the driver. They have not been in a real chip yet, and nobody has run the HLS code through Vitis HLS yet. If you have a board or the tools, [tell us how it went](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/issues/new?template=board-report.yml).
