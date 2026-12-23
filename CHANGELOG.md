# Changes

## 1.0.0

The first complete version: one circuit for a whole family of quantized networks, on the processor and in the logic of a PYNQ-Z2.

**For a board**, take the file `smartcam-1.0.0-pynq-z2.zip`. It holds the four bitstreams with their `.hwh` files, the trained networks, the programs and the notebooks. `START.txt` in it has the first commands. Nothing else is needed, and no Vivado.

* Four modes, changed from one picture to the next without a clock of waiting, for four datasets: MNIST, Fashion-MNIST, CIFAR-10 and Tiny ImageNet with 200 classes.
* Three strategies for the logic with one driver (one multiplier, one large engine, one circuit per layer), and the same networks on the two ARM cores with NEON.
* Your own classes on the same bitstream, taught in the browser, on a PC, or in a fork on GitHub's processors.
* [A page](https://vkhs.github.io/Multi-Mode-Smart-FPGA-Camera/) that computes the same integers in a browser.
* Seventeen [chapters](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/blob/main/docs/README.md) and five notebooks; every number in them comes from a script.

The bitstreams have been read back into gates and simulated together with the driver. They have not been in a real chip yet. If you have a board, [tell us how it went](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/issues/new?template=board-report.yml).
