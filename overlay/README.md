# overlay · bitstreams and hardware descriptions for the PYNQ-Z2

| file | design | what it computes |
|---|---|---|
| **`smartcam.bit`**, `smartcam.hwh` | the multi-mode engine | every profile of every network, in any order; this is the camera |
| `smartcam_serial.bit`, `.hwh` | one multiplier | the same networks, a hundred times slower |
| `smartcam_stream.bit`, `.hwh` | one circuit per layer | one network for MNIST, up to 92,000 pictures per second |
| `smartcam_stream_fashion.bit`, `.hwh` | one circuit per layer | the same for Fashion-MNIST; a different network is a different file |
| `smartcam_stream_cifar10.bit`, `.hwh` | one circuit per layer | one network for CIFAR-10, in colour, up to 24,000 pictures per second |

Each `.bit` is a complete configuration of the XC7Z020-1CLG400C. The `.hwh` next to it tells PYNQ what is inside: the registers at `0x4040_0000`, their names, and FCLK0 at 100 MHz. How to use them: [chapter 14](../docs/14-board.md). How the bits were checked:
[Section 12.4](../docs/12-verification.md#124-the-bits-themselves).

<!-- table:overlays -->
| file | look-up tables | flip-flops | DSP slices | block memories | possible clock | clock used |
|---|---:|---:|---:|---:|---:|---:|
| `smartcam.bit` | 10,379 (20 %) | 10,343 (10 %) | 176 (80 %) | 114 (81 %) | 114 MHz | 100 MHz |
| `smartcam_serial.bit` | 3,473 (7 %) | 2,977 (3 %) | 2 (1 %) | 114 (81 %) | 112 MHz | 100 MHz |
| `smartcam_stream.bit` | 15,424 (29 %) | 11,751 (11 %) | 76 (35 %) | 0 (0 %) | 134 MHz | 100 MHz |
| `smartcam_stream_fashion.bit` | 15,371 (29 %) | 11,670 (11 %) | 70 (32 %) | 0 (0 %) | 136 MHz | 100 MHz |
| `smartcam_stream_cifar10.bit` | 27,293 (51 %) | 16,829 (16 %) | 82 (37 %) | 0 (0 %) | 123 MHz | 100 MHz |
<!-- end -->

| file | content |
|---|---|
| `SHA256SUMS` | check sums of the files, for the [smoke test](../docs/15-tests.md#151-the-smoke-test): a `.bit` that was copied as text is damaged |
| `rtl/` | the overlay around the accelerator: `cam_overlay.v` (processing system, clock, reset), `cam_pl.v` (everything between the ports), `cam_regs.v` (register port), `cam_dma.v` (two DMA channels) |
| `pynq_z2.xdc` | the LEDs, the only pins |
| `build.sh`, `floorplan*.txt`, `nextpnr.patch` | Verilog to bitstream with open-source tools |
| `bitstream.py` | features of the routed design ↔ configuration frames ↔ `.bit` file |
| `hwh.py` | writes the `.hwh` |
| `readback.py` | `.bit` file → switches and cells → Verilog of gates, for `sim/test_bitstream.py` |
| `summary.py` | resources, clock and cell positions of a run |

## Build them again

```bash
export NEXTPNR=/path/to/nextpnr-himbaechel PRJXRAY_DB=/path/to/prjxray-db
# also: serial, stream, stream_fashion, stream_cifar10
overlay/build.sh multi
# simulate what is in the file
python sim/test_bitstream.py build/overlay/multi/smartcam.bit --database $PRJXRAY_DB
```

With the tools below the files come out with the SHA-256 in `SHA256SUMS`. The workflow [`bitstreams`](../.github/workflows/bitstreams.yml) shows it on GitHub's processors, and [Section 19.6](../docs/19-reproduce.md#196-the-bitstreams-from-the-verilog-to-the-last-bit) says what had to be arranged for it.

| tool | version | what for |
|---|---|---|
| [Yosys](https://github.com/YosysHQ/yosys) | 0.33 | synthesis |
| [nextpnr](https://github.com/YosysHQ/nextpnr), himbaechel architecture, Xilinx back end | commit `0989c9d` and `nextpnr.patch` | place and route |
| [Project X-Ray database](https://github.com/openXC7/prjxray-db) | commit `8d6875c`, part `xc7z020clg400-1` | meaning of every configuration bit, wires, delays |

```bash
git clone --recursive https://github.com/YosysHQ/nextpnr && cd nextpnr
git checkout 0989c9d && git apply /path/to/this/repository/overlay/nextpnr.patch
cmake . -B build -DARCH=himbaechel -DHIMBAECHEL_UARCH=xilinx \
      -DHIMBAECHEL_PRJXRAY_DB=$PRJXRAY_DB -DHIMBAECHEL_XILINX_DEVICES=xc7z020
cmake --build build -j2
```

The patch does five things. It adds the timing of the processing system's ports GP0 and HP0, taken from the same database, so that paths to and from the processor are optimised and reported like all others, a file with regions of the chip for parts of the design (`floorplan`),
a factor for the space that the placer gives to every cell (`spread`), and a warmer start for the annealing that ends the placement (`anneal`). And it lets the router work on the parts of the chip one after the other. As threads they meet at long wires that reach into two parts, and then two runs can give two circuits.

The warmer start matters where a design fills half of the chip. There the step that puts every cell into a legal place tears neighbours apart, and an annealing that takes only improvements within three tiles does not bring them
together again. When it begins with moves over twelve tiles and accepts some that are worse, the wires of the CIFAR-10 chain get 38 % shorter, and that decides whether there is a file at all: with the same netlist and the same seed the router finished after twelve rounds, and without the option it still had 1,442 wires in use twice after eleven, more than after six. `bitstream.py` is written from the description of the file format in AMD's configuration guide [UG470](https://docs.amd.com/r/en-US/ug470_7Series_Config).

Yosys 0.33 connects the parity inputs of a block memory with 72 data bits wrongly ([Section 12.4](../docs/12-verification.md#124-the-bits-themselves)). The design avoids that shape, so the version does not matter. The same holds for 36 Kb memories with a single data bit, for which nextpnr leaves out configuration bits.
