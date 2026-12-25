# vivado · the overlays with AMD's tools

`overlay/` holds finished bitstreams. This script is the second way to them: it creates a block design (processing system, AXI DMA, two SmartConnects, the accelerator), implements it and writes
`overlay/vivado/smartcam.bit` and `.hwh`:

```bash
vivado -mode batch -source vivado/build.tcl -tclargs multi 100
vivado -mode batch -source vivado/build.tcl -tclargs serial 100
# also stream_fashion, stream_cifar10
vivado -mode batch -source vivado/build.tcl -tclargs stream 100
# the C++ version, after hls/run_hls.tcl; also hls_serial, hls_stream
vivado -mode batch -source vivado/build.tcl -tclargs hls_smart 100
# everything, with reports in results/amd/
scripts/amd.sh
```

## Before the first run

```bash
# once; of Python the steps need only NumPy
python3 -m venv .venv && .venv/bin/pip install numpy
# in every new terminal: first the file of your version, for Vitis and for Vivado, then Python
source <folder of the tool>/settings64.sh
. .venv/bin/activate
# does Vivado know the chip? This has to print xc7z020clg400-1; scripts/amd.sh asks as well
vivado -mode batch -nojournal -nolog -source vivado/part.tcl
```

* **Devices.** An installation that was made for another family does not know the chip. *Help, Add Design Tools or Devices* in Vivado adds the Zynq-7000 devices
  ([UG973](https://docs.amd.com/r/en-US/ug973-vivado-release-notes-install-license)).
* **Licence.** Up to version 2025.2 none is needed for this chip. From 2026.1 on, Vivado asks for a licence file also in its free edition, *BASIC*. It contains all devices of the 7 series and has to be
  [renewed every year](https://www.amd.com/en/products/software/adaptive-socs-and-fpgas/vivado/vivado-licensing-options.html), for nothing.

## What comes out

The driver runs with both, because the DMA in [`overlay/rtl/`](../overlay/rtl) has the register map of AMD's: `open_board("overlay/vivado/smartcam.bit")`. The extra registers (identification, clock counter, state) exist
only in the DMA of this repository; with AMD's the driver takes the clocks from the status word of the engine.

Vivado was not available for this repository: the script follows the documented Tcl commands and has been tried with a stand-in for the tool ([`tests/test_amd.py`](../tests/test_amd.py)), not with the tool itself. The wrapper [`cam_axis.v`](cam_axis.v) has been checked with Verilator and Yosys.
