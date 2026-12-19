# vivado · the overlays with AMD's tools

`overlay/` holds finished bitstreams. This script is the second way to them: it creates a block design (processing system, AXI DMA, two SmartConnects, the accelerator), implements it and writes
`overlay/vivado/smartcam.bit` and `.hwh`:

```bash
vivado -mode batch -source vivado/build.tcl -tclargs multi 100
vivado -mode batch -source vivado/build.tcl -tclargs serial 100
vivado -mode batch -source vivado/build.tcl -tclargs stream 100
```

The driver runs with both, because the DMA in [`overlay/rtl/`](../overlay/rtl) has the register map of AMD's: `open_board("overlay/vivado/smartcam.bit")`. The extra registers (identification, clock counter, state) exist
only in the DMA of this repository; with AMD's the driver takes the clocks from the status word of the engine.

Vivado was not available for this repository: the script follows the documented Tcl commands and has not been run. The wrapper [`cam_axis.v`](cam_axis.v) has been checked with Verilator and Yosys.
