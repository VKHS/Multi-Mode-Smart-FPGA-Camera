# hls · the three accelerators in C++ for Vitis HLS

Each design of [`rtl/`](../rtl/README.md) exists here a second time, as C++. The C++ reads the same words, gives the same words, and works behind the same driver. [Chapter 18](../docs/18-hls.md) explains the code.

| design | C++ | the same in Verilog |
|---|---|---|
| multi-mode engine: 304 products per clock, every network, every mode | [`smart_cam.cpp`](smart_cam.cpp) | [`cam_core.v`](../rtl/cam_core.v) with `cam_control`, `cam_front`, `cam_back`, `cam_chain` |
| one multiplier: the loop nest of the processor program | [`serial_cam.cpp`](serial_cam.cpp) | [`cam_serial.v`](../rtl/cam_serial.v) |
| one circuit per layer: a chain of processes, four bits | [`stream_cam.cpp`](stream_cam.cpp), [`stream_parts.h`](stream_parts.h) | [`cam_stream.v`](../rtl/cam_stream.v) |

| file | content |
|---|---|
| `common.h` | what the designs share: the command of a layer, the constants of a channel, the way from a sum back to eight bits |
| `types.h` | integers with a declared width: `ap_int` for Vitis HLS, plain integers for a normal compiler, or, with `-DCHECK_WIDTHS`, integers that stop the program when a value leaves its range, and memories that stop it when a port would have to serve two addresses in one clock |
| `stream_net.h`, `nets/*.h` | the chains for MNIST, Fashion-MNIST and CIFAR-10: the top function with its processes, queues and weights, written by `camnet/streaming.py`, which also writes the Verilog |
| `tb_cam.cpp` | test bench of all designs: a file of words in, a file of words out, compared with the expected ones |
| `csim/` | stand-ins for two headers of AMD, for the normal compiler |
| `run_hls.tcl` | simulation, synthesis, co-simulation and export with Vitis HLS |

## Run it

With a normal compiler, no tool of AMD needed:

```bash
python sim/test_hls.py                                        # every word of every layer, random networks, all three designs, four kinds of runs
python reproduce.py mnist --parts hls                         # all test pictures of MNIST, all modes
```

With Vitis HLS and Vivado (2022.1 or later; the part `xc7z020clg400-1` needs no licence):

```bash
scripts/amd.sh hls                                            # simulation, synthesis, export of the three designs; reports in results/amd/
scripts/amd.sh hls_smart hls_serial hls_stream                # and the overlays with them: overlay/vivado/*.bit, .hwh
python sim/test_hls.py --keep build/hls && vitis_hls -f hls/run_hls.tcl           # the same by hand; DESIGN=smart, serial or stream; COSIM=1
```

The driver runs with the HLS blocks as with the others, `python3 pynq/run.py mnist --overlay overlay/vivado/smartcam_hls.bit`. They count no clocks, so it shows the time with both transfers.

## What has been checked, and what has not

| | |
|---|---|
| all words of all layers equal to the reference, on random networks of all sizes, with plain integers, with integers that check their width, in a program that stops at the first undefined operation, and with **AMD's own `ap_int`** from its open repository | yes, [`sim/test_hls.py`](../sim/test_hls.py) |
| all 10,000 test pictures of MNIST, Fashion-MNIST, CIFAR-10 and Tiny ImageNet, all modes | yes, [`results/`](../results/README.md) |
| behind the DMA, with the program of the board | yes, in simulation: [`tb/hls_block.sv`](../tb/hls_block.sv) puts the C++ in the place of the Verilog |
| pragmas, bounds of loops, dividers: what a compiler skips and the tool would complain about | yes, as text: [`tests/test_hls_rules.py`](../tests/test_hls_rules.py), and [Section 18.6](../docs/18-hls.md#186-what-no-compiler-says) |
| the Tcl scripts | run through with a stand-in for the tools ([`tests/test_amd.py`](../tests/test_amd.py)), not with the tools |
| synthesis: resources, clock, initiation intervals | **no.** Vitis HLS was not at hand. No number of it is quoted anywhere; if you have it, `scripts/amd.sh hls` and [a pull request with `results/amd/`](../CONTRIBUTING.md) would close the gap |
