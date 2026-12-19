# rtl · three accelerators, one protocol

| file | content |
|---|---|
| `cam_core.v` | **multi-mode engine**, top |
| `cam_control.v` | reads the stream of headers, tables and commands, drives everything else; shared with `cam_serial.v` |
| `cam_front.v` | front end: addresses, windows, 48 products per clock for the depthwise step |
| `cam_back.v` | back end: ring, 256 products per clock for the pointwise step, sums of the classes |
| `cam_chain.v` | cascade of DSP slices with two products each |
| `cam_lane.v` | from a sum to the next activation: one DSP slice and a shifter, seven clocks |
| `cam_mem.v` | feature memory, weights, constants |
| `cam_serial.v` | **one multiplier**, the same commands |
| `cam_stream.v` | **one circuit per layer**: windows, layers, classes, and a top with the same protocol |
| `cam_stream_net.v` | the network for `cam_stream.v`, written by `camnet/streaming.py` |

All three have the ports of two AXI streams with 64 bits. The words: [Section 9.1](../docs/09-modes.md#91-what-does-the-chip-need-to-know), and the header of `cam_control.v`. How the engine works: [chapter 8](../docs/08-engine.md); the streaming design: [chapter 10](../docs/10-streaming.md).

The code is plain Verilog-2005 without vendor primitives. Multipliers, cascades and memories are written so that synthesis finds the hard blocks.

```bash
python sim/test_rtl.py                 # needs Verilator
python syn/synth.py                    # needs Yosys
```
