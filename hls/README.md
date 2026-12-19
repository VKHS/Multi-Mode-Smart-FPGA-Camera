# hls · the engine in C++

`smart_cam.cpp` computes what `rtl/cam_core.v` computes and reads the same stream, written for Vitis HLS ([Section 8.9](../docs/08-engine.md#89-the-same-engine-in-hls-c)).

| file | content |
|---|---|
| `smart_cam.cpp`, `smart_cam.h` | the engine: tables, picture, layers, classes |
| `types.h` | integers with a declared width. For HLS they are `ap_int`; for a normal compiler they are plain integers, or, with `-DCHECK_WIDTHS`, a class that stops the program when a value leaves its range |
| `tb_smart_cam.cpp` | test bench: a file with the words of the stream in, a file with the answers out |
| `csim/hls_stream.h` | a stand-in for AMD's header, for the normal compiler |
| `run_hls.tcl` | simulation, synthesis and export with Vitis HLS |

```bash
python sim/test_hls.py                 # with g++: all profiles, native and with checked widths
cd hls && vitis_hls -f run_hls.tcl     # with AMD's tools
```

Vitis HLS was not available for this repository: the pragmas and the script follow the documentation, and no synthesis report of them is quoted anywhere.
