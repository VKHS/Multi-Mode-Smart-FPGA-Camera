# sim · every implementation against the reference

The reference is `camnet/integers.py`, a few dozen lines of NumPy. Everything else has to give the same integers.

| script | compares with the reference |
|---|---|
| `test_ps.py` | the C++ engine of the processor: plain loops, compiler, NEON; on the PC and as ARM code in QEMU |
| `test_rtl.py` | the Verilog engine: every word of every feature map, random and trained networks; `--serial` for the one with one multiplier |
| `test_stream.py` | the design with one circuit per layer |
| `test_hls.py` | the HLS C++ engine |
| `test_overlay.py` | the board program on the overlay: registers, DMA, accelerator, with a fast and with a slow memory |
| `test_bitstream.py` | the same program on the gates that are read back from a `.bit` file |
| `test_negative.py` | does the comparison see a single wrong bit? |

`vectors.py` makes random networks and pictures, `rtl.py` drives the bare accelerator, `board.py` is a simulated PYNQ-Z2 with the interface that `pynq/smartcam.py` expects. The test benches in C++ are in `tb/`. All results go to `results/`.

Needed: `pip install -r requirements.txt`, g++ and [Verilator](https://www.veripool.org/verilator/) 5; for the ARM code `g++-arm-linux-gnueabihf` and `qemu-user`.
