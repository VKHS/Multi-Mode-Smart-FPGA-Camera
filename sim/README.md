# sim · every implementation against the reference

The reference is `camnet/integers.py`, a few dozen lines of NumPy. Everything else has to give the same integers.

| script | compares with the reference |
|---|---|
| `test_ps.py` | the C++ engine of the processor: plain loops, compiler, NEON; on the PC, as ARM code in QEMU, and in programs that stop at undefined operations and at races between threads |
| `test_rtl.py` | the Verilog engine: every word of every feature map, random and trained networks; `--serial` for the one with one multiplier |
| `test_stream.py` | the design with one circuit per layer, for random networks and for the three of this repository |
| `test_hls.py` | the three designs in HLS C++, with plain integers, with integers that check their width, in a program that stops at undefined operations, and with AMD's `ap_int` |
| `test_plain.py` | the test bench in plain Verilog, `tb/tb_smartcam.v`, with real pictures from memory files; for any simulator; registers and memories begin with zeros, random or unknown values |
| `test_overlay.py` | the board program on the overlay: registers, DMA, accelerator, with a fast and with a slow memory |
| `test_bitstream.py` | the same program on the gates that are read back from a `.bit` file |
| `test_negative.py` | does the comparison see a single wrong bit? |

Three more ask what happens when things are not as they should be ([chapter 15](../docs/15-tests.md)):

| script | question |
|---|---|
| `test_faults.py` | <!-- v:accidents -->2,202<!-- /v --> accidents: damaged words, a memory that refuses or sleeps, resets at any time, random words as commands. Does a wrong answer ever pass without a word? |
| `test_shapes.py` | <!-- v:shapes networks -->400<!-- /v --> networks drawn by lot. Does the engine compute every word, and does the clock model know every clock? |
| `test_mutants.py` | <!-- v:changes all -->120<!-- /v --> small changes of the Verilog, one at a time. Would the tests notice a wrong circuit? |

And one needs no reference at all ([chapter 16](../docs/16-synthetic.md)):

| script | question |
|---|---|
| `test_known.py` | networks made by hand count dots, find the direction of a line, move bytes. Their answers are known from a formula. Does every version give them, and would an error in the reference itself be noticed? |

Two are about the page for browsers and about networks with classes of your own ([chapter 17](../docs/17-your-classes.md)):

| script | question |
|---|---|
| `test_web.py` | does the version for browsers give the same sums, maps, frames and clocks? Does a network that was taught in JavaScript work in Python and in the simulated chip? |
| `test_mine.py` | your own network in the simulated chip: every sum against the reference |

All of this with complete test sets: [`reproduce.py`](../docs/19-reproduce.md).

`vectors.py` makes random networks and pictures, `rtl.py` drives the bare accelerator, `hls.py` compiles the C++ of `hls/` into programs with the same interface, `board.py` is a simulated PYNQ-Z2 with the interface that `pynq/smartcam.py` expects: a memory, a cache, and accidents on request. `pynq_device.py` lets PYNQ's own Python code run on it. The test benches in C++ are in `tb/`. All results go to `results/`.

Needed: `pip install -r requirements.txt`, g++ and [Verilator](https://www.veripool.org/verilator/) 5; for the ARM code `g++-arm-linux-gnueabihf` and `qemu-user`.
