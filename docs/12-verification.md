# 12 · Verification: the same numbers everywhere

An accelerator is easy to get almost right. A network forgives small errors: with one wrong bit in a table it still recognises most digits, only a little worse. Accuracy is therefore a bad test. The test used here is **equality**: every version computes the same integers, so every number can be compared.

<p align="center"><img src="../figures/diagrams/checks.png" alt="The chain of comparisons: PyTorch, NumPy reference, Verilog, overlay, bitstream, each compared with the one before; beside them the processor engine, the HLS C++, the clock model and the parsers of PYNQ." width="100%"></p>

## 12.1 What is compared

<!-- table:checks -->
| from → to | compared | script | result |
|---|---|---|---|
| PyTorch in training → integers | accuracy on 10,000 pictures | [`experiments/accuracy.py`](../experiments/accuracy.py) | see [Section 4.4](04-training.md#44-rounding-in-the-loop) |
| integers → processor engine, PC and ARM code | every sum of the classes | [`sim/test_ps.py`](../sim/test_ps.py) | equal |
| integers → multi-mode engine | every word of every map | [`sim/test_rtl.py`](../sim/test_rtl.py) | 875,440 words equal |
| the same with trained networks and test pictures | every word of every map | `sim/test_rtl.py --trained` | 594,400 words equal |
| the same with 400 architectures drawn by lot | every word of every map, clocks | [`sim/test_shapes.py`](../sim/test_shapes.py) | 3,503,401 words equal |
| a formula → integers and every version of them | sums of networks made by hand, bytes that only move | [`sim/test_known.py`](../sim/test_known.py), [Chapter 16](16-synthetic.md) | 7,437,532 numbers right |
| integers → one multiplier | every word of every map | `sim/test_rtl.py --serial` | 34,968 words equal |
| integers → one circuit per layer | every sum | [`sim/test_stream.py`](../sim/test_stream.py) | 13,330 sums equal |
| integers → HLS C++, three designs | every word of every map | [`sim/test_hls.py`](../sim/test_hls.py) | 934,104 words equal |
| everything above with all test pictures of four datasets | every sum | [`reproduce.py`](../reproduce.py), [Chapter 19](19-reproduce.md) | 105,174,400 sums equal |
| driver + DMA + accelerator, three designs, fast and slow memory | sums, clocks, registers | [`sim/test_overlay.py`](../sim/test_overlay.py) | 5,360 sums equal |
| the same with damaged words, a memory that sleeps, resets at any time | sums, clocks | [`sim/test_faults.py`](../sim/test_faults.py) | 2,202 accidents, not one wrong answer |
| the bits of the `.bit` files, read back into gates | sums, clocks, registers | [`sim/test_bitstream.py`](../sim/test_bitstream.py) | 980 sums equal |
<!-- end -->

Random networks reach the corners of the arithmetic better than trained ones: negative sums, sums that overflow the range of a byte, weights of −127 and 127 only, all widths, all sizes, maps with an odd number of columns, maps that overlap in the memory. Trained networks then show that the real thing works, with real pictures.

The streams are also interrupted at random, on both sides, because a DMA does that. The results have to stay the same.

They must not depend on luck either. The [plain test bench](19-reproduce.md#194-in-any-simulator) begins with zeros, with unknown values and with random numbers in all registers and memories: the circuits do not care what was there before the reset. The C++ for the processor and for HLS also runs in programs that stop at the first undefined
operation, at the first access outside of an array and at the first number that two threads use at the same time (GCC's sanitizers). None of them stops.

Equality has a weak spot: if the reference were wrong, everything would be equally wrong. That is why one row of the table needs no reference. The answers of its networks [follow from a formula](16-synthetic.md#161-networks-whose-answers-are-known), and an error in the reference would show at once.

## 12.2 Does the test see an error?

A test that never fails proves nothing. So single bits were changed on purpose, in the tables that go to the chip but not in the reference ([`sim/test_negative.py`](../sim/test_negative.py)):

<!-- table:negative -->
| change in the tables of the chip | words that differ, of 7,700 |
|---|---:|
| nothing | 0 |
| lowest bit of one pointwise weight | 937 |
| lowest bit of one depthwise weight | 2,072 |
| lowest bit of a weight in the first layer | 4,630 |
| bit 9 of one offset | 3,499 |
<!-- end -->

## 12.3 The clocks

`camnet/clocks.py` predicts the clocks of a picture from the sizes alone. In every run without interruptions the prediction equals the counter in the Verilog. This makes the clock counts of the other chapters checkable, and it allows the questions of [Section 7.3](07-strategies.md#73-other-sizes) about engines that were never built.

## 12.4 The bits themselves

The bitstreams of this repository are not made by AMD's tools but by open-source ones: Yosys, nextpnr, and a writer for the bit file in [`overlay/bitstream.py`](../overlay/bitstream.py) that uses the database of Project X-Ray. From the same Verilog they come out [the same to the last bit](19-reproduce.md#196-the-bitstreams-from-the-verilog-to-the-last-bit), here and on GitHub's processors. But equal is not yet right, and that is one more reason for a test that goes to the end.

[`overlay/readback.py`](../overlay/readback.py) reads a `.bit` file and turns it back into a circuit: every configuration bit that is set becomes a switch, a truth table, a flip-flop, a memory, or a DSP slice. It uses no file of the synthesis or the placement. The result is Verilog, and it goes into the same simulation as the original, with the
same Python driver.

This test found two errors that every other test had passed. In the first bitstream of the engine the clocks were right and all sums were wrong. The trace led to the constants: bits 53 and 62 of each 64-bit word were lost. Yosys 0.33 connects four parity inputs of a block memory with 72 data bits to the wrong wires; one digit in a library file is
wrong (`71` instead of `72`). The Verilog was right, its simulation was right, and the chip would have been wrong. The tables now use memories of 32 bits, where the faulty line is never used, and they take the same space.

The second one showed in the same way, with one multiplier in the chip. Its weights lay in memories of 32,768 × 1 bit. A 36 Kb block with one data bit needs further configuration bits (in the database: `BRAM36_READ_WIDTH_B_1`, `BRAM36_WRITE_WIDTH_A_1`), and nextpnr does not write them. The weights now lie in memories of
16,384 × 2 bits. On a board both errors would have looked the same: plausible times, senseless answers, and nothing that points to a memory.

<!-- table:bitstream -->
| read back from | switches | look-up tables | flip-flops | DSPs | block RAMs | sums | errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| `smartcam.bit` | 257,371 | 10,633 | 10,343 | 176 | 114 | 720 | 0 |
| `smartcam_serial.bit` | 108,818 | 4,100 | 2,977 | 2 | 114 | 80 | 0 |
| `smartcam_stream.bit` | 230,799 | 19,007 | 11,751 | 76 | 0 | 60 | 0 |
| `smartcam_stream_fashion.bit` | 225,256 | 18,896 | 11,670 | 70 | 0 | 60 | 0 |
| `smartcam_stream_cifar10.bit` | 411,083 | 29,462 | 16,829 | 82 | 0 | 60 | 0 |
<!-- end -->

The files hold more look-up tables than the netlists in [Section 13.3](13-results.md#133-resources), because some of them only pass a signal on to a carry chain or a flip-flop.

## 12.5 What remains open

No board was at hand. Simulation cannot show the voltage, the temperature, or the DDR3 controller. The timing analysis says that all paths are faster than 100 MHz with the delays that the open-source tools know; those delays are measured by the community, not guaranteed by AMD. The [smoke test](15-tests.md#151-the-smoke-test) repeats the comparison on the board, part by part, and the
[first notebook](../pynq/notebooks/1_first_steps.ipynb) explains it word by word. They are the first things to run.

[Chapter 15](15-tests.md) asks harder questions: what happens when a word is damaged on its way, what the engine does with networks that nobody has designed, whether the tests would notice a wrong circuit, and what PYNQ's own software makes of all this.

## 12.6 Run it

```bash
python -m pytest -q tests          # the tests of all parts, two minutes
python sim/test_rtl.py             # every word of every layer, all tasks and profiles
python sim/test_rtl.py --serial
python sim/test_rtl.py --trained --images 2
python sim/test_stream.py          # one circuit per layer
python sim/test_hls.py             # the three designs in C++
python sim/test_ps.py              # the processor engine, on the PC and as ARM code
python sim/test_plain.py           # plain Verilog, real pictures, Icarus and Verilator
python sim/test_overlay.py         # the board program on the simulated overlays
python sim/test_bitstream.py overlay/smartcam.bit --database prjxray-db
python sim/test_faults.py          # accidents (chapter 15)
python sim/test_shapes.py          # 400 networks drawn by lot (chapter 15)
python sim/test_web.py             # the version for browsers (chapter 17)
python reproduce.py mnist          # a complete test set through everything (chapter 19)
```

GitHub runs all of them on every push and keeps the result files as artifacts.

---
[Contents](README.md) · previous: [11 · The system](11-system.md) · next: [13 · Results](13-results.md)
