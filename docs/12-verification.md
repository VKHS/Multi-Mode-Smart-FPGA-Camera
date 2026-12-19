# 12 · Verification: the same numbers everywhere

An accelerator is easy to get almost right. A network forgives small errors: with one wrong bit in a table it still recognises most digits, only a little worse. Accuracy is therefore a bad test. The test used here is **equality**: every version computes the same integers, so every number can be compared.

<p align="center"><img src="../figures/diagrams/checks.png" width="100%"></p>

## 12.1 What is compared

<!-- table:checks -->
<!-- end -->

Random networks reach the corners of the arithmetic better than trained ones: negative sums, sums that overflow the range of a byte, weights of −127 and 127 only, all widths, all sizes, maps with an odd number of columns, maps that overlap in the memory. Trained networks then show that the real thing works, with real pictures.

The streams are also interrupted at random, on both sides, because a DMA does that. The results have to stay the same.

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

The bitstreams of this repository are not made by AMD's tools but by open-source ones: Yosys, nextpnr, and a writer for the bit file in [`overlay/bitstream.py`](../overlay/bitstream.py) that uses the database of Project X-Ray. That is one more reason for a test that goes to the end.

[`overlay/readback.py`](../overlay/readback.py) reads a `.bit` file and turns it back into a circuit: every configuration bit that is set becomes a switch, a truth table, a flip-flop, a memory, or a DSP slice. It uses no file of the synthesis or the placement. The result is Verilog, and it goes into the same simulation as the original, with the
same Python driver.

This test found an error that every other test had passed. In the first bitstream the clocks were right and all sums were wrong. The trace led to the constants: bits 53 and 62 of each 64-bit word were lost. Yosys 0.33 connects four parity inputs of a block memory with 72 data bits to the wrong wires; one digit in a library file is
wrong (`71` instead of `72`). The Verilog was right, its simulation was right, and the chip would have been wrong. The tables now use memories of 32 bits, where the faulty line is never used, and they take the same space.

<!-- table:bitstream -->
<!-- end -->

## 12.5 What remains open

No board was at hand. Simulation cannot show the voltage, the temperature, the DDR3 controller, or the caches of the processor. The timing analysis says that all paths are faster than 100 MHz with the delays that the open-source tools know; those delays are measured by the community, not guaranteed by AMD. The [first notebook](../pynq/notebooks/1_first_steps.ipynb)
repeats the comparison on the board, word by word, in a few seconds. It is the first thing to run.

## 12.6 Run it

```bash
python -m pytest -q tests                              # seconds: arithmetic, compiler, engines on small random networks
python sim/test_rtl.py                                 # every word of every layer, all tasks and profiles
python sim/test_rtl.py --serial
python sim/test_rtl.py --trained --images 2
python sim/test_stream.py && python sim/test_hls.py && python sim/test_ps.py
python sim/test_overlay.py                             # the board program on the three simulated overlays
python sim/test_bitstream.py overlay/smartcam.bit --database prjxray-db
```

GitHub runs all of them on every push and keeps the result files as artifacts.

---
[Contents](README.md) · previous: [11 · The system](11-system.md) · next: [13 · Results](13-results.md)
