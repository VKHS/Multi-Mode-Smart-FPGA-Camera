# 18 · The three accelerators in HLS C++

*What does the same hardware look like as a C++ program?*

The Verilog of [chapters 7 to 10](07-strategies.md) says what happens in every clock. High-level synthesis starts one floor higher: the circuit is described as a C++ program with loops, and hints beside the loops say what may happen at the same time. All three designs of this project exist in both languages. They read the same words, give the same
words, and stand behind the same driver, so the two ways of writing hardware can be compared line by line.

<p align="center"><img src="../figures/diagrams/hls.png" alt="The three accelerators as C++ programs, with their loops, memories and streams, and the Verilog modules that do the same." width="100%"></p>

| | Verilog | HLS C++ |
|---|---|---|
| one multiplier | [`rtl/cam_serial.v`](../rtl/cam_serial.v) | [`hls/serial_cam.cpp`](../hls/serial_cam.cpp) |
| multi-mode engine | [`rtl/cam_core.v`](../rtl/cam_core.v), `cam_control.v`, `cam_front.v`, `cam_back.v`, `cam_chain.v` | [`hls/smart_cam.cpp`](../hls/smart_cam.cpp) |
| one circuit per layer | [`rtl/cam_stream.v`](../rtl/cam_stream.v), network in `cam_stream_net.v` | [`hls/stream_cam.cpp`](../hls/stream_cam.cpp), [`stream_parts.h`](../hls/stream_parts.h), network in `stream_net.h` |
| from a sum to the next activation | [`rtl/cam_lane.v`](../rtl/cam_lane.v) | `lane()` in [`hls/common.h`](../hls/common.h) |
| test bench | [`tb/tb_smartcam.v`](../tb/tb_smartcam.v), `tb/tb_core.cpp` | [`hls/tb_cam.cpp`](../hls/tb_cam.cpp) |

## 18.1 Numbers with a width

A wire of 17 bits is a wire of 17 bits. In C++ the nearest type has 32, so HLS brings its own: `ap_int<17>`. A value that does not fit loses its upper bits without a word, and that is the most frequent error in such code: the program runs, the answers are a little wrong.

The designs therefore say `s<17>` and `u<8>`, and [`hls/types.h`](../hls/types.h) gives these names three meanings:

| | `s<17>` is | what for |
|---|---|---|
| native | an `int` | speed: 10,000 pictures in seconds to minutes, so complete test sets can run |
| checked, `-DCHECK_WIDTHS` | a class that stops the program at the first value that does not fit | nothing is ever cut off |
| AMD, `-DVITIS` | `ap_int<17>` | what Vitis HLS uses. The simulation part of these types is [open source](https://github.com/Xilinx/HLS_arbitrary_Precision_Types), so a normal compiler can take it, too |

A run that passes the second kind cuts off nothing, so all three have to give the same words. They do.

## 18.2 One multiplier: a loop with counters

[`serial_cam.cpp`](../hls/serial_cam.cpp) is the program of [chapter 6](06-processor.md) once more: rows, columns, channels, nine products per channel, then all inputs for every output. One pragma turns the innermost loop into a pipeline that starts an iteration in every clock:

```cpp
POINT:
    for (int n = 0; n < products; n++) {
#pragma HLS PIPELINE II=1
        ...
        const s<17> m = TIMES(f, w);
#pragma HLS BIND_OP variable=m op=mul impl=dsp
        sum = int(m) + (i == 0 ? 0 : int(sum));
        if (i != ci - 1) i++;                // the next input
        else {
            ...                              // the sum is complete: eight bits, and store it
            i = 0;
            o++;                             // the next output
        }
    }
```

`II` is the *initiation interval*, the clocks between two starts.

**Why one loop, and not two, outputs and inputs?** When a loop ends, its pipeline runs empty before anything else begins, ten to twenty clocks. The tool can make one loop out of two nested ones (`LOOP_FLATTEN`), but only if the inner bound is a number that it knows. Here it is the number of channels, and that changes from layer to layer. So the
code contains one loop and two counters, as the Verilog does.

**The hidden cost are the addresses.** `feature[y * width + x]` contains a product, and each of them would become a multiplier beside the one that the design is named after. A `% bytes` with a variable is worse: a divider. Here all addresses are running sums: `row += stride` at the end of a row, `at += groups` at the end of a pair. The only products left are
those of the network and the one that brings a sum back to eight bits.

## 18.3 The engine: unrolled loops and split memories

304 products per clock need 304 operands per clock. `UNROLL` copies the body of a loop, and `ARRAY_PARTITION` splits an array into as many memories as the copies need:

```cpp
memory<uint64_t, 2048> pw[16];               // 2,048 rows of 128 weights

#pragma HLS ARRAY_PARTITION variable=pw complete dim=1

POINT:
    for (int n = 0; n < count; n++) {        // pairs of pixels, 16 outputs, 8 inputs
#pragma HLS PIPELINE II=1
        for (int k = 0; k < 16; k++) {
#pragma HLS UNROLL
            ...
            chain<8>(w, x0, x1, s0, s1);     // 8 DSP slices, 16 products, two sums
```

`chain()` is the packing of [Section 5.3](05-integers.md#53-two-products-in-one-dsp-slice): two pixels share a weight, one slice computes both products, and three bits modulo 8 repair the carry between the two fields. In Verilog the cascade of slices is drawn; in C++ it is a sum in a loop, and the tool has to recognise it.

**A memory has one port for writing.** Sixteen sums for two pixels are two words of the result, but only one can be stored per clock. The second one waits for the next iteration, and both go through the same sixteen requantisers. In the program this is one line, `if (full || end) feature[...] = y;`, instead of two assignments in two places. With two, the tool
would have to reckon with both in one clock and start an iteration only every second one.

**One difference to the Verilog remains.** There the depthwise and the pointwise half work at the same time on neighbouring pairs of pixels. Here they follow each other, because two loops that use one memory cannot overlap in HLS without a second copy of the map. And they take turns after a whole row of the result, not after a pair of pixels, for the reason of the last
section: every start of a loop costs the depth of its pipeline ([Section 18.5](#185-iterations-starts-clocks)).

## 18.4 One circuit per layer: processes and streams

A chain of circuits is where HLS feels most natural. Every part is a function with streams as arguments, and `DATAFLOW` lets all of them run at the same time:

<p align="center"><img src="../figures/diagrams/hls_chain.png" alt="The chain in C++: source, windows, depthwise and pointwise parts, total and classes, connected by queues; below, how two pictures overlap in time." width="100%"></p>

```cpp
template <int PIXELS, int CI, int CO, int P, int I>
void pointwise(hls::stream<Pixel<CI, 4>> &in, flags &go_in,
               hls::stream<Pixel<CO, 4>> &out, flags &go,
               const s<4> w[CO][CI], const Factor k[CO]);
```

The five numbers in the angle brackets are the folding: how many pixels, channels, outputs and inputs per clock. [`camnet/streaming.py`](../camnet/streaming.py) computes them once ([Section 10.1](10-streaming.md#101-folding)) and writes the same chain in both languages: [`rtl/cam_stream_net.v`](../rtl/cam_stream_net.v) and [`hls/stream_net.h`](../hls/stream_net.h).

**One call, one picture.** The Verilog chain never ends; a C++ function returns. So a call of `stream_cam()` handles one picture, and the tool starts the next call as soon as the first process is free. Beside the pixels a second, slower stream runs from process to process: one flag per call. *True* means that a picture follows. *False* is the end of a batch:
it passes through the chain behind the last picture, and when it reaches the classes they send the status word. Without the flags the chain would not know that it is empty.

**Windows in parts** ([Section 10.6](10-streaming.md#106-windows-in-parts)) are one loop over positions and parts, with a bound that the tool can compute: N + (N² + 1) · C / P. The delay line is an array whose elements all move up by one place in every iteration. A memory with the part as its address would be the shorter program. But then the tool would
have to prove that no iteration reads what the one before it has just written, and where it cannot, it doubles the interval.

**Queues** (`#pragma HLS STREAM depth=...`) have the sizes that the Verilog has taught: a layer with stride 2 needs room for the pixels of two rows, or the whole chain waits for it.

## 18.5 Iterations, starts, clocks

A pipeline with an interval of one starts one iteration per clock. So the clocks of a design are the iterations of its loops, and for every start of a loop the depth of its pipeline once more. The C simulation counts both:

<!-- table:hls_clocks -->
| design | picture | iterations in C++ | starts of a pipeline | clocks in Verilog |
|---|---|---:|---:|---:|
| one multiplier | MNIST, width 0.25, 16 × 16 | 102,656 | 881 | 111,409 |
|  | CIFAR-10, width 0.5, 16 × 16 | 1,505,024 | 1,393 | 1,518,419 |
| multi-mode engine | MNIST, width 0.25, 16 × 16 | 1,808 | 98 | 1,678 |
|  | MNIST, width 1, 32 × 32 | 21,712 | 194 | 14,584 |
|  | CIFAR-10, width 1, 32 × 32 | 114,736 | 258 | 81,449 |
|  | Tiny ImageNet, width 1, 64 × 64 | 145,456 | 462 | 102,569 |
| one circuit per layer | MNIST, width 0.25, 32 × 32 | 1,089 | 1 | 1,089 |
|  | CIFAR-10, width 0.25, 32 × 32 | 4,168 | 1 | 4,168 |
<!-- end -->

How deep the pipelines become is up to the tool; ten to twenty clocks are usual at 100 MHz. The one multiplier then needs about the time of the Verilog. The engine loses the overlap of its two halves. The chain keeps its pace, because its slowest process decides, as in the Verilog, and starts once per picture.

The starts are easy to overlook. The first version of the engine changed between its halves after every pair of pixels, as the Verilog does. It had the same iterations, but <!-- v:hls starts before -->8,354<!-- /v --> starts for a CIFAR-10 picture in the mode `accurate`: as much time again as all iterations together. Now there are <!-- v:hls starts -->258<!-- /v -->.

## 18.6 What no compiler says

A C++ compiler skips whatever stands behind `#pragma`. A misspelt pragma, a loop that cannot be flattened, a memory that is asked for two words in one clock: the program runs, the answers are right, and only the circuit becomes slow or large. The tool says so in its report, after minutes. Two checks of this repository say it in seconds:

| rule | because | checked by |
|---|---|---|
| pragmas have names, options and variables that exist | the tool ignores what it does not understand | [`tests/test_hls_rules.py`](../tests/test_hls_rules.py) reads the files as text |
| around a pipeline there are no other loops, unless the inner bounds are constants | every start costs the depth of the pipeline | the same |
| loops in a pipeline have constant bounds | the tool has to know how many copies to make | the same |
| no division by a variable in a pipeline | a divider of hundreds of look-up tables | the same |
| a loop reads a memory once per iteration and writes it once | a block memory has two ports | the class `memory` in [`hls/types.h`](../hls/types.h) counts in the checked simulation and stops at the first access too many |

The rules came later than the first version of these files, and that version broke them in six places, with right answers in every test: three loops that could not be flattened, a division, a bound that was not constant, and a memory that was written twice in one clock when a layer has only eight inputs. A list of rules does not replace the report of the tool. It
keeps the report short.

## 18.7 The same numbers

| what is compared | where | |
|---|---|---|
| random networks of all sizes, every word of every layer, up to four times (below) | [`sim/test_hls.py`](../sim/test_hls.py) | <!-- v:words hls -->934,104<!-- /v --> words, 0 differ |
| the words for the tool's own test bench, compiled by GCC and by Clang, the compiler inside Vitis HLS, there with AMD's types and the switches of `run_hls.tcl` | [`tests/test_accelerators.py`](../tests/test_accelerators.py) | five designs, no warning, 0 differ |
| networks whose answers follow from a formula | [`sim/test_known.py`](../sim/test_known.py) | [Section 16.1](16-synthetic.md#161-networks-whose-answers-are-known) |
| all test pictures of four datasets in all modes | [`reproduce.py`](../reproduce.py) `--parts hls` | [`results/`](../results/README.md) |
| behind the DMA, with the program of the board | [`tb/hls_block.sv`](../tb/hls_block.sv) | the same |

The random networks run up to four times: with plain integers; with integers that stop the program at the first value too wide for its type, and memories that count their ports; in a program that stops at the first operation that C++ leaves undefined, such as an overflow or a shift by too much, because a compiler and a synthesis tool may make different things of those; and with AMD's own `ap_int`.

The last row of the table works like this: the simulated overlay stays as it is, registers, DMA, clocks and all, but in the place of the Verilog accelerator sits a small module that hands every word to the C++ function and brings its answers back. The driver does not notice.

```bash
# random networks, every word of every layer: three minutes
python sim/test_hls.py
# the camera program with the C++ engine behind the simulated DMA
python pynq/run.py mnist --overlay smartcam_hls.bit --simulate --images 1000
```

## 18.8 To the chip

Vitis HLS and Vivado turn the C++ into an overlay. Both cost nothing for this chip ([what they need](../vivado/README.md#before-the-first-run)), but they are large, and they were **not** at hand for this repository. So the steps below have been tried with a stand-in that writes down every command, not with the tools, and no resource or clock of the C++ version is quoted anywhere.

```bash
# simulation, synthesis, export; the reports go to results/amd/
scripts/amd.sh hls
# overlays: overlay/vivado/smartcam_hls.bit and so on
scripts/amd.sh hls_smart hls_serial hls_stream hls_stream_fashion hls_stream_cifar10
```

What to look at in the first report:

* **Intervals.** Every loop named above should have II = 1. If one has not, the report names the memory or the sum that is in the way. The rules of [Section 18.6](#186-what-no-compiler-says) are made to avoid it, but only the tool can tell.
* **DSP slices.** The C++ of the engine asks for 184, 152 for the network and 32 to bring sums back to eight bits; the Verilog has 176. If the tool does not recognise the two products per slice, the first number doubles and the design no longer fits.
* **The clock.** The long way is the one from the feature memory through the window into the slices.

If you have the tools: these reports are the most useful thing that you could add to this project ([CONTRIBUTING](../CONTRIBUTING.md)).

## 18.9 Which one?

| | Verilog | HLS C++ |
|---|---|---|
| lines: one multiplier, engine, chain | 340, 820, 490 | 230, 370, 360 |
| simulation of a picture on a PC | 4 ms to 4 s | 0.2 to 50 ms |
| who decides about a clock more or less | you | the tool, and you argue with it through pragmas |
| overlap of two units that share a memory | written down once | needs a second memory |
| a chain of parts with streams between them | queues, valid, ready by hand | a function per part |
| tools | open source to the bitstream | AMD's |

For the engine, whose speed lies in the overlap, the Verilog was worth its length. For the chain the C++ says the same with less, and the generator behind both does not care.

---
[Contents](README.md) · previous: [17 · Your own classes](17-your-classes.md) · next: [19 · Every result once more](19-reproduce.md)
