# 15 · Smoke test, demonstrations, and a harder look

The fourteen chapters before this one build a camera and compare every number that it computes. Three questions remain. Does it work **here and now**, on this board, with this cable? What does it look like when it works? And would the tests notice if it did not?

| | command | answers | on a PC |
|---|---|---|---|
| [smoke test](#151-the-smoke-test) | `python3 pynq/smoke.py` | does every part work, from the files to the web page? | 12 seconds |
| [demonstrations](#152-demonstrations-that-are-tests) | `python3 demo/play.py` | what can the camera do, from simple to medium datasets, and does it do it well enough? | a minute and a half |
| [accidents](#154-accidents-on-purpose) | `python sim/test_faults.py` | what happens when a word is damaged, the memory sleeps, a reset comes in the middle? | three minutes |
| [random networks](#155-networks-that-nobody-has-designed) | `python sim/test_shapes.py` | does the engine run networks that nobody had in mind? | three minutes |
| [changed circuits](#156-would-the-tests-notice-a-wrong-circuit) | `python sim/test_mutants.py` | would the tests notice a wrong circuit? | an hour |

Without a board, the first two take `--simulate`. The others run on a PC only.

## 15.1 The smoke test

```bash
python3 pynq/smoke.py               # on the PYNQ-Z2, in a terminal of its Jupyter page
python3 pynq/smoke.py --simulate    # on a PC, with the simulated chip
```

```
  1  files                                 ok  weights of 7 networks, 5 overlays for the xc7z020clg400
  2  Python and its packages               ok  Python 3.13.18, NumPy 2.5.3, Machine x86_64
  3  the engine of the processor, in C++   ok  120 pictures in all modes, the right sums
  4  the overlay                           ok  multi-mode engine, 100 MHz
  5  the clock of the logic                ok  runs (its speed means nothing in the simulation)
  6  DMA, data port and feature memory     ok  0.5 MB there and back, every bit once as 1 and once as 0, 114,694 clocks
  7  a network that counts dots            ok  0 to 9 dots, right in all four modes; answers from a formula, no training involved
  8  the tables of three networks          ok  306 KB in 38,231 clocks
  9  every mode of every network           ok  120 pictures, the right sums in the expected clocks
 10  changing the mode with every picture  ok  48 pictures: 756,157 clocks sorted by mode, 756,157 with 43 changes
 11  the adaptive mode                     ok  30 of 30 right; the accurate network was asked 9 times
 12  an accident, and the reset            ok  noticed; after the reset the sums are right again
 13  the camera program and its web page   ok  page, pictures and buttons answer; 5 frames
 ...
13 ok, 4 skipped, 0 failed, 0 not tried, 13 s. Report: build/smoke.json
```

Nothing has to be downloaded: [`pynq/smoke.npz`](../pynq/smoke.npz) holds thirty test pictures, one per class of MNIST, Fashion-MNIST and CIFAR-10, with the right sums of every mode. Three pictures of each set are hard ones, so that the adaptive mode has something to do. `--all` adds Tiny ImageNet and the four other overlays, `--soak 10` ten minutes of mixed
pictures with every sum compared, and `--processor` leaves the logic out.

The order is the idea. Each step uses at most three parts more than the steps before it, so **the first step that fails names the culprit**, and the steps that depend on it are not tried:

<p align="center"><img src="../figures/diagrams/smoke.png" alt="The steps of the smoke test, and which parts of the system each of them uses for the first time." width="100%"></p>

Step 6 is the most useful one on a new board. It writes random words into the feature memory and reads them back: no weight, no multiplier and no table takes part, only the DMA, the data port, the buffers. The port is a classic trap, because it has 32 bits after booting, and loading an overlay does not change that. Step 7 is the first
one with arithmetic, and its answers come from a formula: a [network made by hand](16-synthetic.md#161-networks-whose-answers-are-known) counts dots. If it is right and a later step is not, the weights are to blame and not the chip. Step 10 repeats the central promise of this
project on your own board: the same 48 pictures of three datasets in four modes need the same number of clocks, whether the mode changes 11 times or 43 times.

The name of a step is printed before it begins. If the board stands still, the last line tells where. A step that fails says what it has seen and what that usually means:

```
  6  DMA, data port and feature memory     FAILED  port HP0 of the processing system moves 32 bits per clock instead of 64
     -> bit 0 of the registers 0xF8008000 and 0xF8008014 says so; Board in pynq/smartcam.py clears both, another
        program must have set them again
```

A smoke test that always says *ok* is worth nothing, so it has [tests of its own](../tests/test_smoke.py). They break one thing at a time: a bitstream that lost its last bytes or was copied as text, a port with 32 bits, a driver that forgets the cache, one wrong weight, another design in the chip. Each time the right step has to fail. `python -m pytest -m smoke tests` runs them in half a minute, `-m demo` does the same for the demonstrations.

## 15.2 Demonstrations that are tests

```bash
python3 demo/play.py                       # all six, on the board; on a PC with --simulate
python3 demo/play.py digits belt --films   # two of them, with a film of each in build/demo/
python3 pynq/camera.py --source demo:dusk  # or live in the browser, without a webcam
```

A demonstration is a film with known content. [`demo/scenes.py`](../demo/scenes.py) draws it from test pictures: ink on squared paper with shadows, clothes under a lamp on a belt, a photo on a wall, noise of the sensor, a hand that is not quite still. The frames of 640 × 480 pixels go through the complete camera program, not one is left out, and the answers are compared with the
truth. Every demonstration has marks to meet, a certain share of right answers for example; otherwise it fails like any other test.

<!-- table:demos -->
| demonstration | dataset | what it shows | result on the simulated chip |
|---|---|---|---|
| `digits` | MNIST | digits on paper, large and small, high and low | 100 % of the frames and 100 % of the digits right; the accurate network was asked for 6 % of the frames |
| `belt` | Fashion-MNIST | clothes on a moving belt, the same film in all modes | clothes right: eco 85 % (0.017 ms), fast 100 % (0.031 ms), balanced 85 % (0.069 ms), accurate 95 % (0.146 ms), auto 95 % (0.095 ms) |
| `cameras` | all three | three cameras on one chip, another mode in every frame | right: mnist 100 %, fashion 75 %, cifar10 82 %; 96 changes of the mode and of the network, in 1,624,929 clocks, exactly what the pictures need alone |
| `search` | CIFAR-10 | a photo somewhere on a wall: what is it, and where? | the place is right in 90 %, place and class in 67 % of 48 frames, 10.0 ms per frame in the logic |
| `dusk` | CIFAR-10 | the light goes out and comes back | 88 % right in all, 90 % below 15 % of daylight; without levelling 6 % there |
| `slides` | Tiny ImageNet | 200 classes, the first five answers | 42 % right, 72 % among the first five of 200 classes |
<!-- end -->

**Simple datasets.** Digits of any size, clothes in passing, and three cameras at once. In the last one every frame is a single transfer with three pictures for three networks, each in a mode that is drawn by lot:

<p align="center"><img src="../figures/results/demos_simple.jpg" alt="Nine frames of the demonstrations with simple datasets: digits on paper, clothes on a conveyor belt, three cameras with one chip." width="100%"></p>

**Medium datasets.** The large picture is what the camera sees, the small one what the network gets. A truck in a dark room is no problem as long as somebody turns up the brightness; the bird on the wall and the monarch show the limits of small networks:

<p align="center"><img src="../figures/results/demos_medium.jpg" alt="Nine frames of the demonstrations with photos: a picture on a wall, a room that becomes dark, things of two hundred classes." width="100%"></p>

The simulated chip needs seconds for a frame of the search. So on a PC the processor engine computes every picture, the clocks come from the [clock model](08-engine.md), and every eighth transfer also goes through the Verilog of the overlay, which has to agree in every sum and in the number of clocks. `--witness 1` sends all of them through the Verilog. That takes six minutes; the table
above comes from such a run, and GitHub repeats it with every push.

## 15.3 What the demonstrations have found

They were meant to show the camera. First they showed what was wrong with it. The networks were right on their test sets, but a camera does not deliver test pictures. Three weak points came to light, and each got a remedy on the processor side; the numbers are from [`experiments/live.py`](../experiments/live.py).

<p align="center"><img src="../figures/results/live.png" alt="What the camera stands, with and without the steps that prepare a frame: small objects beside the middle, less light, a photo on seven walls." width="100%"></p>

**Small objects, and objects beside the middle (a).** The digits of MNIST fill 20 of 28 pixels around their centre of mass, the clothes of Fashion-MNIST 28 of 28, because the makers of both sets have cut them out. Nobody holds a sheet of paper into a camera like that. A digit of a fifth of the frame's height was read right in <!-- v:live anywhere mnist whole_frame accurate 0 -->21<!-- /v --> %. Now the camera does
the same as the makers of the datasets, and it is <!-- v:live anywhere mnist cut_out accurate 0 -->100<!-- /v --> %:

<p align="center"><img src="../figures/diagrams/cutout.png" alt="A written seven and a pullover on their way from the frame of the camera to the network: grey, without the ground, cut out, scaled." width="100%"></p>

**Darkness (b).** The datasets hold hardly any dark pictures. At a quarter of the brightness, the accurate CIFAR-10 network fell from <!-- v:live dark cifar10 as_it_is accurate 0 -->89<!-- /v --> to <!-- v:live dark cifar10 as_it_is accurate 2 -->23<!-- /v --> %. Now a dark frame gets a gain, so that its brightest parts reach 220, and the result is <!-- v:live dark cifar10 levelled accurate 2 -->87<!-- /v --> %. The gain is applied while the frame is scaled, on
the exact sums, so it costs nothing and rounds only once.

**"Where is it?" (c).** `--grid 5x3` looked at 15 squares of a frame and took the one with the most confident answer. That sounds reasonable and is wrong. A classifier knows its ten classes and nothing else: an empty brown wall is a bird for the accurate network, with up to 70 %, and a frog for the fast one. Place and class were right in <!-- v:search 1 both -->32<!-- /v --> % of the frames. Two changes help:

1. *What stands out* counts, not what is confident. From the answers of every square the median of all squares is taken away, class by class. The wall is in most squares and cancels; the photo remains. That alone gives <!-- v:search 3 both -->59<!-- /v --> %.
2. *The fast network searches, the accurate one decides.* The first looks at 15 squares, the second at five positions around the find, and at the four squares farthest away for the comparison. That gives <!-- v:search 4 both -->68<!-- /v --> % **and** needs a fifth fewer clocks than 15 looks of the accurate network. Two networks in one chip that change places twice per frame: this is what the multi-mode engine was built
   for.

One limit remains: the object has to be smaller than about half of the frame. One that fills it is in all squares and cancels, too; it needs no search.

What does the board pay? The steps were first written in NumPy and worked well on a PC. Counting the instructions of the ARM code ([Section 6.7](06-processor.md#67-how-the-times-were-obtained)) showed 13 to 31 million instructions, 20 to almost 100 ms per frame, while the webcam delivers one every 33. So they moved into [`ps/frame.h`](../ps/frame.h), in whole numbers and with a table in the place of every division;
[`camnet/data.py`](../camnet/data.py) describes the same steps in NumPy, and both give the same bits:

<!-- table:live_cost -->
| a frame of 640 × 480 pixels | instructions before the scaling | one Cortex-A9 core, with the scaling |
|---|---:|---:|
| digit on paper: cut out, scale | 2.2 million | 3.8 to 7.5 ms |
| garment: cut out, scale | 2.1 million | 3.6 to 7.3 ms |
| photo, bright or dark: measure, scale | 1.6 million | 6 to 11 ms |
<!-- end -->

## 15.4 Accidents on purpose

The simulated board of [Chapter 12](12-verification.md) was kind: every word arrived, every buffer was seen by both sides at once. Now it is strict. The memory that the processor sees and the memory that the logic sees are two things, and only `flush()` and `invalidate()` copy between them. And it can have accidents: damage a word, refuse a burst, fall asleep, move 32 bits instead
of 64.

The first try was sobering. A bus error at each of the 62 words of a picture's transfer gave **wrong sums without any error message in 53 cases**: the driver looked only at the channel for the answers, and a damaged pixel does not disturb that one. Now both channels are checked. After an accident the driver resets the chip, loads the tables again, because a damaged word can have been a
command that overwrites weights, and repeats the transfer once. `cam.logic.errors` counts, and the web page shows the number.

<!-- table:accidents -->
| accident | cases | transfers repeated | given up with a message | wrong sums without a word | next picture wrong |
|---|---:|---:|---:|---:|---:|
| a word of the picture or of the commands arrives damaged | 344 | 344 | 0 | 0 | 0 |
| a word of the tables arrives damaged | 180 | 180 | 0 | 0 | 0 |
| the memory refuses the answer | 30 | 30 | 0 | 0 | 0 |
| the memory sleeps for longer than the driver waits | 27 | 12 | 12 | 0 | 0 |
| a reset in the middle of a transfer | 820 | 0 | 0 | 0 | 0 |
| a reset while the tables are being loaded | 300 | 0 | 0 | 0 | 0 |
| an answer that nobody fetches, then a reset | 85 | 0 | 0 | 0 | 0 |
| random words in place of commands | 410 | 0 | 0 | 0 | 0 |
| an address without memory | 6 | 0 | 0 | 0 | 0 |
<!-- end -->

These are <!-- v:accidents -->2,202<!-- /v --> accidents on all three accelerators, from [`sim/test_faults.py`](../sim/test_faults.py). Given up are those in which the memory sleeps for longer than the driver is willing to wait; it says so and does not invent an answer.

Two more finds do not need an accident. PYNQ 2.7 never takes contiguous memory back, and `--grid` allocated 12 KB per frame: the 128 MB of the board would have lasted six minutes at 30 frames per second. Now every buffer is used again. And pictures that are none, values from 0 to 1, an empty array, three layers in the wrong order, got a confident answer or stopped the Python process; now
they get an error that says what is wrong.

## 15.5 Networks that nobody has designed

A network is a list of commands, says [Chapter 8](08-engine.md). Then the engine must also run networks that nobody had in mind. [`sim/test_shapes.py`](../sim/test_shapes.py) draws them by lot: one to ten layers, 8 to 256 channels, strides in any order, inputs of 4 to 96 pixels, grey or colour, 1 to 200 classes, eight or four bits for every single layer. Whatever fits the
memories goes through the Verilog, and every word of every map is compared.

Result: <!-- v:shapes networks -->400<!-- /v --> networks, <!-- v:shapes words -->3,503,401<!-- /v --> words, not one wrong. But the first run found something else. The clock model, which had been right to the last clock for all networks of this project, was wrong for 312 of the 400 random ones, by up to 22 %. It granted a layer with eight inputs and more than sixteen outputs too few clocks, and it had divided the 46 registers of the pipeline
wrongly between its two halves; only layers with more than 168 inputs can tell the difference. Both are repaired, and the model now predicts all <!-- v:shapes networks -->400<!-- /v --> to the last clock. In the other chapters a single number changed: an engine for 16 inputs and 8 outputs with three kernel rows would be <!-- v:sweep 16 8 2 3 all -->29<!-- /v --> % faster than ours ([Section 7.3](07-strategies.md#73-other-sizes)), not 26 %.

## 15.6 Would the tests notice a wrong circuit?

[`sim/test_mutants.py`](../sim/test_mutants.py) turns the question round. It makes one small change at a random place of the Verilog, an operator, a constant, a register that keeps its value, and runs a short form of all tests, which takes seven seconds. If they still pass, the change has survived.

<!-- table:changes -->
| file | changed designs | noticed | survived |
|---|---:|---:|---:|
| `cam_back.v` | 24 | 20 | 4 |
| `cam_chain.v` | 3 | 3 | 0 |
| `cam_control.v` | 34 | 32 | 2 |
| `cam_dma.v` | 29 | 23 | 6 |
| `cam_front.v` | 26 | 25 | 1 |
| `cam_lane.v` | 4 | 4 | 0 |
| **all** | **120** | **107** | **13** |
<!-- end -->

The survivors of the first run were worth more than the others. It noticed 101 of 120, and six of the 19 survivors were gaps in the tests. Nobody had looked at the reason that the DMA gives for an answer that is too long, at an answer that is too long only in its second burst, at the register that counts the received bytes, at the idle bit of the sending channel, at the clocks of the first picture after a reset, or at what a wide
layer leaves behind when a reset stops it and a picture for a narrow network follows. Now the tests do. The other 13 changes make no difference, and each time there is a reason:

| survivors | why nothing happens |
|---|---|
| 4 registers of the DMA that a reset no longer clears | the reset waits until the bus has been quiet for 32 clocks, so they are zero already, or the driver writes them before it uses them |
| 3 valid bits in the pipelines of the engine, the same | what is left in the pipelines leaves them long before the next picture has arrived |
| 2 numbers for people: the class shown last, the counter of clocks with work | the next picture brings new ones |
| 2 assignments that say something twice | the bit already has this value at that time |
| 1 address that comes a clock later | the constant is still there in time |
| 1 word of the answer in two clocks instead of one | the engine never delivers words faster than that |

## 15.7 The board's own software

Two parts of the board are not simulated above: PYNQ, and the processor. Both can be had on a PC.

**PYNQ.** [`sim/pynq_device.py`](../sim/pynq_device.py) runs the package's own Python code, its parser for the `.hwh` file, its clock settings, its buffers, and replaces only the lowest layer: the FPGA manager, `/dev/mem`, and XRT. So the class for the real board is tested, too, with the versions 2.7.0, 3.0.1 and 3.1.2, from Python 3.8 to 3.10:

```bash
pip install pynq==3.0.1 "pycparser<3"
python pynq/smoke.py --simulate pynq
```

**32-bit ARM code.** PYNQ 2.7 is made from Ubuntu 20.04, PYNQ 3.0 from 22.04. Both systems exist for the ARMv7 processor of the board, and QEMU runs them on a PC: their own Python, NumPy, Pillow and compiler, and the NEON engine as ARM code, while the simulated chip runs beside them as a normal program of the PC. The complete smoke test and the demonstrations with the simple datasets
and CIFAR-10 pass that way. This, too, has found something: the compiled engine of one Ubuntu does not load in an older one, so it is now compiled again after the image of the board has changed.

What is still missing is the board itself: a real memory controller, a real webcam, real heat. The smoke test is written for the day when it is there.

## 15.8 On GitHub

| workflow | when | what |
|---|---|---|
| [`smoke.yml`](../.github/workflows/smoke.yml) | every push | the smoke test with Python 3.8 to 3.15, through three versions of PYNQ, and as ARM code in two versions of Ubuntu |
| [`demo.yml`](../.github/workflows/demo.yml) | every push | all demonstrations, every transfer through the Verilog; films, sheets and the report are kept as artifacts |
| [`ci.yml`](../.github/workflows/ci.yml) | every push | the checks of [Chapter 12](12-verification.md), all accidents, all random networks, and twelve changed circuits |

---
[Contents](README.md) · previous: [14 · On the board](14-board.md) · next: [16 · Synthetic data](16-synthetic.md)
