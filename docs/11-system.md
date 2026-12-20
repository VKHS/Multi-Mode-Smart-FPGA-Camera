# 11 · The system: from the webcam to the class

## 11.1 The overlay

<p align="center"><img src="../figures/diagrams/system.png" width="100%"></p>

The engine has one stream in and one stream out. Around it lie 400 lines of Verilog:

| file | content |
|---|---|
| [`overlay/rtl/cam_overlay.v`](../overlay/rtl/cam_overlay.v) | the top: the PS7 block, clock and reset |
| [`overlay/rtl/cam_pl.v`](../overlay/rtl/cam_pl.v) | registers, DMA, one of the three accelerators, LEDs |
| [`overlay/rtl/cam_dma.v`](../overlay/rtl/cam_dma.v) | two channels between the DDR3 memory and the streams: bursts of 16 words, four under way, a FIFO of 64 words on each side |
| [`overlay/rtl/cam_regs.v`](../overlay/rtl/cam_regs.v) | the register port of the processor |

The DMA has the registers of AMD's AXI DMA in direct mode (control, status, address, length), so the driver would also work with a block design made in Vivado. A few more registers help: an identification, the state of the engine, the last class.

| address | register | meaning |
|---|---|---|
| 0x4040 0000, 04, 18, 28 | control, status, address, length | memory → logic |
| 0x4040 0030, 34, 48, 58 | control, status, address, length | logic → memory |
| 0x4040 0060 | identification | "CAM" and the kind: 1 one multiplier, 2 multi-mode engine, 3 one circuit per layer |
| 0x4040 0068, 6C, 74 | clocks of work, state, class | for measurements and for finding errors |

All three designs carry the same shell. `Accelerator.kind` in Python says which one is in the chip.

## 11.2 One picture, two transfers

The life of a picture:

1. The square of the frame is averaged down to the size of the mode and copied into the buffer of the mode, between the header and the commands.
2. `flush()` writes the data cache back, because the DMA reads the memory directly.
3. Two register writes start the channel for the answer, two more the channel for the picture.
4. The pixels arrive with eight bytes per clock and are unpacked into pairs. Then the DMA keeps the next commands ready in its FIFO, and the engine takes one whenever a layer is finished.
5. The sums of the classes and a status word with the number of clocks come back. The driver waits for the *idle* bit, invalidates the cache, and reads them.

The answer of ten classes has 72 bytes. The whole protocol, with both cache operations, is twenty lines in [`pynq/smartcam.py`](../pynq/smartcam.py).

`run_batch` sends many pictures in one transfer. Then nothing has to be done between two pictures, and the pictures per second are those of the engine.

## 11.3 The live camera

```bash
python3 pynq/camera.py                         # then open http://<address of the board>:8080
```

[`pynq/camera.py`](../pynq/camera.py) has three threads of work:

* **Reading.** A thread takes frames from the webcam as fast as they come and keeps only the newest. A slow network then means fewer answers per second, not old ones.
* **Classifying.** The main loop waits for a new frame, cuts and scales it, sends it through the selected mode, and publishes the result.
* **Showing.** A small web server delivers a page with the picture, the probabilities, the times, and a button for every mode and every network. Pressing one changes the next frame.

The frame rate of the system is the rate of the webcam, 30 frames per second. Where does the time of a frame go?

<p align="center"><img src="../figures/results/frame.png" width="100%"></p>

For a single look per frame the network is not the problem, with or without the logic. The surprise is the grey part: cutting the middle square out of a frame and averaging it down to 32 × 32 pixels. Written in NumPy, as in the first version of the driver, this step takes 0.3 to 0.6 seconds on the Cortex-A9, a hundred times longer than the network.
[`ps/frame.h`](../ps/frame.h) does it in C++ in 3.5 to 5.8 ms, with the same whole numbers, so the comparison with the reference stays exact. With 15 looks per frame it is still the larger half. The figure counts one core for it; the driver gives the squares to both. **An accelerator moves the bottleneck; it does not remove it.** The time that Python needs for registers and caches is not in the figure, because it was not simulated; it has to be measured on the board.

The engine needs 0.02 to 1 ms of the 33 ms that a frame lasts. What is the rest good for?

* **Several looks per frame.** `--grid 5x3` cuts 15 overlapping squares out of a frame and classifies all of them in one transfer. The page marks the square with the most certain answer, so the classifier also says *where*. In the accurate CIFAR-10 mode the network needs 12 ms for all of them, and the frame just fits the period of the webcam; on the processor alone it would take four to six periods.
* **A second opinion.** `auto` asks the accurate network when the fast one is not sure ([Section 9.4](09-modes.md#94-the-adaptive-mode)).
* **Nothing.** The processor is idle and can do other work, or sleep.

Digits and clothes need a step of preparation, because the datasets show them bright on black. A digit on a sheet of paper is inverted, and its contrast is stretched before it goes to the network.

## 11.4 Why not stream the pixels directly?

The PYNQ-Z2 has HDMI connectors at the logic, and a camera could be connected there, with a path that never touches the processor. The networks of this project look at 32 × 32 or 64 × 64 pixels. Such a picture is in the chip after 5 to 20 µs, whatever the way. A direct path would save the processor the scaling of the frame, but tie the camera to one kind of
input. With the webcam every picture that Python can load is a source: a camera, a film, a dataset, a photograph.

---
[Contents](README.md) · previous: [10 · One circuit per layer](10-streaming.md) · next: [12 · Verification](12-verification.md)
