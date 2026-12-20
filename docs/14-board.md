# 14 · On the board: from one digit to a live camera

The repository contains everything that the PYNQ-Z2 needs: bitstreams, their hardware descriptions, trained weights, and the Python programs of the processor side.

| step | input | what it shows | where |
|---|---|---|---|
| 1 | one digit, one layer | registers, DMA, caches, arithmetic, clocks | [`1_first_steps.ipynb`](../pynq/notebooks/1_first_steps.ipynb) |
| 2 | **MNIST**, **Fashion-MNIST** | all modes, with and without the logic; three designs | [`2_simple_datasets.ipynb`](../pynq/notebooks/2_simple_datasets.ipynb) |
| 3 | **CIFAR-10**, **Tiny ImageNet** | medium datasets, trade-offs, the adaptive mode | [`3_medium_datasets.ipynb`](../pynq/notebooks/3_medium_datasets.ipynb) |
| 4 | a webcam | the smart camera | [`4_live_camera.ipynb`](../pynq/notebooks/4_live_camera.ipynb), [`camera.py`](../pynq/camera.py) |

**What has been tried.** No board was available. The bitstreams have been read back into gates and simulated with the driver ([Section 12.4](12-verification.md#124-the-bits-themselves)). The notebooks have been executed on the simulated overlay, which gives the same words in the same clocks; the outputs that you see in them come from there. The processor
engine ran as ARM code in QEMU. The programs of the board also ran with Python 3.8 and NumPy 1.19, so an older image is fine.

## 14.1 Prepare the board, once

A PYNQ image from 2.7 on and a network connection are enough. Open a terminal in the board's Jupyter page (*New → Terminal*); it is root and has PYNQ's Python environment, and the overlay needs both.

```bash
cd /home/xilinx/jupyter_notebooks
git clone https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera smartcam && cd smartcam
python3 pynq/setup_board.py              # compiles the processor engine, downloads the test pictures of MNIST and Fashion-MNIST (5 MB)
```

Over ssh do two things first; a plain `sudo python3` would not find the `pynq` package:

```bash
sudo -i
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh
```

## 14.2 Step 1: the first digit

Open `pynq/notebooks/1_first_steps.ipynb` and run it. It loads the overlay, reads the identification register, sends one digit, reads a feature map back from the chip, and compares it with twelve lines of NumPy. If all words are equal and the counter shows the expected clocks, then the overlay, the DMA, the caches and the arithmetic work.

## 14.3 Step 2: simple datasets

```bash
python3 pynq/run.py mnist fashion --processor
```

Every mode classifies 1,000 pictures, in the logic and on the processor. Both compute with the same integers, so the last column has to say *yes*, and the accuracies have to be those of the table below. `--images 10000` runs the complete test sets.

## 14.4 Step 3: medium datasets

```bash
python3 pynq/setup_board.py cifar10 tinyimagenet      # downloads 170 MB and 237 MB, keeps only the test pictures
python3 pynq/run.py cifar10 --images 10000
python3 pynq/run.py tinyimagenet --images 10000
```

<!-- table:expected -->
| dataset | mode | right, of 10,000 | accuracy | clocks | in the logic, 100 MHz |
|---|---|---:|---:|---:|---:|
| MNIST | `eco` | 9,789 | 97.89 % | 1,678 | 0.017 ms |
|  | `fast` | 9,855 | 98.55 % | 3,146 | 0.031 ms |
|  | `balanced` | 9,894 | 98.94 % | 6,872 | 0.069 ms |
|  | `accurate` | 9,948 | 99.48 % | 14,584 | 0.146 ms |
| Fashion-MNIST | `eco` | 8,657 | 86.57 % | 1,678 | 0.017 ms |
|  | `fast` | 8,859 | 88.59 % | 3,146 | 0.031 ms |
|  | `balanced` | 8,952 | 89.52 % | 6,872 | 0.069 ms |
|  | `accurate` | 9,240 | 92.40 % | 14,584 | 0.146 ms |
| CIFAR-10 | `eco` | 7,554 | 75.54 % | 7,593 | 0.076 ms |
|  | `fast` | 8,129 | 81.29 % | 15,873 | 0.159 ms |
|  | `balanced` | 8,465 | 84.65 % | 28,132 | 0.281 ms |
|  | `accurate` | 8,962 | 89.62 % | 81,449 | 0.814 ms |
| Tiny ImageNet | `eco` | 3,248 | 32.48 % | 18,721 | 0.187 ms |
|  | `fast` | 3,887 | 38.87 % | 38,848 | 0.388 ms |
|  | `balanced` | 4,218 | 42.18 % | 58,924 | 0.589 ms |
|  | `accurate` | 4,780 | 47.80 % | 102,569 | 1.026 ms |
<!-- end -->

## 14.5 Step 4: the camera

Connect a USB webcam to the board.

```bash
python3 pynq/camera.py                                # CIFAR-10 classes, mode auto
python3 pynq/camera.py --task mnist                   # show it digits on paper, written with a thick pen
python3 pynq/camera.py --grid 5x3                     # where is the object?
python3 pynq/camera.py --source cifar10               # no webcam: the test pictures play the camera
```

The page at `http://<address of the board>:8080` shows the picture, the probabilities, and the times, and has a button for every mode. The LEDs of the board show the class in binary.

The networks know ten classes and nothing else. A CIFAR-10 network that sees a coffee cup calls it a ship or a truck, with a low confidence if all goes well. For a use of your own, train on your own pictures: a dataset is a pair of arrays in [`camnet/data.py`](../camnet/data.py), and `train/train.py` does the rest.

## 14.6 The three designs

```python
from smartcam import SmartCamera, open_board
from camnet.integers import Network

cam = SmartCamera(open_board())                                                          # overlay/smartcam.bit
cam = SmartCamera(open_board("overlay/smartcam_serial.bit"), tasks=("mnist",))           # one multiplier
cam = SmartCamera(open_board("overlay/smartcam_stream.bit"), nets={"mnist": Network.load("mnist_stream")})
cam = SmartCamera(None)                                                                  # the processor alone
```

## 14.7 What to measure

| quantity | how | expected at 100 MHz |
|---|---|---|
| clocks in the logic | `cam.logic.clocks`, a counter in the overlay | the clocks of [chapter 13](13-results.md), plus up to a dozen that the DMA needs |
| time as the program sees it | `answer.ms["answer"]` | the clocks, and what Python needs for registers and caches |
| the processor alone | `SmartCamera(None)` | [Section 6.7](06-processor.md#67-how-the-times-were-obtained) |
| pictures per second | `measure.py`, with transfers of 50 pictures | close to 100 MHz divided by the clocks |
| accuracy | `pynq/run.py --images 10000` | the table above, to the last digit |
| power | a USB power meter in the supply, idle and at work | not modelled here |

## 14.8 The same without a board

Every command and every notebook also runs on a PC. The driver then talks to the overlay's Verilog, simulated clock by clock:

```bash
pip install -r requirements.txt && sudo apt-get install -y g++ verilator
python pynq/run.py mnist --images 100 --processor --simulate
python pynq/camera.py --source fashion --simulate
SMARTCAM_SIMULATE=1 jupyter lab pynq/notebooks
```

## 14.9 Build the bitstreams

**With open-source tools**: [`overlay/build.sh`](../overlay/build.sh). [`overlay/README.md`](../overlay/README.md) lists what it needs.

**With Vivado**: [`vivado/build.tcl`](../vivado/build.tcl) makes a block design with AMD's AXI DMA around [`vivado/cam_axis.v`](../vivado/cam_axis.v). The driver works with both. The scripts for Vivado and Vitis HLS have not been run: AMD's tools were not available.

## 14.10 If something is wrong

| symptom | look at |
|---|---|
| `No module named 'pynq'` | the Python environment of PYNQ is not active (Section 14.1) |
| LD5 does not blink green | the clock, `Clocks.fclk0_mhz`; or the bitstream was not loaded |
| the board hangs at the first register access | no overlay in the chip, or another one |
| `TimeoutError` | `cam.logic.status()` names the phase in which the engine waits and the words in both FIFOs; `cam.logic.reset()` clears everything |
| LD4 is red | a transfer failed: a buffer that does not come from `pynq.allocate`, or one from before the overlay was loaded |
| wrong words in step 1 | the width of port HP0. `open_board` sets it to 64 bits after loading; another program may have changed it |
| right at 100 MHz, wrong at a higher clock | timing; 100 MHz is the clock of the file |
| the webcam does not open | `ls /dev/video*`; another program may be using it |

---
[Contents](README.md) · previous: [13 · Results](13-results.md) · [References](references.md)
