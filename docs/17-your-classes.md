# 17 · Your own classes

*How does the same circuit learn to see other things?*

A network in this project is data: tables that are loaded once, and a list of commands for every picture. The circuit does not know what its numbers mean. So a network for other things needs no other bitstream and no synthesis. It needs photos, and a way from photos to numbers that takes seconds.

| | you need | it takes | what learns |
|---|---|---|---|
| [in the browser](#171-in-the-browser) | a webcam or a few photos | a second | the classifier |
| [on a PC](#172-from-a-folder-of-photos) | a folder of photos, Python | seconds | the classifier |
| [in a fork](#173-in-a-fork-on-githubs-processors) | an account on GitHub | a few minutes | the classifier, or [all layers](#176-all-layers-learn-on) |

All three write the same kind of file, `mine.npz`, and for the board it is one more word on the command line:

```bash
python3 pynq/camera.py --network mine.npz
```

## 17.1 In the browser

[The page](../web/README.md) takes pictures as long as a button is held, eight per second. Two things are enough to begin with, and one of them can be the empty table. *Learn* takes less than a second, and from then on the page names what it sees. *Save mine.npz* writes the network for the board.

<p align="center"><img src="../figures/lesson.jpg" alt="The page while it learns from the webcam: three things with their pictures, the button Learn, and the answer for what is in front of the camera." width="100%"></p>

The pictures never leave the browser. What the page keeps of each is not even the picture, only the 896 numbers that the four modes have seen in it.

It helps to move while the button is held: turn the thing, bring it closer, change the light and the background. Thirty pictures of the same view teach no more than one.

## 17.2 From a folder of photos

One folder per class, twenty photos or more in each, any size, straight from a telephone:

```
photos/
  cup/       IMG_0412.jpg  IMG_0413.jpg  ...
  keys/      ...
  nothing/   ...
```

```bash
python -m camnet.teach photos/ mine.npz
python sim/test_mine.py mine.npz photos/        # in the simulated chip: is every sum right?
```

## 17.3 In a fork, on GitHub's processors

[Fork the repository](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/fork), switch on its workflows under *Actions*, and upload the photos to [`mine/`](../mine/README.md), one folder per class. The workflow [`my classes`](../.github/workflows/mine.yml) starts by itself: it teaches the network, examines it, runs it on the simulated chip, writes a report and stores `weights/mine.npz` in the fork. If the fork has its website switched on, your classes appear on your own version of the page.

A fork is public. For photos that are not for everybody, take one of the other two ways.

## 17.4 What learns, and why that is enough

<p align="center"><img src="../figures/diagrams/lesson.png" alt="What learns: the photos go through seven layers that stay as they are, and only the classifier with its 256 weights per class is new." width="100%"></p>

The network for Tiny ImageNet had to tell 200 things apart, so its layers have learned to see what things have in common and what sets them apart. The last map, added up over the picture, is a description of the photo in 256 numbers, $s$. For ten classes or two hundred, the rest is one multiplication. In mode $m$ with $C_m$ channels:

```math
z_m = \lambda_m \, (W_{:,\,1 \ldots C_m} \; s_m + b_m)
```

Only the weights $W$ and the offsets $b_m$ have to be learned. That is a softmax regression: its loss has a single minimum, a computer finds it within a second, and few photos are enough, because few numbers are unknown.

* **One matrix for all modes.** The chip stores $W$ once, and a narrow mode reads its first columns. So the loss is the mean over all four modes, and $W$ is a compromise between them. Only the offsets belong to a mode alone.
* **Every class counts the same**, however many photos it has.
* **An exam comes first.** Five times a classifier learns from four fifths of the photos and judges the last fifth. Photos that were taken one after the other stay together, because an exam with pictures that are nearly those of the lesson is worth nothing. The exam says how many right answers to expect.
* **How sure may it be?** The adaptive mode asks the accurate network when the fast one is less than 80 % sure, so the confidence has to mean something. The exam also yields one factor for all sums, the one that makes its answers most probable.
* **Then the integers**: eight bits for $W$, 32 for the offsets, and the check that no sum can overflow.

[`camnet/teach.py`](../camnet/teach.py) is all of this in Python, [`web/camera.js`](../web/camera.js) with a loop in WebAssembly the same in the browser. Given the same pictures, both end with the same weights, and [a test](../sim/test_web.py) sends a network that was taught in JavaScript through the simulated chip: every sum is the one that the browser has computed.

## 17.5 How good is it?

A hard case, with photos that nobody of this project has taken: [TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang, 2,527 photos of glass, paper, cardboard, plastic, metal and other waste. Glass and clear plastic look alike to people too. For every number of photos, ten lessons with photos drawn by lot. A fifth of each class, photos that follow one another, is never in the lesson and judges it ([`experiments/own.py`](../experiments/own.py)).

<p align="center"><img src="../figures/results/own_classes.png" alt="Six kinds of waste after lessons with five photos of each kind and more: right answers of the four modes, and what the network expects of itself against the exam." width="100%"></p>

Left: the mean of ten lessons, the bands are one standard deviation wide on each side; the open marks are from [Section 17.6](#176-all-layers-learn-on), one lesson each. Right: the accurate mode, every single lesson. The means in per cent:

<!-- table:own -->
| photos of each class | `eco` | `fast` | `balanced` | `accurate` | `auto` | second look in `auto` | what `accurate` expects of itself |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 36 | 37 | 38 | 38 | 38 | 98 | 44 |
| 10 | 41 | 42 | 44 | 43 | 43 | 98 | 42 |
| 20 | 46 | 49 | 50 | 49 | 49 | 96 | 49 |
| 50 | 52 | 55 | 56 | 57 | 57 | 92 | 55 |
| 100 | 57 | 60 | 62 | 62 | 62 | 85 | 60 |
| all | 61 | 65 | 67 | 66 | 66 | 75 | 67 |
<!-- end -->

* **Twenty photos of each class are a start, a hundred are good.** From 20 to 100 the accurate mode goes from <!-- v:own 20 accurate -->49<!-- /v --> to <!-- v:own 100 accurate -->62<!-- /v --> %, and with all photos it reaches <!-- v:own all accurate -->66<!-- /v --> %.
* **The exam is honest.** From ten photos on, what a network expects of itself is on average within two points of what new photos show. Five photos are too few for an exam as well.
* **Neighbours stay together**, in the network's own exam and in this one. The set shows some things more than once, from another side. If lots decide which photos are in the exam, the accurate mode seems to reach <!-- v:own lot accurate -->68<!-- /v --> %. Here that is a small difference. With thirty pictures of one cup, all from the same minute, such an exam would only ask for what the lesson has just shown.
* **`balanced` and `accurate` are equal here**, `fast` and `eco` fall behind. The adaptive mode is as good as the accurate one, but it needs a second look at three of four photos. [Chapter 9](09-modes.md#94-the-adaptive-mode) has the limit from which that no longer pays, 62 % for these networks. So for photos as hard as these, take `balanced`.

Things on your own desk, in front of your own webcam, are a far easier case. But then the exam is easier too: pictures of the same afternoon say little about tomorrow's light.

## 17.6 All layers learn on

The layers can learn as well. [`train/mine.py`](../train/mine.py) begins where the lesson ends. It turns the integer network back into weights, normalisations and scales in floating point that compute exactly the same integers, and trains on from there, with the rounding in the loop as in [Chapter 4](04-training.md). It needs PyTorch:

```bash
python train/mine.py photos/ mine.npz
```

On the photos of waste, always with the same 505 in the exam, so every number may be off by two points. Right answers in per cent:

<!-- table:layers -->
| photos of each class | what learns | `eco` | `fast` | `balanced` | `accurate` |
|---:|---|---:|---:|---:|---:|
| 30 | the classifier | 50 | 54 | 56 | 55 |
|  | **all layers** | 55 | 59 | 59 | 59 |
| 100 | the classifier | 55 | 59 | 62 | 61 |
|  | **all layers** | 66 | 63 | 66 | 69 |
| all | the classifier | 55 | 61 | 65 | 65 |
|  | **all layers** | 72 | 75 | 74 | 78 |
<!-- end -->

It pays in every mode: with thirty photos of each class by about four points, with all photos by <!-- v:gain all balanced -->9<!-- /v --> to <!-- v:gain all eco -->17<!-- /v -->. The narrow `eco` gains most, and `accurate` is ahead again. With all photos the network first gets worse: for six epochs the loss rises, while the layers forget what they knew about 200 classes. Then it falls to half of its first value. That takes at least 1,200 steps, however few the photos are: twenty minutes on two cores, five on GitHub's processors.

The script examines both networks with the photos that it has kept apart, and writes the better one, so a lesson that goes wrong does no harm. In a fork the same happens under *Actions, my classes, Run workflow*, with a tick at *all layers*.

## 17.7 What it cannot do

* **It knows its classes and nothing else.** Whatever stands in front of the camera gets one of the names. A class *nothing* with pictures of the empty place, a hand, a face, is worth more than another ten pictures of the thing.
* **It sees 64 × 64 pixels**, in the fast mode 48 × 48. A cup and a phone differ at that size, two kinds of screws do not. Bring small things close.
* **It looks at the middle of the frame.** For things that lie somewhere else there is `--grid 5x3` ([Section 15.3](15-tests.md#153-what-the-demonstrations-have-found)).
* **Sixteen classes cost the same as two.** The chip counts classes in groups of sixteen, and the page and the scripts set no limit.

---
[Contents](README.md) · previous: [16 · Synthetic data](16-synthetic.md) · next: [18 · The three accelerators in HLS C++](18-hls.md)
