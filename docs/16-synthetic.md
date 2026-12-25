# 16 · Synthetic data: experiments whose truth is known

The chapters before this one compare versions with each other, and count right answers on real pictures. Both leave a question open that real pictures cannot answer:

* **Who checks the reference?** C++, HLS, Verilog and the bits in the file are all held against the NumPy model of the arithmetic. An error in that model would be called right everywhere.
* **How good could the answers be?** CIFAR-10 stops at <!-- v:accuracy1 cifar10 accurate -->89.6<!-- /v --> %. Is the rest the fault of the network, or can some of the pictures not be told apart by anybody? And when the network claims to be 80 % sure, what is the truth?

A computed picture has no secrets. It is known to the last pixel how it was made, so the right answer, its probability and the best possible result are known too.

| | command | answers | on a PC |
|---|---|---|---|
| [known answers](#161-networks-whose-answers-are-known) | `python sim/test_known.py` | does every version compute the right numbers, not only the same ones? | five minutes |
| [computed shapes](#164-a-dataset-with-a-known-limit) | `python experiments/synthetic.py` | how far is each mode from the best that is possible, and how honest is its confidence? | six minutes |
| [computed disturbances](#168-real-pictures-computed-disturbances) | `python experiments/disturbed.py` | what do the real networks stand: noise, blur, shadow, distance? | an hour |
| the tests | `python -m pytest -m synthetic tests` | a short version of all of this | half a minute |

**The tag.** Computed and real data never mix. Every dataset has a tag in [`camnet/nets.py`](../camnet/nets.py), `real` or `synthetic`; every result that comes from computed pictures carries `"data": "synthetic"` in its file, every figure of this chapter a yellow label, and a [test](../tests/test_synthetic.py) looks after it. The tables of the other chapters contain real pictures only. Nothing here has to be downloaded, apart from the test pictures for section 16.8.

## 16.1 Networks whose answers are known

[`camnet/known.py`](../camnet/known.py) builds networks by hand that fit the architectures, modes and commands of this project. One of them **counts white pixels**, another one finds the **direction of a line**, a third only **moves bytes** from one place to another.

<p align="center"><img src="../figures/diagrams/known_networks.png" alt="Two networks made by hand with the maps after their layers: one counts white pixels, the other finds the direction of a line." width="100%"></p>

The counting network turns every white pixel into the value $A = 15$. A step of two adds the four pixels of a square, so the sum over a map stays the same through all layers: $A \cdot n$ for $n$ white pixels. The classifier gives class $c$ the weight $k \cdot (c - m)$ in each of its $C$ channels and the offset $-ACk \cdot c^2/2$. Its score is

```math
s_c = ACk \left(cn - \frac{c^2}{2}\right) + \text{the same for all classes}
```

and that is largest for $c = n$. So the network has to say how many dots there are, and every single sum is known from a formula, for any picture at all. For Tiny ImageNet with its 200 classes it counts the red pixels, 0 to 199, among green, blue and yellow ones.

Such a network would be a poor test if most of its weights were zero. The pointwise ones, by far the largest part, are not: they look random, reach from −127 to 127, and use every lane. The trick is that channels of the same kind carry the same map. Then only the *sum* of a row of weights matters, and the scale of the result divides by it again:

* over the channels of its own kind the weights of a row add up to a known number from 2 to 15, another one for every row,
* over every other kind they add up to zero, so green and blue cancel out exactly,
* and this holds at the end of every group of eight channels, so it also holds for the narrow profiles, which use the first groups only.

The numbers come back without any loss, because the arithmetic of [Chapter 5](05-integers.md) rounds to the nearest integer. And the sums are small on purpose: a white pixel is worth 15, so a single weight that is off by one moves a result by one, and rounding cannot hide it. Each of the <!-- v:known tried -->3,160<!-- /v --> weights of the mode `eco` was changed by one, one after the other. Counting noticed it <!-- v:known noticed -->3,160<!-- /v --> times.

Step 7 of the [smoke test](15-tests.md#151-the-smoke-test) is this network. It is the first arithmetic on a new board, and its answers need neither training nor a stored file.

## 16.2 Pictures at the edge, and channels in disorder

The trained networks have no formula, but they can be pushed to the edges of the arithmetic. [`stimuli()`](../camnet/synthetic.py) draws pictures that no camera takes: black, white, checks, a single white pixel in each corner, every byte in a row.

<p align="center"><img src="../figures/diagrams/stimuli.png" alt="Pictures at the edges of the arithmetic: black, white, checks, lines, single pixels, every byte, slopes, noise and pure colours." width="100%"></p>

For small profiles there is a judge of its own, `by_the_book()`: the network once more in two dozen lines of plain Python, with loops and Python's unlimited integers, written from the text of Chapter 5 and not from the NumPy code.

Another test needs no right answer at all. If the channels of every layer are **shuffled**, together with their weights and constants, the network computes the same function. But every channel now meets other multipliers, adders and memories. The sums of the classes must not change by one unit, and a single bad lane would show.

<!-- table:known -->
| what runs | where the right answer comes from | versions | pictures | numbers compared | wrong |
|---|---|---:|---:|---:|---:|
| networks that count pixels | a formula | 8 | 11,068 | 1,611,110 | 0 |
| a network that finds the direction of a line | how the line was drawn | 7 | 12,072 | 12,072 | 0 |
| networks that only move bytes | where every byte has to arrive, in every map | 6 | 276 | 5,506,224 | 0 |
| the trained networks, pictures at the edges | the reference, and plain Python for small profiles | 7 | 4,733 | 258,230 | 0 |
| the trained networks, channels in another order | the same network in the usual order | 4 | 795 | 48,990 | 0 |
| counting and lines through registers, DRAM and driver | a formula | 1 | 136 | 896 | 0 |
<!-- end -->

The clocks belong to the result as well: <!-- v:known clocks -->1,825<!-- /v --> pictures went through the two engines, and whatever was in them, each profile took one and the same number of clocks, the one that [`camnet/clocks.py`](../camnet/clocks.py) predicts.

**What it found.** One version was wrong: the HLS source. When the last map has an odd number of columns, 3 × 3 or 5 × 5 pixels, the last pair of a row holds a single pixel, and its other half is whatever the memory contained before. The Verilog leaves it out, the HLS code added it to the sums of the classes. None of the trained networks ends in an odd map, and the maps themselves were right, so nobody had noticed. The moving bytes did, on their third architecture. The source is repaired, and the [ordinary test of the HLS version](../sim/test_hls.py) now has odd maps as well.

## 16.3 Errors in the reference

Would these networks notice an error that sits in the reference itself? Ten were put there on purpose, one at a time, and every other version would then have been measured against the wrong numbers:

<!-- table:planted -->
| error in the reference | counting | lines | moving | by the book | accuracy |
|---|:---:|:---:|:---:|:---:|---:|
| *none* | – | – | – | – | 61.3 % |
| kernels mirrored, left and right | found | found | found | found | 41.8 % |
| kernels turned, rows and columns | – | found | found | found | 61.4 % |
| steps of two start one pixel late | found | – | found | found | 28.3 % |
| the rim is repeated outside, no zeros | – | – | found | found | 24.5 % |
| results cut off, not rounded | found | found | found | found | 61.3 % |
| largest result 254 | – | – | found | found | 61.3 % |
| negative results become 1 | found | – | found | found | 60.3 % |
| multipliers lose their last bit | – | – | – | found | 61.2 % |
| constants of the neighbouring channel | found | found | found | found | 10.4 % |
| red and blue exchanged | found | – | – | – | 61.3 % |
<!-- end -->

All ten are found, each by at least one of the four judges. The last column shows why the accuracy is no substitute: the trained network of the next section, mode `eco`, on 4,000 pictures with each of the errors. Six of the ten change it by less than one point, and nobody would ask questions. One of them even raises it: for shapes at all angles, a kernel with rows and columns exchanged is as good as the right one.

## 16.4 A dataset with a known limit

`shapes` is a dataset like the others, with a network, four modes and 60,000 + 10,000 pictures, only that [`camnet/synthetic.py`](../camnet/synthetic.py) computes it in three seconds instead of downloading it. Ten shapes of the same area appear in a random place, size and angle, more or less bright, in more or less noise:

<p align="center"><img src="../figures/diagrams/shapes.png" alt="The computed dataset: ten shapes of the same area, fainter from row to row in the same noise, and how often the best possible observer is right." width="100%"></p>

The generator uses whole numbers only: random numbers from a counter, noise from a table of the normal distribution, edges from 4 × 4 points per pixel. So every machine produces the same bytes, tried with NumPy 1.17 to 2.5 on a PC and as 32-bit ARM code, and a checksum says so, as for the downloaded sets. Any factor can be held, and everything else stays as it is, down to the noise of each pixel:

```python
from camnet.synthetic import shapes, with_noise, Observer
x, y, how = shapes(1000, contrast=20, sigma=16)   # pictures, classes, how each was made
fainter, how2 = with_noise(how, contrast=10)      # the same shapes and noise, half as bright
p = Observer(32).posterior(x, how)                # the true probability of each class
```

The last line is the point of it all. There are 27,945 different ways in which a shape can lie in the picture. For each of them the noise is normally distributed and has a known strength, so the probability of the picture $x$ is known, and Bayes' rule gives the probability of each class:

```math
P(\text{class} \mid x) \propto \sum_{\text{templates } t \text{ of the class}} P(t) \exp\left(-\frac{\lVert x - b - ct \rVert^2}{2\sigma^2}\right)
```

with the background $b$, the contrast $c$ and the noise $\sigma$ of this picture. Whoever names the most probable class is right as often as anybody can be. No network, however large, gets past this **best possible observer**, because the rest of the information is not in the picture. It says itself how often it will be right, and it is: <!-- v:observer promised -->86.2<!-- /v --> % promised, <!-- v:observer best -->86.6<!-- /v --> % counted on the 10,000 test pictures. A second observer sees no more than the fast modes do, averages of 2 × 2 pixels.

<!-- table:observed -->
|  | right, counted | right, by the truth | claimed | 75 % right at | behind the best | clocks |
|---|---:|---:|---:|---:|---:|---:|
| **best possible, 32 pixels** | 86.6 % |  | 86.2 % | −1.1 dB |  |  |
| best possible, 16 pixels | 82.7 % |  | 82.5 % | +0.6 dB | 1.6 dB |  |
| `eco` | 61.2 % | 61.4 % | 52.8 % | +6.9 dB | 7.9 dB | 1,678 |
| `fast` | 67.7 % | 67.8 % | 59.0 % | +5.0 dB | 6.0 dB | 3,146 |
| `balanced` | 71.1 % | 71.0 % | 61.8 % | +3.8 dB | 4.9 dB | 6,872 |
| `accurate` | 76.3 % | 76.1 % | 68.3 % | +2.5 dB | 3.5 dB | 14,584 |
| `auto` | 76.1 % | 76.0 % | 68.3 % | +2.5 dB | 3.5 dB | 12,442 |
<!-- end -->

The accuracy appears twice. *Counted* is the usual way: compare the answers with the labels. *By the truth* takes the mean of the true probabilities that the given answers are right. Both measure the same thing by different means, and they agree within the error of counting, so the measurement itself is checked as well.

## 16.5 How far from the best?

Now one factor changes: the shapes become fainter, in the same places and in the same noise.

<p align="center"><img src="../figures/results/synthetic_limit.png" alt="Fainter and fainter shapes in the same noise: right answers of the four modes below the line of the best possible observer, and the contrast that each of them needs." width="100%"></p>

The accurate mode needs <!-- v:observer behind accurate -->3.5<!-- /v --> dB more contrast than the best possible observer to give 75 % right answers, a factor of <!-- v:observer factor accurate -->1.5<!-- /v -->; the mode `eco` needs <!-- v:observer behind eco -->7.9<!-- /v --> dB, a factor of <!-- v:observer factor eco -->2.5<!-- /v -->. The short bars are 95 % intervals. Two things are visible here that no real dataset shows:

* **The small input is not what holds the fast modes back.** An observer who sees only 16 × 16 pixels is <!-- v:observer behind 16 -->1.6<!-- /v --> dB behind. The fast network sees the same pixels and is <!-- v:observer behind fast -->6.0<!-- /v --> dB behind. Even with strong contrast it stays at 95 %, where 100 % are possible. A better network for the small input would gain more than a larger input.
* **The adaptive mode gives nothing away.** It needs the same contrast as the accurate mode, to a tenth of a decibel, and on the test set a seventh fewer clocks.

For comparison: the accurate mode knows the ten shapes by 35,448 weights of one byte and spends 3.0 million products on a picture, `eco` 3,160 weights and 0.1 million products. The best possible observer compares the picture with 27,945 templates of 1,024 pixels: 29 million stored numbers, and as many products for a single answer.

## 16.6 Is the confidence honest, and what are the second looks good for?

For every picture the true probability of every answer is known. So the claim of a network can be compared with the truth itself, not only with the share of right answers among many pictures:

<p align="center"><img src="../figures/results/synthetic_truth.png" alt="The confidence that the modes claim against the true probability, and what the second looks of the adaptive mode correct, repeat and spoil." width="100%"></p>

**The networks are too modest.** Where they claim 75 %, more than 90 % of their answers are right. About half of that is wanted: the training softens its labels ([Chapter 4](04-training.md)), so that even a certain answer should claim only 91 %. For the adaptive mode it means that its limit of 80 % is in truth one of about 95 %. So only <!-- v:looks all sure and wrong -->0.3<!-- /v --> % of the pictures get an answer that is sure and wrong, and the price is a second look for <!-- v:looks all asked -->64<!-- /v --> % of them.

**What are the second looks good for?** <!-- v:looks of asked, corrected -->20<!-- /v --> % of them correct a mistake. <!-- v:looks of asked, right before and after -->43<!-- /v --> % confirm what the fast network had right already. And <!-- v:looks of asked, nobody can be sure -->36<!-- /v --> % go to pictures about which nobody can be sure, because even the most probable class has a true probability of less than 80 %: no accurate network helps there, only a better picture.

On pictures with **nothing but noise** the networks for shapes are honest: they claim about 20 %, and more than 80 % in at most one picture of 4,000. They have seen in training how a shape drowns. The networks for real pictures have not, see section 16.8.

## 16.7 One factor at a time

<p align="center"><img src="../figures/results/synthetic_factors.png" alt="Right answers of the four modes while one factor changes and the others are held: noise, size, place and angle of the shape." width="100%"></p>

Everything else is held, so each panel shows the effect of one factor alone:

* **a · Everything fainter.** The ratio of contrast and noise is the same everywhere, only both get smaller. To the best possible observer this is all one. The networks lose two to eight points at the faint end, where the shape is six grey levels brighter than the ground. Is that the rounding to integers? For the most part no: the same network with real numbers loses nearly as much. The rounding costs the accurate mode 0.2 points there and `eco` 2.4, and with more light nothing at all ([`results/synthetic_rounding.json`](../results/synthetic_rounding.json)).
* **b · Size.** The networks cannot do much with sizes that they have never seen. The surprise is on the right: for very large shapes the accurate mode falls to 54 %, while the fast one *rises* to 95 %. In its 16 × 16 pixels the same shape is only a quarter as large, and that is a size it knows. The two modes fail in different places. It also shows what the step is worth that [cuts an object out and brings it to one size](15-tests.md#153-what-the-demonstrations-have-found).
* **c · Place.** Four pixels to every side were seen in training, eight work with the large input. The classifier takes the mean over the whole map, so the place does not matter until the shape begins to leave the picture.
* **d · Angle.** Between the 16 angles of the training everything is as good as on them. The networks have learned the shapes and not the drawings.

## 16.8 Real pictures, computed disturbances

In this section the pictures are real, and only what happens to them is computed: nine disturbances in known steps, from *not at all* to *ruined*, one at a time.

<p align="center"><img src="../figures/diagrams/disturbances.png" alt="One photo under nine disturbances in seven steps each: less light, less contrast, noise, out of focus, off the middle, turned, farther away, partly covered, half in shadow." width="100%"></p>

The first 2,000 test pictures of every dataset went through all modes at every step. For CIFAR-10:

<p align="center"><img src="../figures/results/synthetic_robust.png" alt="Right answers of the four modes on CIFAR-10 under each of the nine disturbances, from not at all to ruined." width="100%"></p>

And for all four datasets, where the accurate mode is *not* the best one, which is better, and by how many points:

<p align="center"><img src="../figures/results/synthetic_choice.png" alt="For every disturbance and every step, on four datasets: where the accurate mode is the best one, and where a smaller one is better and by how many points." width="100%"></p>

* **In noise and out of focus, a smaller picture wins.** With noise of 32 grey levels the fast mode still reads <!-- v:stands mnist fast 32 noise -->59<!-- /v --> % of the digits, the accurate one <!-- v:stands mnist accurate 32 noise -->11<!-- /v --> %, which is guessing. For CIFAR-10 half as much noise is enough: `eco` <!-- v:stands cifar10 eco 16 noise -->61<!-- /v --> %, `accurate` <!-- v:stands cifar10 accurate 16 noise -->18<!-- /v --> %. Averaging makes the difference: a pixel of the small picture is the mean of several, which removes noise, and the fine details that a blur destroys were never part of it.
* **Far away and in the shade, the large picture wins,** as one would expect. An object of half the size has a quarter of the pixels.
* **The adaptive mode follows the accurate one**, for better and for worse, because after a second look the accurate network has the last word. Two other rules were tried: the surer answer counts, or the mean of both. Both are better out of focus (Fashion-MNIST, blur 1.25: <!-- v:stands fashion last 1.25 out of focus -->60.9<!-- /v --> % now, <!-- v:stands fashion surer 1.25 out of focus -->69.8<!-- /v --> and <!-- v:stands fashion both 1.25 out of focus -->70.2<!-- /v --> % with the other two), worse at a distance (size 60 %: <!-- v:stands fashion last 60 farther away -->56.1<!-- /v --> against <!-- v:stands fashion surer 60 farther away -->43.3<!-- /v --> and <!-- v:stands fashion both 60 farther away -->44.7<!-- /v --> %), and worse on pictures that nobody has disturbed (CIFAR-10: <!-- v:stands cifar10 last 0 noise -->89.2<!-- /v --> against <!-- v:stands cifar10 surer 0 noise -->87.6<!-- /v --> and <!-- v:stands cifar10 both 0 noise -->88.2<!-- /v --> %). So the rule stays as it is.
* **Less light** hurts more than it would hurt an eye: at a quarter of the brightness the accurate mode falls to <!-- v:stands cifar10 accurate 25 less light -->38<!-- /v --> % on CIFAR-10. That is why the camera [brightens dark frames](15-tests.md#153-what-the-demonstrations-have-found) before the network sees them.
* **A turned picture** needs pixels between the old ones, which makes it a little softer. Part of the loss at small angles comes from that and not from the angle.

A webcam delivers far less noise than this at the input of the network, because each pixel there is the mean of 225 pixels of the frame. Focus is another matter: a lens that is out of focus by 20 pixels of the frame blurs the input by more than one.

**A matter of training.** Is this the network, its few weights, its eight bits? The same MNIST network was trained once more with the same settings, except that every second training picture was darker, paler, blurred or noisy (`train/train.py mnist --sturdy`):

<p align="center"><img src="../figures/results/synthetic_sturdy.png" alt="MNIST with less light, less contrast, noise and blur: the network that learned from clean pictures, and the one for which every second training picture was disturbed." width="100%"></p>

<!-- table:sturdy -->
| MNIST | `fast` | `fast`, sturdy | `accurate` | `accurate`, sturdy |
|---|---:|---:|---:|---:|
| not disturbed | 98.0 % | 98.4 % | 99.4 % | 99.2 % |
| less light: brightness 25 % | 74.0 % | 96.8 % | 83.3 % | 99.0 % |
| less contrast: contrast 25 % | 26.2 % | 97.0 % | 29.0 % | 99.2 % |
| noise: 32 grey levels | 58.9 % | 97.5 % | 11.4 % | 98.9 % |
| out of focus: blur 1.25 pixels | 87.0 % | 97.5 % | 65.1 % | 98.8 % |
| off the middle: 4 pixels | 97.8 % | 98.2 % | 99.5 % | 99.2 % |
| turned: 20° | 92.8 % | 92.8 % | 95.6 % | 95.5 % |
| farther away: size 60 % | 77.4 % | 76.8 % | 95.3 % | 93.2 % |
| partly covered: square of 40 % | 43.5 % | 50.5 % | 46.6 % | 59.2 % |
| half in shadow: 80 % | 96.9 % | 97.6 % | 98.7 % | 99.2 % |
<!-- end -->

Now the accurate mode is the best one again in all four, and undisturbed digits lose almost nothing. The disturbances that were not in the training change little: partly covered digits even became easier, distant ones harder. So the weakness was neither in the network nor in its integers, but in what it had been shown. The networks of [Chapter 13](13-results.md) are still the ones trained with clean pictures. For real scenes the others deserve the same treatment; here it has been tried with MNIST only.

**Pictures of nothing.** What does a network say when there is nothing to see? The one for shapes was honest in section 16.6, because it had seen shapes drown. The others have never seen an empty picture, and it shows. Random bytes are for the accurate mode of MNIST an <!-- v:empty mnist accurate noise -->8, 100 %<!-- /v --> sure, and a plain grey square is an <!-- v:empty mnist accurate middle grey -->8, 95 %<!-- /v -->. CIFAR-10 takes the noise for a <!-- v:empty cifar10 accurate noise -->frog, 97 %<!-- /v -->. The confidence says how much a picture looks like one class rather than another, not whether there is anything in it. The adaptive mode cannot notice this either: it asks when the fast network is torn, not when it is mistaken.

## 16.9 All files

| file | content |
|---|---|
| [`camnet/known.py`](../camnet/known.py) | networks made by hand, their formulas, the network in plain Python, the shuffled channels |
| [`camnet/synthetic.py`](../camnet/synthetic.py) | random numbers, pictures at the edge, the dataset `shapes`, the best possible observer |
| [`sim/test_known.py`](../sim/test_known.py) | every version against the known answers |
| [`experiments/synthetic.py`](../experiments/synthetic.py), [`experiments/disturbed.py`](../experiments/disturbed.py) | the experiments of 16.4 to 16.8 |
| [`results/synthetic_pictures.csv`](../results/synthetic_pictures.csv) | every one of the 10,000 test pictures: how it was made, what each mode says, how sure it is, and how probable that is in truth |
| [`results/synthetic_conditions.csv`](../results/synthetic_conditions.csv), [`results/synthetic_disturbed.csv`](../results/synthetic_disturbed.csv) | every condition and mode: right answers, intervals, confidence, clocks |
| [`.github/workflows/synthetic.yml`](../.github/workflows/synthetic.yml) | all of it on GitHub's processors, with every push |

---
[Contents](README.md) · previous: [15 · Smoke test, demonstrations, and a harder look](15-tests.md) · next: [17 · Your own classes](17-your-classes.md)
