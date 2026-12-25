# 4 · Training one set of weights for many networks

## 4.1 Why not simply train twelve networks?

Twelve separate networks for CIFAR-10 would have 1.16 million weights, more than four times the weight memory of the chip. Loading another network for another mode would cost a few tenths of a millisecond, and every mode would need its own training. Slimmable networks [[2]](references.md), [[3]](references.md) show another way: train **one** set of weights so that its
first 25, 50 and 75 % also work alone.

<p align="center"><img src="../figures/diagrams/supernet.png" alt="What the four widths share: a narrow profile uses the upper left part of every weight matrix and keeps constants of its own; beside it, one step of the training." width="100%"></p>

## 4.2 What cannot be shared

A narrow network adds up fewer inputs per output. Its sums have another mean and another spread, and if they go through the normalisation of the wide network, they leave the useful range: the accuracy of the narrow profile collapses to guessing. The remedy is cheap. Every profile, that is every pair of width *and* input size, gets its own normalisation and its own
activation scales. In the chip these are the constants *b*, *m*, *s* of [chapter 5](05-integers.md): 48 bits per channel, next to thousands of bits of weights that the channel shares.

## 4.3 The sandwich

Training all twelve profiles in every step would take six times as long. Four are enough [[3]](references.md):

1. the **largest** one learns from the labels;
2. the **smallest** one, and
3. **two** others, chosen at random, learn from the *answers* of the largest one, not from the labels. This is distillation [[4]](references.md): the probabilities of a good network say more than a label, for example that this truck looks a little like a car.

The gradients of all four are added up in the same weights. Improving the largest and the smallest network pulls everything between them along.

The rest is standard: stochastic gradient descent with momentum, a learning rate that falls along a cosine, labels smoothed by 0.1 [[9]](references.md), pictures shifted and mirrored at random, one grey square per picture. Afterwards every profile measures the statistics of its normalisations once more on fresh batches.

## 4.4 Rounding in the loop

After the epochs in floating point, rounding is switched on and training goes on for a few epochs. Weights are rounded to 255 (or 15) levels, activations to 256, exactly where the chip will do it. The derivative of a rounding is zero almost everywhere, so the backward pass pretends that it was not there [[7]](references.md). The step size of every activation is a parameter
and is learned with the rest [[6]](references.md).

At the end `train/export.py` folds normalisation and steps into integers. The accuracy of the integer network on the complete test set equals that of the last evaluation in training within a few hundredths of a percent:

<!-- table:training -->
| dataset | profiles | epochs, float + integers | largest, in training | largest, in the chip | smallest, in training | smallest, in the chip |
|---|---:|---:|---:|---:|---:|---:|
| MNIST | 8 | 8 + 3 | 99.48 | 99.48 | 97.92 | 97.89 |
| Fashion-MNIST | 8 | 24 + 5 | 92.40 | 92.40 | 86.53 | 86.57 |
| CIFAR-10 | 12 | 36 + 5 | 89.62 | 89.62 | 71.47 | 71.49 |
| Tiny ImageNet | 12 | 18 + 3 | 47.79 | 47.80 | 26.49 | 26.62 |
<!-- end -->

## 4.5 Four bits everywhere

Two variants show what fewer bits cost:

* `cifar10_w4`: four bits for the pointwise weights behind the first layer, eight for the rest, all twelve profiles. It continues from the floating-point weights.
* `mnist_stream`, `fashion_stream`, `cifar10_stream`: four bits for **all** weights and **all** activations, one narrow profile, trained alone, for the circuit of [chapter 10](10-streaming.md).

With four bits it no longer makes sense to spread the largest weight to the last step: cutting off a few large weights lets the many small ones keep more of their differences. For every channel the training tries seven clipping points and takes the one with the smallest squared error.

## 4.6 The price of sharing

How much better would a narrow network be if it had its weights for itself?

<!-- table:sharing -->
| width 0.25, 32 × 32 pixels | in the supernet, 8 bits | alone, floating point | alone, integers | price of sharing |
|---|---:|---:|---:|---:|
| MNIST | 98.20 | 99.13 | 98.73, 4 bits everywhere | −0.53 |
| Fashion-MNIST | 86.96 | 89.66 | 88.75, 4 bits everywhere | −1.79 |
| CIFAR-10 | 73.67 | 81.93 | 81.71, 8 bits | −8.04 |
<!-- end -->

The price grows with the task: half a point for digits, two points for clothes, eight points for CIFAR-10, where the narrow network has to live with filters that were chosen for one with fourteen times as many weights.

Is sharing a mistake, then? Not for the camera. The supernet offers another profile in the same place: half the width at 24 × 24 pixels gives 81.3 % in 15,873 clocks, the narrow network of its own 81.7 % in 14,009. Width and input size are two knobs for the same curve, and the curve hardly suffers. This is also why the mode `fast` of CIFAR-10 is
not the narrowest network, but a small picture. If a mode had to be as narrow as possible, weights of its own would be cheap: 15 KB next to the 202 KB that all the others share.

## 4.7 Without a graphics card

Everything was trained on ordinary processors: the two simple datasets on two cores of a small server, CIFAR-10 and Tiny ImageNet on the four virtual cores of a GitHub runner ([`training.yml`](../.github/workflows/training.yml) starts the jobs and keeps the weights). This shaped a few decisions:

* the networks are small, and the first layer of the Tiny ImageNet network already halves the resolution;
* normalisation and activation took more time than the convolutions. `train/fused.c` computes both in one pass over the data, forward and backward, and makes a step with rounding 2.6 times faster. It agrees with PyTorch within 10⁻⁶;
* the number of epochs is modest. More epochs would add a little accuracy everywhere; the trade-offs between the profiles would stay.

```bash
python train/train.py mnist --epochs 8 --quantised 3    # 15 minutes on two cores
python train/train.py cifar10 --epochs 36 --quantised 5
python train/export.py build/train/cifar10.pt           # -> weights/cifar10.npz
python experiments/accuracy.py cifar10                  # all profiles, 10,000 pictures
```

The finished weights are in [`weights/`](../weights), so nobody has to train anything to use the camera.

<p align="center"><img src="../figures/results/learning.png" alt="Right answers over the epochs of the training, for the largest and the smallest profile of the four datasets; towards the end the rounding is switched on." width="100%"></p>

---
[Contents](README.md) · previous: [3 · Networks and profiles](03-networks.md) · next: [5 · Integers](05-integers.md)
