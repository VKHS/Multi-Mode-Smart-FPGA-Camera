# data · the pictures

Nothing is stored here: the first use of a dataset downloads it, checks its SHA-256 and writes one file, `<name>.npz` (or `<name>_test.npz`, the test pictures alone, which is all the board needs).

| name | pictures for training and test | size | content | source |
|---|---|---|---|---|
| `mnist` | 60,000 + 10,000 | 28 × 28, grey | handwritten digits | [LeCun, Cortes, Burges](http://yann.lecun.com/exdb/mnist/), through two mirrors |
| `fashion` | 60,000 + 10,000 | 28 × 28, grey | clothes | [Zalando Research](https://github.com/zalandoresearch/fashion-mnist), MIT |
| `cifar10` | 50,000 + 10,000 | 32 × 32, colour | animals and vehicles | [Krizhevsky](https://www.cs.toronto.edu/~kriz/cifar.html), or the mirror [owl_dataset](https://github.com/owlbarn/owl_dataset) |
| `tinyimagenet` | 100,000 + 10,000 | 64 × 64, colour | 200 classes of ImageNet | [Stanford CS231n](http://cs231n.stanford.edu/tiny-imagenet-200.zip), 237 MB |
| `shapes` | 60,000 + 10,000 | 32 × 32, grey | ten shapes in noise, **synthetic** | computed in three seconds by [`camnet/synthetic.py`](../camnet/synthetic.py) ([chapter 16](../docs/16-synthetic.md)) |

One more is only for [`experiments/own.py`](../experiments/own.py): `trashnet.zip`, 2,527 photos of six kinds of waste by [Gary Thung and Mindy Yang](https://github.com/garythung/trashnet), MIT ([chapter 17](../docs/17-your-classes.md)).

Every dataset has a tag in [`camnet/nets.py`](../camnet/nets.py): `real` or `synthetic`. Results that come from computed pictures say so in their files and figures.

```bash
python -m camnet.data mnist fashion cifar10              # everything, for training
python -m camnet.data --test mnist fashion cifar10       # the test pictures, for accuracy and for the board
```

The two grey sets get a black border of two pixels, so every simple picture is 32 × 32. If the server in Stanford does not answer, the folder also exists on GitHub:

```bash
git clone --depth 1 https://github.com/seshuad/IMagenet /tmp/tiny
python -m camnet.data --tiny /tmp/tiny/tiny-imagenet-200 tinyimagenet
```
