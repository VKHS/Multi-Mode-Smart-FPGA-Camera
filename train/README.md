# train · from pictures to integers

| file | content |
|---|---|
| `supernet.py` | one set of weights, a normalisation and activation steps of its own for every profile, rounding in the loop |
| `fused.c`, `fused.py` | normalisation and activation in one pass over the data, forward and backward; makes training on a processor bearable |
| `train.py` | sandwich rule, distillation, first floating point, then integers |
| `export.py` | checkpoint → `weights/<name>.npz`, integers only |
| `mine.py` | photos of your own things → `mine.npz`: turns an integer network back into floating point and trains on ([chapter 17](../docs/17-your-classes.md#176-all-layers-learn-on)) |

```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python train/train.py mnist --epochs 8 --quantised 3
python train/export.py build/train/mnist.pt
python experiments/accuracy.py mnist
```

The computed `shapes` ([chapter 16](../docs/16-synthetic.md)) train like MNIST, with new pictures in every epoch: `python train/train.py shapes --epochs 20 --quantised 4`, half an hour on two cores.

`--sturdy` disturbs every second training picture: darker, paler, blurred or noisy. It takes a few seconds more per epoch and [changes a lot](../docs/16-synthetic.md#168-real-pictures-computed-disturbances) for a camera that is out of focus: `python train/train.py mnist --epochs 8 --quantised 3 --sturdy --tag sturdy`.

CIFAR-10 and Tiny ImageNet take one to two and a half hours on the four virtual cores of a GitHub runner: open *Actions*, choose [*training*](../.github/workflows/training.yml) and press *Run workflow*. The weights are artifacts of the run.

The networks for the design with [one circuit per layer](../docs/10-streaming.md) have four bits everywhere and train alone, so they are quick: 25 minutes for the digits, under an hour for the photos on two cores:

```bash
python train/train.py cifar10 --only w25_r32 --bits 4 --everything --epochs 60 --quantised 20 --lr-quantised 0.02 --tag stream
```

The exact command of every network stands on the page of its dataset, [`results/`](../results/README.md).

How and why: [chapter 4](../docs/04-training.md). The settings of every finished training are in `results/training_<name>.json`.
