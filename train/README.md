# train · from pictures to integers

| file | content |
|---|---|
| `supernet.py` | one set of weights, a normalisation and activation steps of its own for every profile, rounding in the loop |
| `fused.c`, `fused.py` | normalisation and activation in one pass over the data, forward and backward; makes training on a processor bearable |
| `train.py` | sandwich rule, distillation, first floating point, then integers |
| `export.py` | checkpoint → `weights/<name>.npz`, integers only |

```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python train/train.py mnist --epochs 8 --quantised 3
python train/export.py build/train/mnist.pt
python experiments/accuracy.py mnist
```

CIFAR-10 and Tiny ImageNet take one to two and a half hours on the four virtual cores of a GitHub runner: open *Actions*, choose [*training*](../.github/workflows/training.yml) and press *Run workflow*. The weights are artifacts of the run.

How and why: [chapter 4](../docs/04-training.md). The settings of every finished training are in `results/training_<name>.json`.
