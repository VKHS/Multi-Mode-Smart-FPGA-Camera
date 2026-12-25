<!-- Written by scripts/pages.py. Do not edit. -->
# Results

## By dataset

Every dataset has a folder with a page of its own: accuracy, every single answer, confusions, clocks, and how many pictures each implementation has computed.

| dataset,&nbsp;tag,&nbsp;last&nbsp;run | `eco` % | `fast` % | `balanced` % | `accurate` % | `auto` % | `stream` % |
|---|---:|---:|---:|---:|---:|---:|
| **[MNIST](mnist/README.md)**<br>[![mnist](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/mnist.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/mnist.yml?query=branch%3Amain) | 97.89 | 98.55 | 98.94 | 99.48 | 99.48 | 98.73 |
| **[Fashion-MNIST](fashion-mnist/README.md)**<br>[![fashion-mnist](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/fashion-mnist.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/fashion-mnist.yml?query=branch%3Amain) | 86.57 | 88.59 | 89.52 | 92.40 | 92.23 | 88.75 |
| **[CIFAR-10](cifar-10/README.md)**<br>[![cifar-10](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/cifar-10.yml?query=branch%3Amain) | 75.54 | 81.29 | 84.65 | 89.62 | 89.25 | 82.12 |
| **[Tiny ImageNet](tiny-imagenet/README.md)**<br>[![tiny-imagenet](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/tiny-imagenet.yml/badge.svg?branch=main)](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera/actions/workflows/tiny-imagenet.yml?query=branch%3Amain) | 32.48 | 38.87 | 42.18 | 47.80 | 47.81 |  |

Right answers in per cent, of 10,000 test pictures each, with the integers that the logic computes. The same integers come out of all implementations, in Python, C++, Verilog and HLS C++:

| dataset | implementations | pictures computed | sums compared | differ |
|---|---:|---:|---:|---:|
| [MNIST](mnist/README.md) | 22 | 485,280 | 4,852,800 | 0 |
| [Fashion-MNIST](fashion-mnist/README.md) | 22 | 485,280 | 4,852,800 | 0 |
| [CIFAR-10](cifar-10/README.md) | 22 | 446,080 | 4,460,800 | 0 |
| [Tiny ImageNet](tiny-imagenet/README.md) | 17 | 414,680 | 82,936,000 | 0 |

`python reproduce.py <dataset>` repeats a page: [Chapter 19](../docs/19-reproduce.md).

## The other files

| files | from | shown in |
|---|---|---|
| `accuracy_*.json`, `training_*.json` | [`experiments/accuracy.py`](../experiments/accuracy.py), [`train/`](../train/README.md) | Chapters 4, 5, 13 |
| `cascade_*.json`, `bits_*.json`, `pruning_*.json`, `design_space.json`, `reconfiguration.json` | [`experiments/`](../experiments/README.md) | Chapters 3, 5, 8, 9 |
| `ps_profile.json` | [`experiments/ps_profile.py`](../experiments/ps_profile.py) | Chapter 6 |
| `rtl_*.json`, `hls.json`, `overlay.json`, `faults.json`, `negative.json`, `mutants.json` | [`sim/`](../sim/README.md) | Chapters 12, 15 |
| `synthesis.json`, `overlay_build.json`, `overlay_seeds.json`, `overlay_cells_*.npz`, `bitstream.json` | [`syn/`](../syn), [`overlay/`](../overlay/README.md) | Chapters 8, 10, 12 |
| `synthetic_*`, `accuracy_shapes.json` | [`experiments/synthetic.py`](../experiments/synthetic.py), [`sim/test_known.py`](../sim/test_known.py) | Chapter 16 |
| `demos.json`, `live.json`, `own_*.json` | [`demo/`](../demo/README.md), [`experiments/`](../experiments/README.md) | Chapters 15, 17 |
| `amd/` | [`scripts/amd.sh`](../scripts/amd.sh), reports of Vitis HLS and Vivado | nobody has run it yet |
