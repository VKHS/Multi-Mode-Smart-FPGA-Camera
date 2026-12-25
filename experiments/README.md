# experiments · the numbers of the chapters

| script | result | chapter |
|---|---|---|
| `accuracy.py` | accuracy of every profile on the complete test sets, as integers | [13](../docs/13-results.md) |
| `cascade.py` | the adaptive mode: accuracy and clocks for every limit; is the confidence right? | [9](../docs/09-modes.md#94-the-adaptive-mode) |
| `design_space.py` | the ladder of strategies, engines of other sizes, clocks per layer | [7](../docs/07-strategies.md) |
| `bits.py` | which section of a network needs its bits? | [5](../docs/05-integers.md#54-which-section-needs-its-bits) |
| `pruning.py` | single weights become zero: what it costs, and why it saves nothing here (needs the training pictures) | [3](../docs/03-networks.md#35-pruning-zeros-do-not-make-a-layer-shorter) |
| `reconfiguration.py` | the price of changing the circuit instead of the commands | [9](../docs/09-modes.md#93-the-alternative-reconfiguring-the-fpga) |
| `ps_profile.py` | times on the Cortex-A9 | [6](../docs/06-processor.md) |
| `live.py` | what the camera can stand: small objects, darkness, a photo somewhere on a wall; with and without the steps that prepare a frame | [15](../docs/15-tests.md#153-what-the-demonstrations-have-found) |
| `synthetic.py` | computed shapes: how far is every mode from the best that is possible, and how honest is its confidence? | [16](../docs/16-synthetic.md#164-a-dataset-with-a-known-limit) |
| `disturbed.py` | real pictures with computed noise, blur, shadow, distance ...: what do the modes stand? | [16](../docs/16-synthetic.md#168-real-pictures-computed-disturbances) |
| `own.py` | own classes: how many photos does a new classifier need, and how honest is its exam? | [17](../docs/17-your-classes.md#175-how-good-is-it) |

The complete test sets through every implementation are the task of [`reproduce.py`](../docs/19-reproduce.md); its results have [a page per dataset](../results/README.md).

Each script writes a file in `results/`; `python scripts/tables.py` puts the numbers into the documents, `python figures/scripts/results.py` into the plots.
