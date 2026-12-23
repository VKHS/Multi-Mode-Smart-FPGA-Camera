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

Each writes a file in `results/`; `python scripts/tables.py` puts the numbers into the documents, `python figures/scripts/results.py` into the plots.
