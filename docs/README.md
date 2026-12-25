# Documentation

Nineteen chapters, in the order in which the system was built. Each begins with the question that it answers.

| | chapter | question |
|---|---|---|
| 1 | [The task](01-task.md) | what does a smart camera have to decide, and what is measured? |
| 2 | [The PYNQ-Z2](02-pynq-z2.md) | what does the chip offer, and which budgets follow? |
| 3 | [Networks and profiles](03-networks.md) | what do the networks compute, and what do width, resolution and pruning change? |
| 4 | [Training](04-training.md) | how does one set of weights serve twelve networks? |
| 5 | [Integers](05-integers.md) | which arithmetic do all versions share, and how do two products fit one DSP slice? |
| 6 | [The network on the processor](06-processor.md) | how fast are two Cortex-A9 cores, from a Python loop to NEON? |
| 7 | [Strategies for the logic](07-strategies.md) | what is each kind of parallelism worth? |
| 8 | [The multi-mode engine](08-engine.md) | how does one engine keep busy with every shape of network? |
| 9 | [Modes at run time](09-modes.md) | what does a mode change cost, and when should the camera change its mode? |
| 10 | [One circuit per layer](10-streaming.md) | what does the opposite design gain and lose? |
| 11 | [The system](11-system.md) | how do a webcam, Python, a DMA and the engine work together? |
| 12 | [Verification](12-verification.md) | how do we know that the bits in the file compute the network? |
| 13 | [Results](13-results.md) | accuracy, speed, resources, from MNIST to Tiny ImageNet |
| 14 | [On the board](14-board.md) | how do I run it? |
| 15 | [Smoke test, demonstrations, and a harder look](15-tests.md) | does it work here and now, what can it do, and would the tests notice if it did not? |
| 16 | [Synthetic data](16-synthetic.md) | who checks the reference, how good could the answers be, and what do the modes stand? |
| 17 | [Your own classes](17-your-classes.md) | how does the same circuit learn to see other things? |
| 18 | [The three accelerators in HLS C++](18-hls.md) | what does the same hardware look like as a C++ program? |
| 19 | [Every result once more](19-reproduce.md) | can I get the same numbers on my own computer? |
| | [References](references.md) | papers, manuals, datasets, tools |
