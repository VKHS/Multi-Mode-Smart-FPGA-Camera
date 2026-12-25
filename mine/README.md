# mine · put your photos here, in your fork

1. **Fork** this repository, and switch on the workflows of your fork: *Actions*, then the green button.
2. **Add photos**: *Add file, Upload files*. One folder per class, for example `mine/cup/`, `mine/keys/`, `mine/nothing/`, with twenty or more pictures in each. GitHub takes up to a hundred files at once.
3. The workflow [**my classes**](../.github/workflows/mine.yml) starts by itself. It teaches the network, examines it, runs it on the simulated chip, writes a report on its page, and stores the network as `weights/mine.npz` in your fork.
   All layers can learn as well, which [pays](../docs/17-your-classes.md#176-all-layers-learn-on) the more, the more photos there are: *Actions, my classes, Run workflow*, and a tick at *all layers*. The run then takes ten minutes.
4. **On the board**: `git pull && python3 pynq/camera.py --network weights/mine.npz`. The bitstream stays as it is.
5. **In the browser**: switch on *Settings, Pages, Source: GitHub Actions*, and your fork has a page of its own, with your classes on it.

A fork is public. If the photos are not for everybody, use the [page in the browser](https://vkhs.github.io/Multi-Mode-Smart-FPGA-Camera/#teach), which sends nothing anywhere, or your own PC: `python -m camnet.teach photos/ mine.npz`.

What it can learn, from how many photos, and why the circuit does not mind: [Chapter 17](../docs/17-your-classes.md).
