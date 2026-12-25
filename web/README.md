# web · the camera in a browser

The page writes, looks, compares all modes, makes pictures harder, shows what every layer sees and learns your own things. It computes the same integers as the circuit: `engine.wasm` is the C++ of [`ps/`](../ps/README.md), compiled for browsers.

```bash
python web/build.py --serve          # http://localhost:8000
```

The same page is meant for <https://vkhs.github.io/Multi-Mode-Smart-FPGA-Camera/>. It appears there when GitHub Pages is switched on for this repository: *Settings, Pages, Source: GitHub Actions*, then *Actions, page, Run workflow*.

| file | content |
|---|---|
| `index.html`, `page.css`, `page.js` | the page |
| `camera.js` | network files, modes, frames, clocks and the lesson: what `camnet/` and `pynq/` do in Python |
| `engine.wasm` | the engine, the preparation of frames and the learning step; made by `build.sh` from `ps/engine.cpp`, `ps/frame.h` and `api.cpp` |
| `build.py` | puts the page, the networks and the placed cells of the chip into `build/site` |
| `test.mjs` | the numbers of Python against those of JavaScript, called by [`sim/test_web.py`](../sim/test_web.py) |
| `browser.mjs` | the page in Chrome: writing with the mouse, all networks, noise, a lesson with a film as webcam |
| `b612-*.woff2` | the typeface [B612](https://github.com/polarsys/b612), SIL Open Font License (`b612-license.txt`) |
| `coffee.jpg` | a photo by Rachel Michetti, CC0, from [scikit-image](https://scikit-image.org) |

The chip on the page is the real one: every point is a look-up table, a flip-flop, a memory or a multiplier at its place in `overlay/smartcam.bit`. The parts light up by the [clock model](../docs/08-engine.md), some thousand times slower than in the chip.

**In a fork** the page can be yours in the same way: the workflow [`page`](../.github/workflows/page.yml) tests it after every push and publishes it. A network at `weights/mine.npz` appears there under "Your own things" ([Chapter 17](../docs/17-your-classes.md)).
