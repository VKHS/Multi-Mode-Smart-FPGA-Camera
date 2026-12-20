# pynq · the program of the processor side

| file | content |
|---|---|
| `smartcam.py` | the driver: `Board`, `Channel` (one direction of the DMA), `Accelerator`, `Processor` (the same interface without the logic), `SmartCamera` (tasks, modes, preparation, answers) |
| `camera.py` | the live camera: webcam, film or dataset in, a web page with buttons for modes and networks out |
| `run.py` | datasets from the command line: accuracy, times, comparison with the processor |
| `measure.py` | the measurement behind `run.py` and the notebooks |
| `setup_board.py` | once per board: compiles the processor engine, downloads the datasets |
| `notebooks/` | four lessons, from one layer to the live camera |

```python
from smartcam import SmartCamera, open_board

cam = SmartCamera(open_board())                # loads overlay/smartcam.bit, three networks with four modes each
cam.select("cifar10", "fast")
print(cam(picture))                            # truck (91 %), mode fast, 0.17 ms in the logic
print(cam.adaptive(picture))                   # asks the accurate network when the fast one is not sure
```

Step by step: [chapter 14](../docs/14-board.md). Without a board, `SMARTCAM_SIMULATE=1` lets `open_board()` return the simulated overlay; everything else stays the same.
