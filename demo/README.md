# demo · films with known content, and marks to meet

```bash
python3 demo/play.py                       # all six, on the board; on a PC with --simulate
python3 demo/play.py digits belt --films   # two of them; a film and a sheet of each in build/demo/
python3 pynq/camera.py --source demo:dusk  # one of them live in the browser
```

| file | content |
|---|---|
| `play.py` | the demonstrations: each sends a film through the complete camera program and compares the answers with the truth. A demonstration that misses one of its marks fails |
| `scenes.py` | draws the films from test pictures: ink on squared paper, a belt with clothes, photos on a wall, a room that gets dark, slides |
| `film.py` | puts the answers beside the frames; films with ffmpeg, or as GIF without it |
| `record.py` | records the web page of the camera, `figures/results/camera.gif` |

| demonstration | dataset | what it shows |
|---|---|---|
| `digits` | MNIST | digits of any size, anywhere on the paper |
| `belt` | Fashion-MNIST | the same film in every mode; the adaptive one is as good as the accurate one, in fewer clocks |
| `search` | CIFAR-10 | what is it, and where? The fast network searches, the accurate one decides |
| `dusk` | CIFAR-10 | the light goes out and comes back |
| `slides` | Tiny ImageNet | 200 classes |
| `cameras` | all three simple ones | three cameras, one chip: three networks in one transfer, each in another mode with every frame |

As long as a dataset has not been downloaded, its film shows the ten pictures of the smoke test; `slides` needs `python3 pynq/setup_board.py tinyimagenet`. The marks and the numbers of the documents belong to the complete test sets. What the demonstrations have shown, also about the weak points of the camera: [chapter 15](../docs/15-tests.md).
