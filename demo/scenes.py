"""Films for the smart camera: what a webcam would see, drawn from the test pictures of the datasets, with the truth for every frame.

    from scenes import scene
    s = scene("digits")
    s.picture(12)          # frame 12, bytes [480, 640, 3]; the same number gives the same frame, always
    s.truth(12)            # dict(label=class number or None while nothing is in the middle, box=(x, y, side) or None)

    digits    MNIST             digits on squared paper, one after the other
    belt      Fashion-MNIST     clothes on a conveyor belt that never stops
    search    CIFAR-10          a photo wanders over a wall: what is it, and where?
    dusk      CIFAR-10          a slide show while the light goes out and comes back
    slides    Tiny ImageNet     200 classes

Without downloaded datasets the films use the thirty pictures of the smoke test. Needs NumPy and Pillow, so they also run on the board.
"""
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "pynq")) if p not in sys.path]
from camnet import data

W, H = 640, 480
bicubic, box = getattr(Image, "Resampling", Image).BICUBIC, getattr(Image, "Resampling", Image).BOX      # Pillow before 9.1, as on older boards


def pool(task, n, seed, choice=None):
    """n test pictures and their labels, every class equally often. From data/ if the set is there, otherwise the ones of the smoke test. choice: only these
    classes."""
    rng = np.random.default_rng(seed)
    if (data.DATA / f"{task}.npz").exists() or (data.DATA / f"{task}_test.npz").exists():
        d = data.load(task, "test")
        x, y = d.x_test, np.asarray(d.y_test, int)
    else:
        with np.load(ROOT / "pynq" / "smoke.npz") as z:
            if f"{task}/pictures" not in z.files:
                raise RuntimeError(f"this film needs the test pictures of {data.TITLES[task]}: python3 pynq/setup_board.py {task}")
            x, y = z[f"{task}/pictures"], np.arange(10)
    choice = np.arange(int(y.max()) + 1) if choice is None else np.asarray(choice)
    order = np.concatenate([rng.permutation(choice) for _ in range(-(-n // len(choice)))])[:n]
    pick = [int(rng.choice(np.flatnonzero(y == c))) for c in order]
    return x[pick], y[pick]


def smooth(h, w, cell, low, high, rng):
    """A field without edges: random values on a coarse grid, enlarged."""
    small = rng.integers(low, high + 1, (h // cell + 2, w // cell + 2), np.uint8)
    return Image.fromarray(small).resize((w, h), bicubic)


class Scene:
    """What all films share: the size, the noise of the sensor, a hand that is not quite still."""
    task, name, title, grid, mode, per_item, noise, choice = "", "", "", None, "auto", 12, 5, None

    def __init__(self, items=20, seed=0):
        self.items, self.rng = items, np.random.default_rng(seed)
        self.x, self.y = pool(self.task, items, seed + 1, self.choice)
        self.frames = items * self.per_item
        grain = self.rng.normal(0, 1, (H + 64, W + 64, 3))
        self.grain = grain.astype(np.float32)
        self.build()

    def build(self):
        pass

    def sensor(self, image, k, sigma=None):
        """The noise of the sensor: a piece of a prepared field, another one for every frame."""
        dy, dx = np.random.default_rng((7, k)).integers(0, 64, 2)
        f = np.asarray(image, np.float32) + (self.noise if sigma is None else sigma) * self.grain[dy:dy + H, dx:dx + W]
        return np.clip(f, 0, 255).astype(np.uint8)

    @staticmethod
    def sway(k, amount=5):
        return amount * np.sin(0.41 * k), 0.8 * amount * np.sin(0.29 * k + 1)

    def answer(self, k):
        """Number of the picture that is in the middle in frame k, or None."""
        return None

    def truth(self, k):
        i = self.answer(k)
        return dict(label=None if i is None else int(self.y[i]), box=None, item=i)


class Digits(Scene):
    """Dark blue ink on squared paper, large and small, high and low. The sheet is pushed on, one digit at a time: seven frames at rest, five on the way."""
    task, name, title, rest, pitch = "mnist", "digits", "Digits on paper", 7, 520

    def build(self):
        n = self.items * self.pitch + W + 200
        paper = np.asarray(smooth(H + 40, n, 160, 224, 246, self.rng), np.int16)[..., None] + np.array([6, 2, -10])
        paper[::40] -= np.array([34, 22, 4])
        paper[:, ::40] -= np.array([34, 22, 4])
        sheet = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8))
        for i, x in enumerate(self.x):
            n = int(self.rng.integers(170, 500))                           # the digit itself has 20 of the 28 pixels
            ink = Image.fromarray(x[2:-2, 2:-2, 0]).resize((n, n), bicubic).filter(ImageFilter.GaussianBlur(n / 112)).point(lambda v: min(255, max(0, 2 * v - 100)))
            room = max(0, 215 - int(0.36 * n))                             # it stays inside of the middle square
            dx, dy = self.rng.integers(-room, room + 1, 2) // (3, 1)
            sheet.paste(Image.new("RGB", ink.size, (30, 42, 112)), (int(100 + W / 2 + i * self.pitch + dx - n // 2), 20 + H // 2 + int(dy) - n // 2), ink)
        self.sheet = sheet
        self.light = Image.merge("RGB", [smooth(H, W, 220, 196, 255, self.rng)] * 3)

    def place(self, k):
        i, step = divmod(k, self.per_item)
        t = max(0.0, (step - self.rest + 1) / (self.per_item - self.rest + 1))
        return i, t * t * (3 - 2 * t)

    def picture(self, k):
        (i, t), (sx, sy) = self.place(k), self.sway(k)
        left, top = int(100 + (i + t) * self.pitch + sx), int(20 + sy)
        return self.sensor(ImageChops.multiply(self.sheet.crop((left, top, left + W, top + H)), self.light), k)

    def answer(self, k):
        i, t = self.place(k)
        return i if t < 0.05 else None


class Belt(Scene):
    """Clothes under a lamp on dark rubber. The belt never stops: 34 pixels per frame, a new piece every fourteen frames."""
    task, name, title, per_item, speed = "fashion", "belt", "Clothes on a conveyor belt", 14, 34

    def build(self):
        self.pitch = self.per_item * self.speed
        n = self.items * self.pitch + 2 * W
        rubber = np.asarray(smooth(H, n, 90, 12, 26, self.rng), np.int16)
        x = np.arange(n)[None] + np.abs(np.arange(H)[:, None] - H // 2) // 2                         # the pattern of the rubber: arrows
        rubber = rubber + 5 * (x % 68 < 6) + self.rng.integers(-2, 3, rubber.shape)
        belt = Image.fromarray(np.clip(rubber, 0, 255).astype(np.uint8))
        for i, p in enumerate(self.x):
            n = int(self.rng.integers(190, 393))
            piece = Image.fromarray(p[2:-2, 2:-2, 0]).resize((n, n), bicubic)
            at = (int(W + i * self.pitch - n // 2), H // 2 - n // 2 + int(self.rng.integers(-1, 2)) * (H - n) // 3)
            belt.paste(ImageChops.lighter(belt.crop((*at, at[0] + n, at[1] + n)), piece), at)
        self.belt = belt
        self.lamp = smooth(H, W, 200, 210, 255, self.rng)

    def left(self, k):
        return int(W / 2 - 6.5 * self.speed + k * self.speed)

    def picture(self, k):
        left = self.left(k)
        grey = ImageChops.multiply(self.belt.crop((left, 0, left + W, H)), self.lamp)
        return self.sensor(Image.merge("RGB", (grey, grey.point(lambda v: int(0.97 * v)), grey.point(lambda v: int(0.9 * v)))), k)

    def answer(self, k):
        i, off = divmod(k, self.per_item)
        return i if abs(off - 6.5) <= 1.5 else None                        # at most 51 pixels beside the middle


class Search(Scene):
    """A photo of 213 pixels wanders over a wall. The camera looks at 15 squares of every frame in one transfer (--grid 5x3)."""
    task, name, title, grid, mode, side, per_item = "cifar10", "search", "Where is the photo?", (5, 3), "auto", 213, 16

    def build(self):
        wall = np.asarray(smooth(H, W, 110, 118, 168, self.rng), np.int16)[..., None] + np.array([16, 0, -18])
        plaster = np.asarray(Image.fromarray(self.rng.integers(0, 256, (H, W), np.uint8)).filter(ImageFilter.GaussianBlur(2)), np.int16) - 128
        self.wall = Image.fromarray(np.clip(wall + plaster[..., None], 0, 255).astype(np.uint8))
        self.cards = []
        for p in self.x:
            card = Image.new("RGB", (self.side + 12,) * 2, (250, 250, 246))
            card.paste(Image.fromarray(p).resize((self.side,) * 2, bicubic), (6, 6))
            self.cards.append(card)

    def where(self, k):
        s = self.side
        return int((W - s) / 2 * (1 + 0.93 * np.sin(0.083 * k + 0.4))), int((H - s) / 2 * (1 + 0.9 * np.sin(0.127 * k)))

    def picture(self, k):
        f, (x, y) = self.wall.copy(), self.where(k)
        f.paste((70, 62, 50), (x - 2, y + 4, x + self.side + 12, y + self.side + 16))
        f.paste(self.cards[k // self.per_item], (x - 6, y - 6))
        return self.sensor(f, k)

    def answer(self, k):
        return k // self.per_item

    def truth(self, k):
        return dict(super().truth(k), box=(*self.where(k), self.side))


class Dusk(Scene):
    """A slide show in a room where the light goes out and comes back. The exposure of the camera stays as it is, so the picture gets as dark as the room."""
    task, name, title, per_item, darkest, noise = "cifar10", "dusk", "The light goes out", 5, 0.06, 4

    def build(self):
        self.pictures = [Image.fromarray(p).resize((H, H), bicubic) for p in self.x]

    def light(self, k):
        """1 in daylight; the way down and up is even in the logarithm, as for the eye."""
        return float(self.darkest ** (0.5 - 0.5 * np.cos(2 * np.pi * (k + 0.5) / self.frames)))

    def picture(self, k):
        f = Image.new("RGB", (W, H), (26, 24, 22))
        f.paste(self.pictures[k // self.per_item], ((W - H) // 2, 0))
        light = self.light(k)
        return self.sensor(np.asarray(f, np.float32) * light, k)

    def answer(self, k):
        return k // self.per_item

    def truth(self, k):
        return dict(super().truth(k), light=self.light(k))


class Slides(Scene):
    """Photos, one after the other, with a short fade between two of them. The network chooses among 200 classes. The film shows animals, food, landscapes,
    buildings and vehicles; in the photos of most other classes people are in the middle."""
    task, name, title, per_item = "tinyimagenet", "slides", "Two hundred classes", 6
    choice = (0, 4, 5, 7, 8, 11, 13, 14, 15, 16, 17, 22, 25, 27, 32, 33, 34, 35, 40, 41, 42, 44, 46, 52, 55, 56, 57, 60, 67, 68, 69, 73, 75, 76, 78, 79, 87, 93, 94, 101, 102, 105, 107, 109,
              115, 116, 117, 119, 120, 130, 131, 133, 135, 139, 140, 149, 158, 159, 160, 164, 166, 168, 170, 174, 175, 182, 184, 186, 188, 194, 195, 198, 199)

    def build(self):
        self.pictures = []
        for p in self.x:
            p = Image.fromarray(p)
            f = p.resize((16, 12), box).resize((W, H), bicubic).point(lambda v: v // 3)
            f.paste(p.resize((H, H), bicubic), ((W - H) // 2, 0))
            self.pictures.append(f)

    def picture(self, k):
        i, step = divmod(k, self.per_item)
        f = self.pictures[i]
        if step == 0 and i:
            f = Image.blend(self.pictures[i - 1], f, 0.5)
        return self.sensor(f, k)

    def answer(self, k):
        i, step = divmod(k, self.per_item)
        return i if step or not i else None


SCENES = {c.name: c for c in (Digits, Belt, Search, Dusk, Slides)}


def scene(name, items=None, seed=0):
    if name not in SCENES:
        raise ValueError(f"no film {name!r}, only {', '.join(SCENES)}")
    return SCENES[name](*([items] if items else []), seed=seed)


class Film:
    """A scene as a source for pynq/camera.py. rate: frames per second, None for as fast as they are asked for. forever: from the end back to the start."""

    def __init__(self, scene, rate=None, forever=False):
        self.scene, self.pause, self.forever, self.k, self.label, self.next = scene, 1 / rate if rate else 0, forever, -1, None, time.monotonic()
        self.names = data.CLASSES.get(scene.task) or (ROOT / "weights" / f"{scene.task}_classes.txt").read_text().splitlines()

    def read(self):
        self.k += 1
        if self.k >= self.scene.frames:
            if not self.forever:
                return None
            self.k = 0
        if self.pause:
            self.next = max(self.next + self.pause, time.monotonic() - 1)
            time.sleep(max(0.0, self.next - time.monotonic()))
        label = self.scene.truth(self.k)["label"]
        self.label = None if label is None else self.names[label]
        return self.scene.picture(self.k)
