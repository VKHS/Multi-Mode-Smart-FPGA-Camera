"""Pictures of a demonstration: every frame with the answer beside it, films, and a sheet with the most telling frames."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

nearest = getattr(Image, "Resampling", Image).NEAREST
PAPER, PANEL, INK, SOFT, GOOD, BAD = "#11151c", "#1a202b", "#e8ecf2", "#98a3b5", "#00b894", "#ff6b5e"
COLOUR = dict(eco="#7d8aa0", fast="#257de0", balanced="#8a63d2", accurate="#e8743b", only="#257de0")
_fonts = {}


def font(size, bold=False):
    if (size, bold) not in _fonts:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        try:
            _fonts[size, bold] = ImageFont.truetype(name, size)
        except OSError:
            try:                                                           # matplotlib brings the same letters
                import matplotlib

                _fonts[size, bold] = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)
            except ImportError:
                _fonts[size, bold] = ImageFont.load_default()
    return _fonts[size, bold]


def box(d, corners, radius, fill):
    """A bar with round corners; with plain ones where Pillow is older than 8.2, as on the board images of 2021."""
    d.rounded_rectangle(corners, radius, fill=fill) if hasattr(d, "rounded_rectangle") else d.rectangle(corners, fill=fill)


def write(d, at, text, fill, font, anchor="la"):
    """Text at its upper left corner ("la"), its upper right one ("ra") or its middle ("mm")."""
    if hasattr(d, "textsize") and anchor != "la":                          # an old Pillow takes the word anchor, but does nothing with it
        w, h = d.textsize(text, font=font)
        at, anchor = (at[0] - w, at[1]) if anchor == "ra" else (at[0] - w / 2, at[1] - h / 2), "la"
    d.text(at, text, fill=fill, font=font, **({} if anchor == "la" else dict(anchor=anchor)))


def history(d, states, x, y, w, h):
    """One bar per frame: height is the confidence, colour the mode that had the last word; a red foot marks a wrong answer."""
    d.rectangle((x, y, x + w, y + h), fill=PANEL)
    n = w // 4
    for i, s in enumerate(states[-n:]):
        d.rectangle((x + 4 * i, y + h - int(s["top"][0][1] * (h - 6)), x + 4 * i + 2, y + h), fill=COLOUR.get(s["used"], INK))
        if s["label"] is not None and s["label"] != s["top"][0][0]:
            d.rectangle((x + 4 * i, y + h - 4, x + 4 * i + 2, y + h), fill=BAD)


def page(title, picture, small, states, modes, note=""):
    """One frame of a film, 976 x 552: the camera's picture, the answer, what the network has seen, the past."""
    s = states[-1]
    f = Image.new("RGB", (976, 552), PAPER)
    d = ImageDraw.Draw(f)
    d.text((16, 12), title, fill=INK, font=font(17, True))
    write(d, (656, 14), note, SOFT, font(13), "ra")
    f.paste(Image.fromarray(picture), (16, 44))
    if s["box"]:
        x, y, q = s["box"]
        d.rectangle((16 + x, 44 + y, 16 + x + q, 44 + y + q), outline=GOOD, width=4)
    X, name, p = 676, *s["top"][0]
    d.text((X, 42), f"{name[:16]}  {100 * p:.0f} %", fill=INK, font=font(24, True))
    if s["label"] is None:
        d.text((X, 76), "between two objects", fill=SOFT, font=font(14))
    elif s["label"] == name:
        d.text((X, 76), "right", fill=GOOD, font=font(14, True))
    else:
        d.text((X, 76), f"wrong, it is: {s['label'][:24]}", fill=BAD, font=font(14, True))
    for i, (n, q) in enumerate(s["top"]):
        d.text((X, 106 + 23 * i), n[:14], fill=INK, font=font(13))
        box(d, (X + 112, 109 + 23 * i, X + 114 + int(110 * q), 121 + 23 * i), 3, GOOD)
        d.text((X + 122 + int(110 * q), 106 + 23 * i), f"{100 * q:.0f}", fill=SOFT, font=font(13))
    d.text((X, 236), f"the network sees {s['input']} × {s['input']}", fill=SOFT, font=font(12))
    f.paste(Image.fromarray(small if small.shape[2] == 3 else small.repeat(3, 2)).resize((112, 112), nearest), (X, 256))
    for i, m in enumerate(modes):
        on = m == s["used"] or (s["mode"] == "auto" and m == "fast" and s["used"] == "accurate")
        box(d, (X + 132, 256 + 29 * i, X + 236, 279 + 29 * i), 6, COLOUR[m] if on else PANEL)
        write(d, (X + 184, 267 + 29 * i), m, INK if on else SOFT, font(13), "mm")
    d.text((X, 386), f"mode {s['mode']}, " + (f"{s['logic_ms']:.3f} ms in the logic" if s["logic_ms"] else "on the processor"), fill=INK, font=font(13))
    d.text((X, 416), "confidence of the last frames", fill=SOFT, font=font(12))
    history(d, states, X, 436, 284, 88)
    return f


def save(frames, path, rate=10):
    """A film. MP4 where ffmpeg is installed, otherwise a GIF of half the size, because the noise of a camera does not compress well."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg"):
        w, h = frames[0].size
        path = path.with_suffix(".mp4")
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(rate), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "25", "-preset", "veryfast", "-movflags", "+faststart", str(path)], input=b"".join(f.tobytes() for f in frames), capture_output=True)
        if r.returncode == 0:
            return path
    path = path.with_suffix(".gif")
    small = [f.resize((f.width // 2, f.height // 2)).quantize(64) for f in frames]
    small[0].save(path, save_all=True, append_images=small[1:], duration=int(1000 / rate), loop=0)
    return path


def sheet(frames, path, columns=3):
    """Some frames side by side."""
    w, h = frames[0].size
    f = Image.new("RGB", (columns * (w + 12) - 12, -(-len(frames) // columns) * (h + 12) - 12), "#ffffff")
    for i, x in enumerate(frames):
        f.paste(x, (i % columns * (w + 12), i // columns * (h + 12)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    f.save(path)
    return path
