"""The live camera: frames from a USB webcam, a class for every frame, and a web page with the picture, the probabilities and one button per mode.

    python3 pynq/camera.py                               # webcam at the USB port of the board; open http://<board>:8080 in a browser
    python3 pynq/camera.py --source demo:digits          # no webcam: a film from demo/scenes.py; also belt, search, dusk, slides
    python3 pynq/camera.py --source cifar10              # the test pictures of a dataset, one after the other
    python3 pynq/camera.py --source film.mp4 --task cifar10 --mode auto
    python3 pynq/camera.py --grid 5x3                    # where is the object? the fast network searches 15 squares, the accurate one decides
    python3 pynq/camera.py --source mnist --simulate     # without a board

One thread reads the source and keeps the newest frame only, so the answer always belongs to the present. The main loop classifies it. The web server
runs beside both; it can watch and switch, nothing else. Modes: eco, fast, balanced, accurate, and auto = fast, then accurate if the confidence is low.
"""
import argparse
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from smartcam import scale, squares  # noqa: F401 - squares for the notebooks


# ---------------------------------------------------------------------- sources
class Webcam:
    """A camera number, a film or a stream address: everything that OpenCV opens. label is there for the sources that know what they show."""
    label = None

    def __init__(self, source, patience=30):
        self.source, self.live, self.patience = str(source), str(source).isdigit(), patience
        if self.live and sys.platform == "linux" and not Path(f"/dev/video{source}").exists():
            raise RuntimeError(f"no webcam: /dev/video{source} does not exist. Without one: --source demo:digits")
        if not self.open():
            raise RuntimeError(f"OpenCV cannot open the source {source!r}")

    def open(self):
        import cv2

        self.cap = cv2.VideoCapture(int(self.source) if self.live else self.source)
        if self.live:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return self.cap.isOpened()

    def read(self):
        """The next frame, or None at the end of a film. A webcam that falls silent, because somebody has touched its plug, is opened again."""
        good, frame = self.cap.read()
        end = time.monotonic() + self.patience
        while not good and self.live and time.monotonic() < end:
            self.cap.release()
            time.sleep(1)
            if self.open():
                good, frame = self.cap.read()
        return frame[:, :, ::-1] if good else None


class Dataset:
    """The test pictures of a dataset as a camera with `rate` frames per second. label: the true class of the last frame."""

    def __init__(self, task, rate=5.0):
        from measure import test_set

        self.d, self.k, self.pause, self.label = test_set(task), -1, 1 / rate, None

    def read(self):
        if self.k >= 0:
            time.sleep(self.pause)
        self.k = (self.k + 1) % len(self.d.x_test)
        self.label = self.d.classes[self.d.y_test[self.k]]
        x = self.d.x_test[self.k]
        return x if x.shape[2] == 3 else np.repeat(x, 3, 2)


class Newest(threading.Thread):
    """Reads the source as fast as it delivers and keeps one frame, together with its number and its label."""

    def __init__(self, source):
        super().__init__(daemon=True)
        self.source, self.last, self.ended, self.trouble, self.new = source, (None, 0, None), False, "", threading.Condition()
        self.start()

    def run(self):
        while not self.ended:
            try:
                f = self.source.read()
            except Exception as e:                                         # the main loop has to hear of it
                f, self.trouble = None, f"{type(e).__name__}: {e}"
            with self.new:
                if f is None:
                    self.ended = True
                else:
                    self.last = f, self.last[1] + 1, getattr(self.source, "label", None)
                self.new.notify_all()

    def after(self, number, seconds=5.0):
        """Wait for a frame that is newer than `number`: (frame, its number, label), or None if there is none."""
        with self.new:
            self.new.wait_for(lambda: self.last[1] > number or self.ended, seconds)
            return self.last if self.last[1] > number else None


class Every:
    """The other way: every frame of the source, one after the other, however long each of them takes. For films that are evaluated."""

    def __init__(self, source):
        self.source, self.ended, self.trouble = source, False, ""

    def after(self, number, seconds=0):
        f = None if self.ended else self.source.read()
        self.ended = f is None
        return None if f is None else (f, number + 1, getattr(self.source, "label", None))


# ---------------------------------------------------------------------- one frame
def brighten(frame):
    """A dark picture becomes a bright one: its lightest parts rise to 220. The datasets hold hardly any dark pictures. At a quarter of the brightness the
    accurate network falls from 89 to 36 %, and with this step it stays at 87 % (docs/15-tests.md). Bright pictures stay as they are."""
    step = max(1, min(frame.shape[:2]) // 48)
    top = np.percentile(frame[::step, ::step].max(2), 98)
    if top >= 160:
        return frame
    return np.minimum(np.arange(256) * min(20.0, 220 / max(1.0, top)) + 0.5, 255).astype(np.uint8)[frame]


N, BLOCK = 192, 24                                                         # the picture in which an object is looked for; 192 is a multiple of all input sizes
BETWEEN = np.array([np.interp((np.arange(N) + 0.5) / BLOCK - 0.5, np.arange(N // BLOCK), e) for e in np.eye(N // BLOCK)], np.float32).T   # from blocks to pixels


def nearest_run(line, gap):
    """First and last position of the stretch of True that is closest to the middle; gaps up to `gap` belong to it. None if there is no True at all."""
    at, middle = np.flatnonzero(line), len(line) / 2
    if not len(at):
        return None
    runs = [(int(r[0]), int(r[-1])) for r in np.split(at, np.flatnonzero(np.diff(at) > gap) + 1)]
    return min(runs, key=lambda r: (max(r[0] - middle, middle - r[1], 0), r[0] - r[1]))


def cut_out(frame, task):
    """A digit on paper or a garment on a dark ground -> a picture as the datasets have it, wherever the object lies in the middle square and however large it
    is. The makers of the datasets have done the same: digits fill 20 of 28 pixels around their centre of mass, clothes 28 of 28. Without this step a digit
    of a fifth of the frame's height is read right in 27 %, with it in 95 % (docs/15-tests.md)."""
    digit, x = task == "mnist", scale(frame, N, 1)[..., 0].astype(np.float32)
    edge = np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]])
    if np.median(edge) > 127:                                              # paper: dark on bright
        x, edge = 255 - x, 255 - edge
    if digit:                                                              # shadows on the paper: the ground is what most pixels of a block and of its neighbours have
        n = N // BLOCK
        g = np.partition(x.reshape(n, BLOCK, n, BLOCK).transpose(0, 2, 1, 3).reshape(n, n, -1), BLOCK * BLOCK // 3, 2)[..., BLOCK * BLOCK // 3]
        g = np.pad(g, 1, mode="edge")
        g = np.min([g[a:a + n, b:b + n] for a in range(3) for b in range(3)], 0)
        x = x - BETWEEN @ g @ BETWEEN.T - 8
    else:
        x = x - np.median(edge) - 10
    x = np.clip(x / max(20.0, np.partition(x.ravel(), -50)[-50]), 0, 1)
    ink = x > (0.35 if digit else 0.1)
    if digit:                                                              # what is left of the shadows would be ink for the network
        x = np.clip((x - 0.25) / 0.55, 0, 1)
    rows, columns = None, nearest_run(ink.sum(0) >= 2, N // 16)
    if columns:
        rows = nearest_run(ink[:, columns[0]:columns[1] + 1].sum(1) >= 2, N // 8)
    if rows:
        columns = nearest_run(ink[rows[0]:rows[1] + 1].sum(0) >= 2, N // 16) or columns
    if not rows or max(rows[1] - rows[0], columns[1] - columns[0]) < N // 12:    # nothing there
        return (255 * x).astype(np.uint8)
    piece = x[rows[0]:rows[1] + 1, columns[0]:columns[1] + 1]
    h, w = piece.shape
    side, y, z = round(max(h, w) * 32 / (20.5 if digit else 28)), (h - 1) / 2, (w - 1) / 2
    if digit:
        y, z = (piece.sum(1) @ np.arange(h)) / piece.sum(), (piece.sum(0) @ np.arange(w)) / piece.sum()
    out = np.zeros((side, side), np.uint8)
    top, left = min(max(0, round((side - 1) / 2 - y)), side - h), min(max(0, round((side - 1) / 2 - z)), side - w)
    out[top:top + h, left:left + w] = 255 * piece
    return out


def like_the_dataset(frame, task):
    """What the networks know from their datasets: digits and clothes cut out, bright on black; photos in daylight. Small pictures come from a dataset and
    stay as they are."""
    if min(frame.shape[:2]) <= 64:
        return frame
    return cut_out(frame, task) if task in ("mnist", "fashion") else brighten(scale(frame, N, 3))


def as_grid(text):
    """"5x3" -> (5, 3): columns, rows."""
    try:
        columns, rows = map(int, text.lower().split("x"))
        if 1 <= columns <= 16 and 1 <= rows <= 16:
            return columns, rows
    except ValueError:
        pass
    raise ValueError(f"a grid is written as columns x rows, for example 5x3, up to 16x16, and not {text!r}")


class Loop:
    """Source -> camera -> state for the page. `step` handles one frame; settings change between frames.

    every: no frame is left out, for films that are evaluated. Otherwise the newest frame counts, and the answer belongs to the present.
    """

    def __init__(self, cam, source, task, mode, limit=0.8, grid=None, every=False):
        self.cam, self.source, self.limit, self.grid, self.setting = cam, source, limit, grid, (task, mode)
        if task not in cam.modes or mode not in self.modes(task):
            raise ValueError(f"no mode {mode!r} for {task!r}, only {', '.join(self.modes(task)) if task in cam.modes else ', '.join(cam.modes)}")
        self.newest = (Every if every else Newest)(source)
        self.number, self.frames, self.times, self.state, self.picture, self.looked_at, self.ready = 0, 0, [], {}, None, None, threading.Condition()

    def modes(self, task):
        names = list(self.cam.modes[task])
        return names + ["auto"] if {"fast", "accurate"} <= set(names) else names

    def choose(self, task=None, mode=None):
        """From the page, in another thread than `step`: so both settings change in one piece. Unknown names change nothing."""
        old = self.setting
        task = task if task in self.cam.modes else old[0]
        mode = mode if mode in self.modes(task) else old[1] if old[1] in self.modes(task) else self.modes(task)[0]
        self.setting = task, mode

    def step(self):
        """One frame. False if none has come."""
        got = self.newest.after(self.number)
        if got is None:
            return False
        frame, self.number, label = got
        task, mode = self.setting
        t, cam, box = time.perf_counter(), self.cam, None
        cam.select(task, "fast" if mode == "auto" else mode)
        if self.grid:                                                      # auto: the fast network searches, the accurate one decides
            x = brighten(frame) if task not in ("mnist", "fashion") else frame
            a, box = cam.find(x, self.grid, ("fast", "accurate") if mode == "auto" else (mode,))
        else:
            x = like_the_dataset(frame, task)
            a = cam.adaptive(x, self.limit) if mode == "auto" else cam(x)
        top, used, logic = a.top, a.mode, a.ms["logic"]
        now = time.perf_counter()
        self.times = [v for v in self.times if v > now - 2] + [now]
        with self.ready:
            self.frames += 1
            self.picture, self.looked_at = frame, x if box is None else x[box[1]:box[1] + box[2], box[0]:box[0] + box[2]]
            self.state = dict(input=cam.nets[task].profiles[cam.modes[task][used]].size, limit=self.limit, task=task, mode=mode, used=used, tasks=list(cam.modes), modes=self.modes(task), top=top, box=box, size=list(frame.shape[1::-1]), profile=cam.modes[task][used], label=label,
                              logic_ms=round(logic, 3), frame_ms=round(1e3 * (now - t), 2), rate=round((len(self.times) - 1) / max(1e-9, now - self.times[0]), 1), frames=self.frames, repeated=cam.logic.errors, simulated=cam.simulated)
            self.ready.notify_all()
        return True

    def small(self):
        """What the network has seen of the last frame, [size, size, 1 or 3]."""
        with self.ready:
            x, s = self.looked_at, self.state
        x = x[..., None] if x.ndim == 2 else x
        return scale(x, s["input"], self.cam.nets[s["task"]].colours)

    def run(self, frames=0, show=None):
        """Until the source ends, `frames` frames are done or Ctrl-C comes. show: called after every frame. Returns why it is over."""
        try:
            while frames == 0 or self.frames < frames:
                if self.step():
                    if show:
                        show(self.state)
                elif self.newest.ended:
                    return f"the source has failed: {self.newest.trouble}" if self.newest.trouble else f"the source has ended after {self.number} frames"
                else:
                    print("waiting for the source ...", flush=True)
            return f"{self.frames} frames"
        except KeyboardInterrupt:
            return "stopped"
        finally:
            self.newest.ended = True


# ---------------------------------------------------------------------- web page
PAGE = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width"><link rel=icon href="data:,"><title>Smart camera</title><style>
body{margin:0;font:15px system-ui,sans-serif;background:#11151c;color:#e8ecf2;display:flex;flex-wrap:wrap;gap:24px;padding:24px}
#view{position:relative;width:min(640px,92vw);align-self:flex-start}#view img{width:100%;border-radius:10px;display:block;background:#000}
#box{position:absolute;border:3px solid #00b894;border-radius:6px;display:none}#side{flex:1;min-width:280px;max-width:520px}
h1{font-size:30px;margin:0 0 4px}small{color:#98a3b5}p{margin:14px 0 0}.row{display:flex;align-items:center;margin:5px 0}.row span:first-child{width:130px;overflow:hidden;white-space:nowrap}
.bar{height:14px;background:#00b894;border-radius:4px;margin-right:8px}#top{height:126px;margin-top:8px}.two{display:flex;gap:16px;margin-top:14px}.two div:last-child{flex:1}
#input{width:96px;height:96px;image-rendering:pixelated;border-radius:6px;background:#000;display:block;margin-top:4px}#past{width:100%;height:96px;display:block;margin-top:4px;background:#1a202b;border-radius:6px}
button{font:inherit;color:inherit;background:#232a36;border:1px solid #3a4456;border-radius:8px;padding:7px 13px;margin:4px 6px 0 0;cursor:pointer}</style>
<div id=view><img id=picture alt="the camera"><div id=box></div></div>
<div id=side><h1 id=name>...</h1><small id=info></small><div id=top></div>
<div class=two><div><small id=size>what the network sees</small><img id=input alt=""></div><div><small>confidence of the last frames</small><canvas id=past></canvas></div></div>
<p><small>mode</small><br><span id=modes></span><p><small>network</small><br><span id=tasks></span></div><script>
const $=i=>document.getElementById(i),colour={eco:'#7d8aa0',fast:'#257de0',balanced:'#8a63d2',accurate:'#e8743b',only:'#257de0',auto:'#00937a'};
let past=[],seen=0;
function buttons(e,list,on,key){if(e.dataset.s==list+on)return;e.dataset.s=list+on;
 e.replaceChildren(...list.map(x=>{const b=document.createElement('button');b.textContent=x;if(x==on)b.style.background=b.style.borderColor=key=='mode'?colour[x]:'#257de0';
 b.onclick=()=>fetch('/set?'+key+'='+x,{method:'POST'});return b}))}
function draw(s){const c=$('past'),g=c.getContext('2d'),r=devicePixelRatio||1,w=c.width=c.clientWidth*r,h=c.height=c.clientHeight*r,n=Math.floor(w/(5*r));past=past.slice(-n);
 past.forEach(([p,m],i)=>{g.fillStyle=colour[m]||'#257de0';g.fillRect(5*r*i+r,h*(1-.96*p),4*r,h)});
 if(s.mode=='auto'&&!s.box){g.strokeStyle='#e8ecf2';g.setLineDash([4*r,4*r]);g.beginPath();g.moveTo(0,h*(1-.96*s.limit));g.lineTo(w,h*(1-.96*s.limit));g.stroke()}}
function show(i,b){const u=URL.createObjectURL(b);i.onload=()=>URL.revokeObjectURL(u);i.src=u}
async function tick(){let wait=20;try{const r=await fetch('/frame?after='+seen);if(r.status==200){const s=JSON.parse(r.headers.get('X-State')),both=await r.blob(),n=+r.headers.get('X-First');seen=s.frames;
 show($('picture'),both.slice(0,n));show($('input'),both.slice(n));
 $('name').textContent=s.top[0][0]+'  '+Math.round(100*s.top[0][1])+' %';
 $('info').textContent=`${s.mode=='auto'?'auto: '+s.used:s.used} (${s.profile}) · ${s.logic_ms?s.logic_ms+' ms in the logic':'on the processor'} · `+(s.simulated?'simulated chip':`${s.frame_ms} ms per frame · ${s.rate} frames/s`)+(s.repeated?` · ${s.repeated} transfers repeated`:'')+(s.label?` · true class: ${s.label}`:'');
 $('top').replaceChildren(...s.top.map(([n,p])=>{const r=document.createElement('div');r.className='row';const a=document.createElement('span');a.textContent=n;const m=document.createElement('div');m.className='bar';
 m.style.width=(2+240*p)+'px';const v=document.createElement('span');v.textContent=(100*p).toFixed(1)+' %';r.append(a,m,v);return r}));
 $('size').textContent=`the network sees ${s.input} x ${s.input}`;past.push([s.top[0][1],s.used]);draw(s);
 buttons($('modes'),s.modes,s.mode,'mode');buttons($('tasks'),s.tasks,s.task,'task');
 const b=$('box');b.style.display=s.box?'block':'none';if(s.box){const[x,y,d]=s.box,[w,h]=s.size;b.style.left=100*x/w+'%';b.style.top=100*y/h+'%';b.style.width=100*d/w+'%';b.style.height=100*d/h+'%'}}
}catch(e){wait=500}setTimeout(tick,wait)}tick()</script>"""


def jpeg(frame):
    if max(frame.shape[:2]) < 200:                                     # small test pictures: enlarge, so that the page shows pixels and not a blur
        frame = frame.repeat(8, 0).repeat(8, 1)
    frame = frame.repeat(3, 2) if frame.shape[2] == 1 else frame
    try:
        import cv2

        return cv2.imencode(".jpg", frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    except ImportError:
        try:
            from PIL import Image
        except ImportError as e:
            raise ImportError("the web page needs OpenCV or Pillow for its pictures: pip install pillow") from e
        b = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(frame)).save(b, "JPEG", quality=80)
        return b.getvalue()


def serve(loop, port, host=""):
    """For browsers and other programs:

        GET  /                     the page
        GET  /frame?after=n        waits for a frame with a higher number than n: the JPEG of the camera and, right behind it, the JPEG of what the network has seen;
                                   X-First is the length of the first one, X-State the answer as JSON. All three belong together. 204 if nothing comes for two seconds
        GET  /state                the answer alone
        GET  /stream               the pictures as motion JPEG, for VLC or OpenCV. Browsers show such a stream one frame late
        POST /set?task=t&mode=m    changes the network or the mode
    """
    jpeg(np.zeros((8, 8, 3), np.uint8))                                    # if that does not work, then now and not in the thread of a visitor

    class Handler(BaseHTTPRequestHandler):
        def reply(self, kind, body, code=200, **more):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for k, v in more.items():
                self.send_header(k.replace("_", "-"), v)
            self.end_headers()
            self.wfile.write(body)

        def frame(self, after):
            with loop.ready:
                loop.ready.wait_for(lambda: loop.frames > after, 2)
                new, state, picture = loop.frames > after, loop.state, loop.picture
                small = loop.small() if new else None
            if new:
                first = jpeg(picture)
                self.reply("image/jpeg", first + jpeg(small), X_First=str(len(first)), X_State=json.dumps(state))
            else:
                self.reply("text/plain", b"", 204)

        def do_GET(self):
            u = urlparse(self.path)
            path, number = u.path, parse_qs(u.query).get("after", ["0"])[0]
            if path == "/":
                self.reply("text/html; charset=utf-8", PAGE.encode())
            elif path == "/state":
                self.reply("application/json", json.dumps(loop.state).encode())
            elif path == "/frame":
                self.frame(int(number) if number.isdigit() else 0)
            elif path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                seen = 0
                try:
                    self.wfile.write(b"--frame\r\n")
                    while not loop.newest.ended:
                        with loop.ready:
                            loop.ready.wait_for(lambda: loop.frames > seen, 2)
                            picture, seen = loop.picture, loop.frames
                        if picture is not None:
                            j = jpeg(picture)
                            self.wfile.write(b"Content-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n--frame\r\n")
                        time.sleep(0.04)                                 # 25 pictures per second are enough for the eye, and leave the processor alone
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.reply("text/plain", b"not here", 404)

        def do_POST(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/set":
                loop.choose(q.get("task"), q.get("mode"))
            self.reply("application/json", b"{}")

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def open_source(name, rate=None):
    """A dataset, a demo film (demo:digits), or what OpenCV opens. Returns (source, its task or None)."""
    from camnet.nets import TASKS

    if name in TASKS:
        return Dataset(name, rate or 5.0), name
    if name.startswith("demo:"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
        from scenes import Film, scene

        film = Film(scene(name[5:]), rate or 10.0, forever=True)
        return film, film.scene.task
    return Webcam(name), None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="number of the webcam, a film, demo:digits (belt, search, dusk, slides), or a dataset")
    ap.add_argument("--task", choices=["mnist", "fashion", "cifar10", "tinyimagenet"])
    ap.add_argument("--mode", default="auto", choices=["eco", "fast", "balanced", "accurate", "auto"])
    ap.add_argument("--limit", type=float, default=0.8, help="confidence below which the mode auto asks the accurate network")
    ap.add_argument("--grid", help="columns x rows, such as 5x3")
    ap.add_argument("--rate", type=float, help="frames per second of a dataset (5) or a demo (10)")
    ap.add_argument("--frames", type=int, default=0, help="stop after so many frames")
    ap.add_argument("--port", type=int, default=8080, help="0: no page, the answers are printed")
    ap.add_argument("--host", default="", help="address to listen at; default: every network of the board, so anybody in them can watch")
    ap.add_argument("--processor", action="store_true", help="without the logic")
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    if a.simulate:
        os.environ["SMARTCAM_SIMULATE"] = os.environ.get("SMARTCAM_SIMULATE") or "1"
    from camnet.integers import WEIGHTS
    from smartcam import SmartCamera, open_board

    try:
        grid = as_grid(a.grid) if a.grid else None
        source, known = open_source(a.source, a.rate)
    except (ValueError, RuntimeError) as e:
        ap.error(str(e))
    task = a.task or known or "cifar10"
    grid = grid or getattr(getattr(source, "scene", None), "grid", None)
    tasks = [task] if task == "tinyimagenet" else [t for t in ("mnist", "fashion", "cifar10") if (WEIGHTS / f"{t}.npz").exists()]
    cam = SmartCamera(None if a.processor else open_board(), tasks=tasks)
    loop, show = Loop(cam, source, task, a.mode, a.limit, grid), None
    if a.port:
        serve(loop, a.port, a.host)
        print(f"open http://<address of the board>:{a.port}   (stop: Ctrl-C)")
    else:
        show = lambda s: print(f"{s['frames']:5d}  {s['top'][0][0]:14s} {100 * s['top'][0][1]:3.0f} %  {s['used']:9s} {s['logic_ms']:.3f} ms in the logic" + (f"   true class: {s['label']}" if s["label"] else ""), flush=True)
    why = loop.run(a.frames, show)
    print(why + (f"; {cam.logic.errors} transfers were repeated, the last one because: {cam.logic.trouble}" if cam.logic.errors else ""))
    return "failed" in why


if __name__ == "__main__":
    sys.exit(main())
