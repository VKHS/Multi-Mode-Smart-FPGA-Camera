"""The program of the board on the simulated overlay: registers, errors, modes, the live camera and its web page."""
import json
import shutil
import threading
import time
import urllib.request

import numpy as np
import pytest

from camnet.integers import run

pytestmark = pytest.mark.skipif(not shutil.which("verilator"), reason="needs Verilator")


@pytest.fixture(scope="module")
def cam():
    from board import Board
    from smartcam import SmartCamera
    from vectors import random_network

    return SmartCamera(Board(), nets={"mnist": random_network("mnist", seed=1), "fashion": random_network("fashion", seed=2)})


def pictures(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 32, 32, 1), np.uint8)


def test_identification(cam):
    assert cam.logic.kind == "multi-mode engine"
    assert cam.logic.status()["state"] == "ready"


def test_every_mode_and_every_change(cam):
    for k, x in enumerate(pictures(8)):
        task, mode = ("mnist", "fashion")[k % 2], ("eco", "accurate", "fast", "balanced")[k // 2]
        cam.select(task, mode)
        small = cam.prepare(x)
        sums, best = cam.logic.run(task, cam.profile, small)
        want = run(cam.nets[task], cam.profile, small[None])[0]
        assert (sums == want).all() and best == want.argmax()


def test_maps(cam):
    cam.select("mnist", "fast")
    x, trace = cam.prepare(pictures(1, 5)[0]), []
    want = run(cam.nets["mnist"], cam.profile, x[None], trace)[0]
    maps, sums = cam.logic.maps("mnist", cam.profile, x)
    assert (sums == want).all() and len(maps) == len(trace) // 2 and all((m == t[0]).all() for m, t in zip(maps, trace[1::2]))


def test_batch_and_processor(cam):
    from smartcam import SmartCamera

    alone = SmartCamera(None, nets=cam.nets)
    cam.select("fashion", "eco"), alone.select("fashion", "eco")
    x = np.stack([cam.prepare(p) for p in pictures(7, 1)])
    assert (cam.logic.run_batch("fashion", cam.profile, x) == alone.logic.run_batch("fashion", cam.profile, x)).all()


def test_adaptive(cam):
    x = pictures(1, 2)[0]
    sure, unsure = cam.adaptive(x, limit=0.0), cam.adaptive(x, limit=1.1)
    assert (sure.mode, unsure.mode) == ("fast", "accurate")
    assert unsure.clocks > sure.clocks and unsure.ms["logic"] > sure.ms["logic"]


def test_errors_and_reset(cam, monkeypatch):
    from smartcam import TransferError

    logic, task = cam.logic, "mnist"
    monkeypatch.setattr(logic.board, "patience", 0.05)
    cam.select(task, "eco")
    x = cam.prepare(pictures(1, 3)[0])
    buffer, pixels, answer = logic.frames[task, cam.profile]
    pixels[:] = x.reshape(-1)
    buffer.flush()
    with pytest.raises(TransferError, match="no word has moved"):         # the command at the end, which asks for the answer, stays away
        logic._once(buffer[:-1], answer)
    assert logic.status()["receiving"]
    logic.reset()
    with pytest.raises(TransferError, match="longer than its buffer"):    # an answer that does not fit
        logic._once(buffer, answer[:2])
    logic.reset()                                                         # the tables survive a reset
    assert (logic.run(task, cam.profile, x)[0] == run(cam.nets[task], cam.profile, x[None])[0]).all()
    assert logic.errors == 0 and logic.board.counters()["errors"] == 0    # no violation of the bus protocol in all of these tests


def test_a_damaged_transfer_is_repeated(cam):
    x = cam.select("fashion", "fast").prepare(pictures(1, 6)[0])
    want = run(cam.nets["fashion"], cam.profile, x[None])[0]
    before = cam.logic.errors
    cam.logic.board.set("bad_read", 5)                                    # a pixel arrives with an error of the memory: the sums would be wrong
    assert (cam.logic.run("fashion", cam.profile, x)[0] == want).all()
    assert cam.logic.errors == before + 1 and "sending" in cam.logic.trouble


def test_modes_and_tasks_mixed_in_one_transfer(cam):
    """The change of the mode costs no clock: sorted by mode or shuffled, the same pictures need the same number of clocks, to the last one."""
    every = [(t, m) for t in cam.nets for m in cam.modes[t]]
    jobs = [(t, m, p) for p, (t, m) in zip(pictures(48, 7), every * 6)]
    answers, shuffled = cam.mixed(jobs), cam.logic.clocks
    for (task, mode, p), a in zip(jobs, answers):
        x = cam.select(task, mode).prepare(p)
        assert a.mode == mode and a.index == run(cam.nets[task], cam.profile, x[None])[0].argmax()
    cam.mixed(sorted(jobs, key=lambda j: every.index(j[:2])))
    assert cam.logic.clocks == shuffled


def test_more_pictures_than_one_transfer_takes(cam):
    x = np.stack([cam.select("mnist", "eco").prepare(p) for p in pictures(150, 10)])
    assert (cam.logic.run_batch("mnist", cam.profile, x) == run(cam.nets["mnist"], cam.profile, x)).all()
    assert cam.logic.run_batch("mnist", cam.profile, x[:0]).shape[0] == 0


def test_memory_is_used_again(cam):
    """PYNQ 2.7 never takes contiguous memory back, so a camera that runs for hours must not ask for any."""
    cam.select("mnist", "eco").many(pictures(15, 8))
    before = cam.logic.board.buffers
    for _ in range(20):
        cam.many(pictures(15, 8)), cam(pictures(1, 8)[0])
    assert cam.logic.board.buffers == before


@pytest.mark.parametrize("wrong", [lambda x: x / 255.0, lambda x: x.astype(int) * 2, lambda x: x[None], lambda x: x[:0], lambda x: np.repeat(x, 5, 2), lambda x: "cat.jpg", lambda x: None])
def test_things_that_are_no_pictures(cam, wrong):
    with pytest.raises((TypeError, ValueError), match="a picture"):
        cam(wrong(pictures(1)[0]))


def test_other_forms_of_the_same_picture(cam):
    x = cam.select("mnist", "fast") and pictures(1, 9)[0]
    want = cam(x).probabilities
    rgba = np.concatenate([np.repeat(x, 3, 2), np.zeros_like(x)], 2)      # grey as R = G = B, and a transparency that does not count
    for same in (x[..., 0], x.astype(int), x[..., 0].tolist(), rgba):
        assert np.abs(cam(same).probabilities - want).max() < 0.05
    big = np.zeros((4200, 8400, 1), np.uint8) + 200                       # beyond 4,096 lines the 32-bit sums of ps/frame.h would overflow
    assert (cam.prepare(big) == 200).all()


def test_unknown_names(cam):
    for wrong in (dict(task="svhn"), dict(mode="turbo")):
        with pytest.raises(ValueError, match="only"):
            cam.select(**wrong)
    assert cam.task in cam.modes and cam.mode in cam.modes[cam.task]


class Film:
    """A source of 640 x 480 frames."""
    label = "?"

    def __init__(self):
        self.rng = np.random.default_rng(4)

    def read(self):
        time.sleep(0.01)
        return self.rng.integers(0, 256, (480, 640, 3), np.uint8)


def test_camera_and_page(cam):
    import camera

    loop = camera.Loop(cam, Film(), "mnist", "auto")
    server = camera.serve(loop, 0, "127.0.0.1")
    thread = threading.Thread(target=loop.run)
    thread.start()
    address = f"http://127.0.0.1:{server.server_address[1]}"
    ask = lambda path, **k: urllib.request.urlopen(urllib.request.Request(address + path, **k), timeout=10).read()
    try:
        while not loop.state:
            time.sleep(0.05)
        assert b"Smart camera" in ask("/")
        assert json.loads(ask("/state"))["mode"] == "auto"
        with urllib.request.urlopen(address + "/frame?after=0", timeout=10) as r:      # picture, small picture and answer, all of the same frame
            body, first, state = r.read(), int(r.headers["X-First"]), json.loads(r.headers["X-State"])
        assert body[:2] == body[first:first + 2] == b"\xff\xd8" and state["frames"] > 0
        with urllib.request.urlopen(f"{address}/frame?after={state['frames']}", timeout=10) as r:
            assert json.loads(r.headers["X-State"])["frames"] > state["frames"]
        with urllib.request.urlopen(address + "/stream", timeout=10) as r:
            assert r.readline() == b"--frame\r\n" and r.readline() == b"Content-Type: image/jpeg\r\n"
        ask("/set?task=fashion&mode=eco", method="POST")
        ask("/set?task=nonsense&mode=nonsense", method="POST")            # changes nothing
        time.sleep(0.5)
        s = json.loads(ask("/state"))
        assert (s["task"], s["mode"], s["profile"]) == ("fashion", "eco", "w25_r16") and s["frames"] > 1
    finally:
        loop.newest.ended = True
        thread.join(20)
        server.shutdown()


def test_squares():
    from camera import squares

    places = squares(np.zeros((480, 640, 3)), 5, 3)
    assert len(places) == 15 and all(x + s <= 640 and y + s <= 480 for x, y, s in places)
    assert {x for x, _, _ in places} >= {0} and max(x + s for x, _, s in places) == 640
