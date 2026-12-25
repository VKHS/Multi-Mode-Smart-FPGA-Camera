"""The films and the demonstrations, short versions. Without downloaded datasets they use the thirty pictures of the smoke test, as on a fresh board."""
import json
import shutil
import sys

import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "demo"))
import play as demos
import scenes
from camnet import data

pytestmark = pytest.mark.demo


@pytest.fixture(params=["smoke pictures", "datasets"])
def pictures(request, monkeypatch, tmp_path):
    """The two places from which the films take their objects."""
    if request.param == "smoke pictures":
        monkeypatch.setattr(scenes.data, "DATA", tmp_path)
    elif not all((data.DATA / f"{t}.npz").exists() or (data.DATA / f"{t}_test.npz").exists() for t in ("mnist", "fashion", "cifar10")):
        pytest.skip("the datasets are not here")
    return request.param


@pytest.mark.parametrize("name", list(scenes.SCENES))
def test_films(name, pictures):
    if name == "slides":
        if pictures == "smoke pictures":
            with pytest.raises(RuntimeError, match="setup_board.py tinyimagenet"):
                scenes.scene(name, 3)
            return
        if not (data.DATA / "tinyimagenet.npz").exists():
            pytest.skip("Tiny ImageNet is not here")
    s, again = scenes.scene(name, 4), scenes.scene(name, 4)
    assert s.frames == 4 * s.per_item
    seen = set()
    for k in range(s.frames):
        t = s.truth(k)
        seen.add(t["label"])
        if t["box"]:
            x, y, q = t["box"]
            assert 0 <= x and x + q <= scenes.W and 0 <= y and y + q <= scenes.H
    assert seen - {None} == set(s.y.tolist())                              # every object has its moment
    f = s.picture(5)
    assert f.shape == (scenes.H, scenes.W, 3) and f.dtype == np.uint8
    assert (f == again.picture(5)).all() and (f != s.picture(6)).any()


def test_unknown_film():
    with pytest.raises(ValueError, match="digits, belt, search, dusk, slides"):
        scenes.scene("nonsense")


def test_demonstrations_on_the_processor(pictures, capsys):
    assert demos.main(["--processor", "--items", "10", "digits", "belt", "search", "cameras"]) == 0
    assert demos.main(["--processor", "--items", "20", "dusk"]) == 0
    assert "met their marks" in capsys.readouterr().out


def test_a_camera_that_sees_nothing_right_is_noticed(monkeypatch, capsys):
    """The marks mean something: with the picture upside down no demonstration may pass."""
    right = scenes.Digits.picture
    monkeypatch.setattr(scenes.Digits, "picture", lambda self, k: right(self, k)[::-1].copy())
    assert demos.main(["--processor", "--items", "10", "digits"]) == 1
    assert "mark not met: frames with the right digit" in capsys.readouterr().out


@pytest.mark.skipif(not shutil.which("verilator"), reason="needs Verilator")
def test_demonstrations_on_the_chip(monkeypatch):
    """Every transfer of two films goes through the Verilog, and a wrong sum of the processor would be noticed."""
    monkeypatch.setenv("SMARTCAM_SIMULATE", "1")
    assert demos.main(["--simulate", "--witness", "1", "--items", "4", "digits", "cameras"]) == 0
    report = json.loads((ROOT / "build" / "demo" / "demo.json").read_text())
    assert report["cameras"]["values"]["clocks"] == report["cameras"]["values"]["alone"] > 0
    stage = demos.Stage("simulate", 2)
    logic = stage.camera("mnist").logic
    x = np.zeros((16, 16, 1), np.uint8)
    logic.run("mnist", "w25_r16", x)
    monkeypatch.setattr(logic.processor, "run", lambda *a: (np.zeros(10, np.int32), 0))
    with pytest.raises(AssertionError, match="disagrees"):
        logic.run("mnist", "w25_r16", x), logic.run("mnist", "w25_r16", x)


def test_films_are_written(monkeypatch, tmp_path):
    monkeypatch.setattr(demos, "OUT", ROOT / "build" / "demo" / "test")
    assert demos.main(["--processor", "--items", "4", "--films", "digits"]) == 0
    files = {f.suffix for f in demos.OUT.iterdir()}
    shutil.rmtree(demos.OUT)
    assert ".png" in files and files & {".mp4", ".gif"} and ".json" in files
