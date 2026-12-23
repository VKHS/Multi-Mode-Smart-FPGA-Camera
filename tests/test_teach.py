"""Classes of one's own: from a folder of pictures to the simulated chip (camnet/teach.py, docs/17-your-classes.md)."""
import json
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from camnet import teach
from camnet.integers import ROOT, Network, run
from camnet.nets import MODES

sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "pynq")]


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    from test_web import lesson

    folder = tmp_path_factory.mktemp("photos")
    shots, y, names = lesson(np.random.default_rng(5), each=16)
    for i, (x, k) in enumerate(zip(shots, y)):
        (folder / names[k]).mkdir(exist_ok=True)
        Image.fromarray(x[:, :, :3]).save(folder / names[k] / f"{i:03d}.png")
    return folder


@pytest.fixture(scope="module")
def mine(photos):
    subprocess.run([sys.executable, "-m", "camnet.teach", str(photos), str(photos / "mine.npz")], cwd=ROOT, check=True, capture_output=True)
    return photos / "mine.npz"


def test_from_a_folder_to_the_simulated_chip(photos, mine, monkeypatch):
    from smartcam import SmartCamera, open_board

    net = Network.load(mine)
    names, files = teach.folder(photos)
    assert net.about["names"] == names == ["ball", "box", "striped cloth"] and set(net.about["modes"]) == set(MODES["tinyimagenet"])
    assert net.accuracy["exam"]["accurate"] > 0.8
    monkeypatch.setenv("SMARTCAM_SIMULATE", "1")
    cam, right = SmartCamera(open_board(), nets={"mine": net}), 0
    for k, f in files[::4]:
        x = teach.photo(f)
        a = cam.select(mode="accurate")(x)
        right += a.name == names[k]
        assert (cam.logic.run("mine", cam.profile, cam.prepare(x))[0] == run(net, cam.profile, cam.prepare(x)[None])[0]).all()
    assert right >= 0.8 * len(files[::4]) and cam.adaptive(teach.photo(files[0][1])).name in names


def test_camera_takes_the_file(mine):
    r = subprocess.run([sys.executable, str(ROOT / "pynq" / "camera.py"), "--network", str(mine), "--source", "demo:slides", "--frames", "2", "--port", "0", "--processor"], capture_output=True, text=True)
    assert r.returncode == 0 and any(n in r.stdout for n in ("ball", "box", "striped cloth")), r.stdout + r.stderr


def test_layers_are_those_of_the_teacher(mine):
    net, base = Network.load(mine), Network.load("tinyimagenet")
    assert all((a == b).all() for a, b in zip(net.pw + net.dw, base.pw + base.dw))
    assert all((a == b).all() for p in net.own for x, y in zip(net.own[p], base.own[p]) for a, b in zip(x, y))


def test_folder_says_what_is_missing(tmp_path):
    with pytest.raises(ValueError, match="no folder"):
        teach.folder(tmp_path / "nothing")
    (tmp_path / "one").mkdir()
    with pytest.raises(ValueError, match="at least two"):
        teach.folder(tmp_path)
    (tmp_path / "two").mkdir()
    with pytest.raises(ValueError, match="one: 0, two: 0"):
        teach.folder(tmp_path)


@pytest.mark.parametrize("change", [dict(names=["ball"]), dict(net="XL"), dict(modes={"fast": "w10_r10"}), dict(task="mnist")])
def test_a_file_that_does_not_fit_is_refused(mine, tmp_path, change):
    z = dict(np.load(mine))
    m = json.loads(bytes(z["meta"]))
    m["task"] = change.pop("task", m["task"])
    m["about"].update(change)
    z["meta"] = np.frombuffer(json.dumps(m).encode(), np.uint8)
    np.savez(tmp_path / "wrong.npz", **z)
    with pytest.raises(ValueError):
        Network.load(tmp_path / "wrong.npz")
