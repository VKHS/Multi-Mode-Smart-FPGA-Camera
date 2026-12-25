"""The tags of the datasets: python -m pytest -m mnist tests, and in the same way fashion, cifar10, tinyimagenet.

No download is needed: ten test pictures of each of the first three sets come with the smoke test, and their numbers say which lines of
results/<dataset>/predictions.csv belong to them. The complete test sets are the task of reproduce.py.
"""
import csv
import hashlib
import json
import shutil

import numpy as np
import pytest
from conftest import ROOT

from camnet import data
from camnet.engine import Engine
from camnet.integers import WEIGHTS, Network, run
from camnet.nets import MODES
from camnet.program import Program
from camnet.streaming import CLOCKS, cpp, files, verilog

TAGS = {"mnist": "mnist", "fashion": "fashion-mnist", "cifar10": "cifar-10", "tinyimagenet": "tiny-imagenet"}
every = pytest.mark.parametrize("task", [pytest.param(t, marks=getattr(pytest.mark, t)) for t in TAGS])
stored = pytest.mark.parametrize("task", [pytest.param(t, marks=getattr(pytest.mark, t)) for t in ("mnist", "fashion", "cifar10")])


def answers(task):
    with (ROOT / "results" / TAGS[task] / "predictions.csv").open() as f:
        return list(csv.DictReader(f))


def summary(task):
    return json.loads((ROOT / "results" / TAGS[task] / "summary.json").read_text())


@pytest.fixture(scope="module")
def pictures():
    return np.load(ROOT / "pynq" / "smoke.npz")


@stored
def test_processor_gives_the_published_answers(task, pictures):
    net, lines = Network.load(task), answers(task)
    for mode, name in MODES[task].items():
        x = data.resize(pictures[f"{task}/pictures"], net.profiles[name].size)
        for sums in (run(net, name, x), Engine(net)(name, x)):
            assert [int(lines[i][mode]) for i in pictures[f"{task}/numbers"]] == sums.argmax(1).tolist()


@stored
@pytest.mark.parametrize("language", [pytest.param("Verilog", marks=pytest.mark.skipif(not shutil.which("verilator"), reason="needs Verilator")), "HLS C++"])
def test_logic_gives_the_published_answers(task, pictures, language):
    import rtl
    from hls import compile_hls

    net, lines = Network.load(task), answers(task)
    exe = rtl.compile_core() if language == "Verilog" else compile_hls("smart")
    for mode, name in MODES[task].items():
        x, prog = data.resize(pictures[f"{task}/pictures"], net.profiles[name].size), Program([net], {task: [name]})
        got, _ = rtl.run(np.concatenate([prog.tables, prog.batch(task, name, x)]), 1, exe)
        sums = got[0][:-1].reshape(len(x), -1).view(np.int32)[:, :10]
        assert (sums == run(net, name, x)).all()
        assert [int(lines[i][mode]) for i in pictures[f"{task}/numbers"]] == sums.argmax(1).tolist()


@stored
def test_chain_gives_the_published_answers(task, pictures):
    import rtl
    from hls import compile_hls
    net, lines, x = Network.load(f"{task}_stream"), answers(task), pictures[f"{task}/pictures"]
    (name, _), = net.profiles.items()
    got, _ = rtl.run(Program([net]).batch(task, name, x), 1, compile_hls("stream", "native", net, CLOCKS[task], f"stream_{task}"))
    sums = got[0][:-1].reshape(len(x), -1).view(np.int32)[:, :10]
    assert (sums == run(net, name, x)).all()
    assert [int(lines[i]["stream"]) for i in pictures[f"{task}/numbers"]] == sums.argmax(1).tolist()


@stored
def test_generated_circuits_are_current(task):
    net, (v, h) = Network.load(f"{task}_stream"), files(task)
    assert v.read_text() == verilog(net, CLOCKS[task])[0] and h.read_text() == cpp(net, CLOCKS[task])


@every
def test_published_files_fit_together(task):
    s, lines, folder = summary(task), answers(task), ROOT / "results" / TAGS[task]
    assert s["test_pictures_sha256"] == data.TEST_DIGEST[task] and len(lines) == s["pictures"] == 10000
    for name, digest in s["weights"].items():
        assert hashlib.sha256((WEIGHTS / name).read_bytes()).hexdigest() == digest
    label = np.array([int(r["label"]) for r in lines])
    for mode, m in [*s["modes"].items(), ("auto", s["auto"])]:
        answer = np.array([int(r[mode]) for r in lines])
        assert (answer == label).sum() == m["right"]
        with (folder / "classes.csv").open() as f:
            for r in csv.DictReader(f):
                k = int(r["class"])
                assert (int(r["pictures"]), int(r[f"{mode}_right"]), int(r[f"{mode}_answered"])) == ((label == k).sum(), ((label == k) & (answer == k)).sum(), (answer == k).sum())
    with (folder / "implementations.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows and all(int(r["different"]) == 0 for r in rows)
    for r in rows:                                                        # the right answers of every run are those of the first pictures in the list
        n = int(r["pictures"])
        assert int(r["right"]) == sum(q[r["mode"]] == q["label"] for q in lines[:n]), r


@every
def test_first_picture_layer_by_layer(task):
    """layers.csv describes the map of every layer for the first test picture: here for the files' own claims about sizes and products."""
    net = Network.load(task)
    with (ROOT / "results" / TAGS[task] / "layers.csv").open() as f:
        rows = list(csv.DictReader(f))
    for mode, name in MODES[task].items():
        mine = [r for r in rows if r["mode"] == mode]
        ls = net.profiles[name].layers()
        assert [(int(r["input_side"]), int(r["input_channels"]), int(r["output_side"]), int(r["output_channels"]), int(r["products"])) for r in mine] == [(l.size, l.inputs, l.out_size, l.outputs, sum(l.macs)) for l in ls]


@pytest.fixture
def ten_digits(monkeypatch, tmp_path, pictures):
    """The tool with the ten stored digits in the place of the test set, and an empty folder in the place of the repository."""
    import reproduce

    d = data.Dataset("mnist", None, None, pictures["mnist/pictures"], np.arange(10), data.CLASSES["mnist"])
    monkeypatch.setattr(reproduce.data, "load", lambda *_: d)
    monkeypatch.setattr(reproduce, "ROOT", tmp_path)
    case = reproduce.Case("mnist", workers=1)
    return reproduce, case, reproduce.Notebook(case, "hls", "hls")


def test_one_check_sum_for_all_implementations(ten_digits):
    """A complete run also gives the SHA-256 of all its sums. NumPy counts with 64 bits, C++ and the logic with 32: the check sum has to be the same."""
    reproduce, case, note = ten_digits
    for mode in ("eco", "stream"):
        note.add("PS", "Python, NumPy", mode, case.numpy(mode))
        note.add("PL", "as the logic writes them", mode, case.expected(mode).astype(np.int32))
    assert len({r["sums_sha256"] for r in note.rows}) == 2
    assert reproduce.collect(case, [note.path.parent], True) == 0


def test_reproduction_notices_one_wrong_sum(ten_digits, capsys):
    """Right sums pass, a single wrong one does not."""
    reproduce, case, note = ten_digits
    case.complete = False
    reproduce.hls_designs(case, note, ["eco", "stream"], type("A", (), dict(amd=False)))
    assert reproduce.collect(case, [note.path.parent], False) == 0
    right = case.expected("eco").copy()
    right[3, 7] += 1
    note.add("PL", "a wrong one", "eco", right)
    assert reproduce.collect(case, [note.path.parent], False) == 1
    assert "NOT reproduced" in capsys.readouterr().out


def test_a_busy_server_is_asked_again(tmp_path, monkeypatch):
    """GitHub's file server answers 503 now and then. That must not end an hour of work; an address that does not exist has to end it at once."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    asked = []

    class Server(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            code = 404 if self.path == "/none" else 503 if len(asked) < 3 else 200
            self.send_response(code)
            self.end_headers()
            self.wfile.write(b"the file" if code == 200 else b"busy")

        def log_message(self, *a):
            pass

    monkeypatch.setattr(data, "DATA", tmp_path)
    monkeypatch.setenv("no_proxy", "*")
    server = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        address = f"http://127.0.0.1:{server.server_port}"
        assert data._get([f"{address}/file"], waits=(0, 0, 0, 0)).read() == b"the file" and len(asked) == 3
        asked.clear()
        with pytest.raises(RuntimeError, match="404"):
            data._get([f"{address}/none"], waits=(0, 0, 0, 0))
        assert asked == ["/none"]
    finally:
        server.shutdown()


def test_shares_of_several_machines_become_one_row():
    from reproduce import joined

    def row(first, n, clocks=7):
        return dict(implementation="V", mode="eco", pictures=n, sums=10 * n, different=0, right=n // 2, clocks=clocks, **({"first": first} if first else {}))

    def pictures(*rows):
        return [r["pictures"] for r in joined(rows)]

    assert pictures(row(5000, 5000), row(0, 5000)) == [10000] and joined([row(0, 5000), row(5000, 5000)])[0]["sums"] == 100000
    assert pictures(row(0, 200), row(0, 5000), row(5000, 5000)) == [10000]                 # an older, shorter run does not disturb
    assert pictures(row(0, 10000), row(5000, 5000)) == [10000]                             # nor does a share of what is there already
    assert pictures(row(0, 4000), row(5000, 5000)) == [4000] and pictures(row(5000, 5000)) == []        # a gap: only what is in front of it
