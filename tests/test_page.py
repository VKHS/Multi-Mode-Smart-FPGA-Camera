"""The version for browsers: engine.wasm and camera.js under Node.js, against the reference and with a lesson that ends in the simulated chip."""
import shutil
import subprocess
import sys

import pytest

from camnet.integers import ROOT


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_browser_version_gives_the_same_numbers():
    r = subprocess.run([sys.executable, str(ROOT / "sim" / "test_web.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert r.stdout.count(" 0 wrong") == 2


def test_page_is_complete(tmp_path):
    """Everything that the page asks for is in the folder, and nothing comes from elsewhere."""
    import re

    sys.path.insert(0, str(ROOT / "web"))
    from build import build

    build(tmp_path / "site")
    there = {f.name for f in (tmp_path / "site").iterdir()}
    html, js, css = ((ROOT / "web" / n).read_text() for n in ("index.html", "page.js", "page.css"))
    asked = set(re.findall(r'(?:src|href)="([^"#:]+)"', html)) | set(re.findall(r'bytes\("([^"]+)"\)|fetch\("([^"]+)"\)', js)[0]) | set(re.findall(r"url\(([^)]+)\)", css)) | {"networks.json", "smoke.npz", "chip.npz", "engine.wasm"}
    assert asked - {""} <= there, asked - there
    assert not re.search(r'(?:src=|import .*from )"https?:', html + js), "a script from another server"
