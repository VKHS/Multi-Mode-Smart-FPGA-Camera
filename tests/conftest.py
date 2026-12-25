import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sim"), str(ROOT / "pynq")]


def pytest_configure(config):
    config.addinivalue_line("markers", "smoke: does the smoke test pass, and does it name the part that is broken? python -m pytest -m smoke tests")
    config.addinivalue_line("markers", "demo: the films and the demonstrations in short versions. python -m pytest -m demo tests")
    config.addinivalue_line("markers", "synthetic: computed pictures and networks with known answers, no download needed. python -m pytest -m synthetic tests")
    for tag in ("mnist", "fashion", "cifar10", "tinyimagenet"):
        config.addinivalue_line("markers", f"{tag}: the published answers of this dataset, in every language. python -m pytest -m {tag} tests")
