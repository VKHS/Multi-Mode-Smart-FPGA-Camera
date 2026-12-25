"""Every link, heading and picture that the documents and the notebooks mention exists, and the generated tables are those of the files in results/."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted([*ROOT.glob("*.md"), *ROOT.glob("[!b]*/*.md"), *ROOT.glob("results/*/*.md")])
NOTEBOOKS = sorted(ROOT.glob("pynq/notebooks/*.ipynb"))


def prose(path):
    """The text of a document or of the text cells of a notebook, without code."""
    text = path.read_text()
    if path.suffix == ".ipynb":
        text = "\n\n".join("".join(c["source"]) for c in json.loads(text)["cells"] if c["cell_type"] == "markdown")
    return re.sub(r"```.*?```", "", text, flags=re.S)


def anchors(path):
    """The names that GitHub gives to headings."""
    out = set()
    for h in re.findall(r"^#+ +(.+)$", prose(path), re.M):
        h = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", h).strip().lower()
        out.add(re.sub(r"[^\w\- ]", "", h).replace(" ", "-"))
    return out


def test_links():
    bad = []
    for p in [*DOCS, *NOTEBOOKS]:
        text = prose(p)
        for link in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text):
            if re.match(r"https?:|mailto:", link):
                continue
            path, _, name = link.partition("#")
            target = (p.parent / path).resolve() if path else p
            if not target.exists():
                bad.append(f"{p.relative_to(ROOT)}: {link}")
            elif name and target.suffix == ".md" and name not in anchors(target):
                bad.append(f"{p.relative_to(ROOT)}: {link}, no such heading")
    assert not bad, "\n".join(bad)


def test_every_figure_is_described():
    """For those who cannot see it, and for the search engines."""
    without = [f"{p.relative_to(ROOT)}: {tag}" for p in DOCS for tag in re.findall(r"<img\b[^>]*>|!\[\]\([^)]*\)", prose(p)) if not re.search(r'alt="[^"]+"', tag)]
    assert not without, "\n".join(without)


def test_every_figure_is_used():
    text = "".join(p.read_text() for p in DOCS)
    assert not [f.name for f in (ROOT / "figures").glob("*/*.*") if f.suffix in (".png", ".jpg", ".gif") and f.name not in text]


def test_references():
    listed = set(map(int, re.findall(r"^(\d+)\. ", (ROOT / "docs" / "references.md").read_text(), re.M)))
    used = {int(n) for p in DOCS for n in re.findall(r"\[\[(\d+)\]\]", p.read_text())}
    assert used <= listed, used - listed


def test_tables_are_current():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "tables.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_dataset_pages_are_current():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "pages.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
