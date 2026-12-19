"""Every link, heading and picture that the documents mention exists, and the generated tables are those of the files in results/."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted([*ROOT.glob("*.md"), *ROOT.glob("[!b]*/*.md")])


def anchors(path):
    """The names that GitHub gives to headings."""
    out = set()
    for h in re.findall(r"^#+ +(.+)$", re.sub(r"```.*?```", "", path.read_text(), flags=re.S), re.M):
        h = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", h).strip().lower()
        out.add(re.sub(r"[^\w\- ]", "", h).replace(" ", "-"))
    return out


def test_links():
    bad = []
    for p in DOCS:
        text = re.sub(r"```.*?```", "", p.read_text(), flags=re.S)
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


def test_every_figure_is_used():
    text = "".join(p.read_text() for p in DOCS)
    assert not [f.name for f in (ROOT / "figures").glob("*/*.png") if f.name not in text]


def test_references():
    listed = set(map(int, re.findall(r"^(\d+)\. ", (ROOT / "docs" / "references.md").read_text(), re.M)))
    used = {int(n) for p in DOCS for n in re.findall(r"\[\[(\d+)\]\]", p.read_text())}
    assert used <= listed, used - listed


def test_tables_are_current():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "tables.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
