"""The report of a smoke test or of the demonstrations as a table in Markdown, for the page of a run on GitHub.

    python scripts/summary.py build/smoke.json >> "$GITHUB_STEP_SUMMARY"
"""
import json
import sys
from pathlib import Path

SIGN = dict(ok="✅", failed="❌", skipped="➖")


def line(*cells):
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def smoke(r):
    system = r.get("system", {})
    yield f"### Smoke test, {r['how']}: " + ", ".join(f"{k} {v}" for k, v in system.items())
    yield ""
    yield "| | step | what it says |\n|---|---|---|"
    for s in r["steps"]:
        yield line(SIGN.get(s["result"], "…"), s["title"], s["text"] + (f" → {s['hint']}" if s.get("hint") else ""))


def demos(r):
    n = r["how"]["witness"]
    yield f"### Demonstrations, {r['how']['how']}" + (", every transfer through the Verilog" if n == 1 else f", every {n}th transfer also through the Verilog" if n else "")
    yield ""
    yield "| | demonstration | result | marks |\n|---|---|---|---|"
    for name, d in r.items():
        if name != "how":
            yield line(SIGN[d["result"]], name, d["text"], "<br>".join(f"{m['what']}: {m['value']:.2f}, needed {m['limit']:.2f}" for m in d.get("marks", [])))


def main():
    for file in sys.argv[1:]:
        if not Path(file).exists():
            print(f"no report {file}")
            continue
        r = json.loads(Path(file).read_text())
        print("\n".join(smoke(r) if "steps" in r else demos(r)) + "\n")


if __name__ == "__main__":
    main()
