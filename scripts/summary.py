"""The report of a smoke test, of the demonstrations, of the synthetic data or of a lesson with own classes as a table in Markdown, for the page of a run on GitHub.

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


def known(r):
    yield f"### Networks with known answers: {sum(q['numbers'] for q in r['rows']):,} numbers, {sum(q['different'] for q in r['rows'])} wrong"
    yield ""
    yield "| | test | version | what | pictures | numbers | wrong |\n|---|---|---|---|---:|---:|---:|"
    for q in r["rows"]:
        yield line("❌" if q["different"] else "✅", q["test"], q["version"], q["what"], f"{q['pictures']:,}", f"{q['numbers']:,}", q["different"])
    if r.get("planted"):
        yield ""
        yield "| error planted in the reference | " + " | ".join(r["planted"]["rows"][0]["found"]) + " | accuracy |\n|---|" + "---|" * len(r["planted"]["rows"][0]["found"]) + "---|"
        for q in r["planted"]["rows"]:
            yield line(q["error"], *("found" if n else "–" for n in q["found"].values()), f"{100 * q['accuracy']:.2f} %, without the error {100 * r['planted']['accuracy']:.2f} %")


def observed(r):
    s, c = r["standard"], r["contrast"]
    yield f"### Computed shapes: the best possible observer is right in {100 * s['best']['best, 32 pixels']['accuracy']:.1f} % of {s['pictures']:,} pictures"
    yield ""
    yield "| mode | right, counted | right, by the truth | confidence | 75 % right at | behind the best |\n|---|---:|---:|---:|---:|---:|"
    for m, v in s["modes"].items():
        yield line(m, f"{100 * v['counted']:.1f} %", f"{100 * v['true']:.1f} %", f"{100 * v['confidence']:.1f} %", f"{c[m]['threshold']:.1f} dB", f"{c[m]['behind']:.1f} dB")


def mine(r):
    best = r["layers"] if r.get("kept") == "layers" else r["classifier"]
    yield f"### Your network: {', '.join(r['names'])}. The accurate mode is right in {100 * best['accurate']:.0f} % of the pictures that were not in its lesson"
    yield ""
    yield "| class | photos |\n|---|---:|"
    for n, c in zip(r["names"], r["pictures"]):
        yield line(n, c)
    yield ""
    yield "| mode | right, the classifier has learned |" + (" right, all layers have learned |" if "layers" in r else "") + "\n|---|---:|" + ("---:|" if "layers" in r else "")
    for m, v in r["classifier"].items():
        yield line(m, f"{100 * v:.0f} %", *([f"{100 * r['layers'][m]:.0f} %"] if "layers" in r else []))
    if r.get("kept") == "classifier":
        yield ""
        yield "The classifier alone is better here, so that is the network in the file. All layers need more pictures than these."
    if "confusion" in r:
        yield ""
        yield "| what it is | " + " | ".join(f"taken for {n}" for n in r["names"]) + " |\n|---|" + "---:|" * len(r["names"])
        for n, row in zip(r["names"], r["confusion"]):
            yield line(n, *row)
    yield ""
    yield "The file `mine.npz` is an artifact of this run and lies in your fork as `weights/mine.npz`. On the board: `python3 pynq/camera.py --network weights/mine.npz`"


def main():
    for file in sys.argv[1:]:
        if not Path(file).exists():
            print(f"no report {file}")
            continue
        r = json.loads(Path(file).read_text())
        print("\n".join((mine if "classifier" in r else smoke if "steps" in r else known if "planted" in r else observed if "standard" in r else demos)(r)) + "\n")


if __name__ == "__main__":
    main()
