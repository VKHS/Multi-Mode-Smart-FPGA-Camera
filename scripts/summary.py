"""The report of a smoke test, of the demonstrations or of the synthetic data as a table in Markdown, for the page of a run on GitHub.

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


def main():
    for file in sys.argv[1:]:
        if not Path(file).exists():
            print(f"no report {file}")
            continue
        r = json.loads(Path(file).read_text())
        print("\n".join((smoke if "steps" in r else known if "planted" in r else observed if "standard" in r else demos)(r)) + "\n")


if __name__ == "__main__":
    main()
