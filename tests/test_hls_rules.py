"""What no C++ compiler says about the files in hls/, because it skips pragmas, and what Vitis HLS says only in its report, after minutes: a misspelt
pragma, a loop that cannot be flattened, a division in a pipeline. This test reads the files as text, as the tool does, with __SYNTHESIS__ defined.

The other half of the rules needs numbers: how often a loop uses the port of a memory in one iteration. The checked C simulation counts it (hls/types.h).
"""
import re

import pytest
from conftest import ROOT

FILES = ["common.h", "types.h", "serial_cam.cpp", "smart_cam.cpp", "stream_parts.h", "stream_net.h", "nets/fashion.h", "nets/cifar10.h"]
NUMBER, WORD = r"(\d+|[A-Z]\w*)", r"[A-Za-z_][\w.]*"
PRAGMAS = {                                                                     # name: the options that it needs, the options that it may have
    "PIPELINE": ({"II": NUMBER}, {}),
    "UNROLL": ({}, {"factor": NUMBER}),
    "LOOP_FLATTEN": ({}, {}),
    "INLINE": ({}, {}),
    "DATAFLOW": ({}, {}),
    "AGGREGATE": ({"variable": WORD}, {}),
    "STREAM": ({"variable": WORD, "depth": NUMBER}, {}),
    "INTERFACE": ({"port": WORD}, {}),
    "ARRAY_PARTITION": ({"variable": WORD}, {"dim": NUMBER, "factor": NUMBER}),
    "BIND_OP": ({"variable": WORD, "op": "mul", "impl": "dsp|fabric"}, {}),
    "BIND_STORAGE": ({"variable": WORD, "type": "ram_2p|ram_s2p|ram_t2p", "impl": "bram|lutram"}, {}),
    "DEPENDENCE": ({"variable": WORD}, {"distance": NUMBER}),
}
FLAGS = {"INTERFACE": {"axis", "ap_ctrl_none"}, "ARRAY_PARTITION": {"complete", "cyclic"}, "DEPENDENCE": {"inter", "false", "true"}}
BANNED = r"\b(new|delete|malloc|free|goto|virtual|float|double|std::vector|recursion)\b"


def source(name):
    """The text as the tool sees it: no comments, only the branches for synthesis. The heads of templates are left out, they hold no statement."""
    text = re.sub(r"//[^\n]*", "", (ROOT / "hls" / name).read_text())
    out, on = [], [True]
    for line in text.splitlines():
        if m := re.match(r"\s*#\s*(ifdef|ifndef|if|else|endif)\b(.*)", line):
            word, rest = m[1], m[2]
            if word == "endif":
                on.pop()
            elif word == "else":
                on[-1] = not on[-1]
            else:
                rest = rest.strip() if word == "if" else f"{'!' if word == 'ifndef' else ''}defined({rest.strip()})"
                rest = re.sub(r"defined\((\w+)\)", lambda k: str(k[1] == "__SYNTHESIS__"), rest)
                on.append(eval(rest.replace("||", " or ").replace("&&", " and ").replace("!", " not ")))
        elif all(on) and (not line.lstrip().startswith("#") or "#pragma HLS" in line):
            out.append(line)
    return re.sub(r"\btemplate\s*<[^<>]*>", "", "\n".join(out))


def closing(text, at):
    """Position behind the bracket that closes the one at this place."""
    depth = 0
    for i in range(at, len(text)):
        depth += text[i] in "({[" or -(text[i] in ")}]")
        if depth == 0:
            return i + 1
    raise AssertionError("a bracket stays open")


def parse(text, at=0):
    """Statements up to the end of the block: (kind, head, inside), kind: pragma, loop, if, block, function, text."""
    out = []
    while True:
        at = re.compile(r"\s*").match(text, at).end()
        if at >= len(text) or text[at] == "}":
            return out, at + 1
        node, at = statement(text, at)
        out.append(node)


def statement(text, at):
    at = re.compile(r"\s*([A-Z_]+:(?!:)\s*)?").match(text, at).end()
    here = text[at:]
    if here.startswith("#pragma"):
        end = text.find("\n", at)
        end = len(text) if end < 0 else end
        return ("pragma", text[at:end], []), end
    if m := re.match(r"(for|while|if)\s*\(", here):
        end = closing(text, at + m.end() - 1)
        inside, after = statement(text, end)
        nodes = [inside]
        if m[1] == "if" and (e := re.compile(r"\s*else\b").match(text, after)):
            other, after = statement(text, e.end())
            nodes.append(other)
        return ("if" if m[1] == "if" else "loop", text[at:end], nodes), after
    if here.startswith("{"):
        nodes, after = parse(text, at + 1)
        return ("block", "", nodes), after
    if m := re.match(r"(namespace\s*\w*|[^;={}]*\)(\s*const)?)\s*\{", here):
        nodes, after = parse(text, at + m.end())
        return ("function", m[0][:-1], nodes), after
    i = at
    while text[i] != ";":
        i = closing(text, i) if text[i] in "({[" else i + 1
    return ("text", text[at:i + 1], []), i + 1


def walk(nodes, above=()):
    for n in nodes:
        yield n, above
        yield from walk(n[2], (*above, n))


def inside(loop):
    """The statements in the body of a loop."""
    body = loop[2][0]
    return body[2] if body[0] == "block" else [body]


def pragma_in(loop, name):
    return any(n[0] == "pragma" and n[1].split()[2] == name for n in inside(loop))


def fixed(loop):
    """Is the bound a number that the tool knows? Names of constants and template arguments are written in capitals."""
    m = re.match(r"for\s*\(int (\w+)[^;]*;(.*?);", loop[1], re.S)
    return bool(m) and set(re.findall(r"\b[a-z_]\w*", m[2])) == {m[1]}


def complaints(text):
    tree, _ = parse(text)
    working = [m[1] for n, _ in walk(tree) if n[0] == "function" and any(k[0] == "loop" for k, _ in walk(n[2])) and (m := re.search(r"(\w+)\([^()]*(\([^()]*\)[^()]*)*\)\s*(const)?\s*$", n[1]))]
    for node, above in walk(tree):
        kind, head, _ = node
        loops = [a for a in above if a[0] == "loop"]
        where = head.strip().split("\n")[0][:90]
        if kind == "text" and re.search(BANNED, head):
            yield f"no hardware for this: {where}"
        if kind == "pragma":
            _, hls, name, *words = head.split()
            needs, may = PRAGMAS.get(name, ({}, {}))
            options = dict(w.split("=") for w in words if "=" in w)
            allowed = {**needs, **may}
            if hls != "HLS" or name not in PRAGMAS or set(needs) - set(options) or any(k not in allowed or not re.fullmatch(allowed[k], v) for k, v in options.items()) \
                    or {w for w in words if "=" not in w} - FLAGS.get(name, set()):
                yield f"the tool would not understand: {where}"
            home = next((a for a in above if a[0] == "function" and "namespace" not in a[1]), None)
            for name in filter(None, (options.get("variable"), options.get("port"))):
                name = name.split(".")[0]
                near = [home[1]] + [n[1] for n, _ in walk(home[2]) if n[0] == "text"] if home else []
                if name != "return" and not any(re.search(rf"\b{name}\b", t) for t in near + [n[1] for n, _ in walk(tree) if n[0] == "text"]):
                    yield f"nothing has this name: {where}"
        if kind != "loop":
            continue
        pipelined = next((a for a in loops if pragma_in(a, "PIPELINE")), None)
        if pragma_in(node, "LOOP_FLATTEN"):
            nest = [node]
            while nest[-1] is not None and (outer := next((a for a in reversed(above) if a[0] == "loop" and inside(a) == [nest[-1]]), None)):
                nest.append(outer)
            if len(nest) == 1 or not all(fixed(n) for n in nest[:-1]):
                yield f"cannot be flattened, because an inner bound is not a constant: {where}"
        elif pragma_in(node, "PIPELINE") and loops and inside(loops[-1]) == [node]:
            yield f"loops around it, but no LOOP_FLATTEN: {where}"
        if pipelined and not fixed(node):
            yield f"a loop in a pipeline needs a constant bound: {where}"
        deepest = not any(n[0] == "loop" or any(re.search(rf"\b{f}\(", n[1]) for f in working) for n, _ in walk(node[2]))
        if deepest and not pragma_in(node, "PIPELINE") and not pragma_in(node, "UNROLL"):
            yield f"neither a pipeline nor unrolled: {where}"
        if pragma_in(node, "PIPELINE"):
            for n, _ in walk(node[2]):
                if n[0] != "pragma" and (m := re.search(r"[/%]\s*\(?[a-z]\w*", n[1])):
                    yield f"a divider in a pipeline, {m[0]}: {n[1].strip()[:90]}"


@pytest.mark.parametrize("name", FILES)
def test_rules(name):
    assert list(complaints(source(name))) == []


@pytest.mark.parametrize("name,old,new,complaint", [
    ("smart_cam.cpp", "PIPELINE II=1", "PIPLINE II=1", "would not understand"),
    ("smart_cam.cpp", "variable=pw complete dim=1", "variable=pq complete dim=1", "nothing has this name"),
    ("smart_cam.cpp", "variable=wait complete", "variable=wait compleat", "would not understand"),
    ("smart_cam.cpp", "for (int i = 0; i < 24; i++)", "for (int i = 0; i + need < 24; i++)", "constant bound"),
    ("serial_cam.cpp", "const int group = i / 8", "const int group = i / l.gi", "divider"),
    ("stream_parts.h", "g < CI / I;", "g < groups;", "cannot be flattened"),
    ("stream_parts.h", "#pragma HLS UNROLL", "", "neither a pipeline nor unrolled"),
    ("common.h", "k.shift = field(w, 42, 4);", "k.shift = *new int(4);", "no hardware"),
])
def test_the_rules_notice(name, old, new, complaint):
    text = source(name)
    assert old in text
    assert any(complaint in c for c in complaints(text.replace(old, new, 1)))
