"""The compiler: tables, commands, places in the feature memory."""
import random
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest
from camnet.clocks import Engine, frame_clocks, serial_clocks
from camnet.nets import MODES, TASKS, Profile, profiles
from camnet.program import CONSTANT_ROWS, DW_ROWS, FEATURE_WORDS, PW_ROWS, RUN, Program, choose_guests, pw_rows
from vectors import random_network


def random_networks(tasks):
    return [random_network(t, seed=1, names=sorted(set(MODES[t].values()))) for t in tasks]


def random_networks_of_all_profiles():
    return [random_network(t, seed=1) for t in ("mnist", "fashion", "cifar10")]


def test_three_networks_share_the_chip():
    nets = random_networks(("mnist", "fashion", "cifar10"))
    p = Program(nets, {t: list(dict.fromkeys(MODES[t].values())) for t in ("mnist", "fashion", "cifar10")})
    assert p.rows["pw"] == PW_ROWS                                     # the weight memory is full to the last row
    assert p.rows["dw"] <= DW_ROWS and p.rows["pp"] <= CONSTANT_ROWS and p.rows["dp"] <= CONSTANT_ROWS
    assert len(p.profiles) == 12
    guests = [k for k in p.profiles if p.extra_clocks(*k)]
    assert len(guests) <= 3 and all(p.extra_clocks(*k) < 0.05 * frame_clocks(Profile(k[0], int(k[1][1:].split("_")[0]) / 100, int(k[1].split("_r")[1])))[0] for k in guests)


def test_guests_are_the_fewest_and_cheapest():
    """Against all choices, one by one. More than a dozen profiles would take too long that way; the 36 of three networks are placed at once."""
    random.seed(1)
    for _ in range(300):
        kinds = [(pw := random.randint(10, 300), random.randint(1, pw)) for _ in range(4)]
        sizes = [(*random.choice(kinds), Fraction(random.randint(1, 6), random.randint(1, 4))) for _ in range(random.randint(1, 9))]
        fits = lambda g: all(sum(s[t] for i, s in enumerate(sizes) if i not in g) + max([sizes[i][t] for i in g], default=0) <= CONSTANT_ROWS for t in (0, 1))
        choices = [(k, sum(sizes[i][2] for i in g), g) for k in range(len(sizes) + 1) for g in combinations(range(len(sizes)), k) if fits(g)]
        assert choose_guests(sizes) == min(choices)[2]
    assert len(Program(random_networks_of_all_profiles()).profiles) == 8 + 8 + 12


def test_rows_hold_every_weight():
    w = np.random.default_rng(0).integers(-7, 8, (40, 24), np.int8)
    for bits in (8, 4):
        rows, per = pw_rows(w, bits)
        assert rows.shape == (3 * per, 128)
        for o in range(40):
            for i in range(24):
                g, b = i // 8, rows[o // 16 * per + (i // 8 if bits == 8 else i // 16), 16 * (i % 8) + o % 16]
                v = int(np.int8(b)) if bits == 8 else ((int(b) >> 4 * (g % 2) & 15) + 8) % 16 - 8
                assert v == w[o, i]


@pytest.mark.parametrize("task,width,size", [(t, p.width, p.size) for t in ("mnist", "cifar10", "tinyimagenet") for p in profiles(t)[:4]] + [("cifar10", 0.75, 48), ("tinyimagenet", 1.0, 80), ("tinyimagenet", 0.75, 96)])
def test_no_map_is_overwritten_before_its_last_use(task, width, size):
    """Replays the order of reads and writes on the granularity of rows."""
    name = f"w{round(100 * width)}_r{size}"
    runs = Program([random_network(task, seed=1, names=[name], sizes=(size,))], {task: [name]}).profiles[task, name][0]
    owner = np.full(FEATURE_WORDS, -1)                                  # which map's word stands at an address: map number * 2^20 + word
    mark = lambda m, n: (m << 20) + np.arange(n)
    owner[runs[0].inb:runs[0].inb + runs[0].stride * runs[0].hi] = mark(0, runs[0].stride * runs[0].hi)
    for k, r in enumerate(runs):
        words = mark(k if not r.pool else len([q for q in runs if not q.pool]), r.stride * r.hi)
        per = 0 if r.pool else r.out_words // r.ho
        for y in range(r.ho):
            c = 2 * y if r.s2 else y
            for row in range(max(0, c - 1), min(r.hi, c + 2)) if r.dw else (c,):
                at = slice(r.inb + row * r.stride, r.inb + (row + 1) * r.stride)
                assert (owner[at] == words[row * r.stride:(row + 1) * r.stride]).all(), (r.name, y, row)
            if per:
                owner[r.outb + y * per:r.outb + (y + 1) * per] = mark(k + 1, r.out_words)[y * per:(y + 1) * per]
                # the windows of this row are still being read while its first results are written
                for row in range(max(0, c - 1), min(r.hi, c + 2)):
                    at = slice(r.inb + row * r.stride, r.inb + (row + 1) * r.stride)
                    assert (owner[at] == words[row * r.stride:(row + 1) * r.stride]).all(), (r.name, y, row)


def test_too_large_is_refused():
    with pytest.raises(ValueError):
        Program([random_network("tinyimagenet", seed=1, names=["w100_r128"], sizes=(128,))])


def test_clock_model():
    assert frame_clocks(Profile("cifar10", 1.0, 32))[0] == 81449 and frame_clocks(Profile("mnist", 0.25, 16))[0] == 1678
    assert frame_clocks(Profile("cifar10", 0.75, 16), Engine(fused=False))[0] == 19654
    assert serial_clocks(Profile("cifar10", 0.25, 16)) == 499027


def test_commands_are_four_words_per_layer():
    net = random_network("mnist", seed=1, names=["w25_r16"])
    p = Program([net])
    t = p.tail("mnist", "w25_r16")
    assert len(t) == 4 * (len(net.profiles["w25_r16"].layers()) + 1) + 1 and all(int(v) & 15 == RUN for v in t[:-1:4]) and int(t[-1]) == 5
    assert TASKS["mnist"]["classes"] == 10
