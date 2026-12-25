// What the three accelerators share: the command of a layer, the constants of a channel, and the step from a sum back to eight bits.
#pragma once
#include "types.h"

struct Scale { s<25> b; u<17> m; u<4> shift; };                        // offset, multiplier, shift - 17

inline Scale unfold(u<48> w) {
#pragma HLS INLINE
    Scale k;
    k.b = signed_field(w, 0, 25);
    k.m = field(w, 25, 17);
    k.shift = field(w, 42, 4);
    return k;
}

// clamp(((a + b) m) >> s, 0, 255): one DSP slice and a shifter
inline u<8> lane(s<25> a, const Scale &k) {
#pragma HLS INLINE
    const s<25> d = a + k.b;
    const s<43> p = TIMES(d, k.m);
    const s<43> q = int64_t(p) >> (17 + int(k.shift));
    return q < 0 ? 0 : q > 255 ? 255 : int(q);
}

// The RUN command (camnet/program.py): sizes in groups of 8 inputs, groups of 16 outputs, pairs of pixels
struct Layer {
    bool dw, s2, bcast, pool, w4, odd, dwonly, half;
    int gi, go, steps, ho, wp, hi, inb, outb, stride, first, pwb, pws, dwb, ppb, dpb;
};

inline Layer decode(uint64_t h, uint64_t a, uint64_t b, uint64_t c) {
#pragma HLS INLINE
    Layer l;
    l.dw = field(h, 4, 1);      l.s2 = field(h, 5, 1);    l.bcast = field(h, 6, 1);    l.pool = field(h, 7, 1);
    l.w4 = field(h, 8, 1);      l.odd = field(h, 9, 1);   l.dwonly = field(h, 10, 1);  l.half = field(h, 11, 1);
    l.gi = field(h, 12, 5) + 1; l.go = field(h, 17, 4) + 1;
    l.steps = field(h, 21, 8) + 1;   l.ho = field(h, 29, 8) + 1;   l.wp = field(h, 37, 8);     l.hi = field(h, 45, 8);
    l.inb = field(a, 0, 16);         l.outb = field(a, 16, 16);    l.stride = field(a, 32, 16);  l.first = field(a, 48, 16);
    l.pwb = field(b, 0, 16);         l.pws = field(b, 16, 16);     l.dwb = field(b, 32, 16);
    l.ppb = field(c, 0, 16);         l.dpb = field(c, 16, 16);
    return l;
}
