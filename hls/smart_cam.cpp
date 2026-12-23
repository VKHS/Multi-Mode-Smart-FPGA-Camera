// The multi-mode engine in C++ for Vitis HLS.
//
// One call handles the commands up to and including END. The memories are static arrays, so the tables stay loaded from call to call. Every loop that
// matters is a pipeline that starts one iteration per clock:
//
//     DEPTH   one kernel row of two windows, eight channels        48 products    3 iterations per group of channels
//     POINT   eight inputs, sixteen outputs, two pixels           256 products    1 iteration per group of inputs and group of outputs
//
// rtl/cam_core.v runs both at the same time on neighbouring pairs of pixels. Here they follow each other: two loops that share one memory cannot overlap
// in HLS without a second copy of the map.
#include "smart_cam.h"

#if !defined(__SYNTHESIS__)
long iterations;
#define CLOCK iterations++
#else
#define CLOCK
#endif

namespace {

struct Word { u<8> x[2][8]; };                                         // two neighbouring pixels, eight channels
struct Scale { s<25> b; u<17> m; u<4> shift; };                        // offset, multiplier, shift - 17
struct Layer {
    bool dw, s2, bcast, pool, w4, odd, dwonly, half;
    int gi, go, steps, ho, wp, hi, inb, outb, stride, first, pwb, pws, dwb, ppb, dpb;
};

Word  feature[8192];
s<8>  pw[2048][8][16];
s<8>  dw[1024][24];
u<48> pc[512][8], dc[512][8];
Word  ring[32];                                                        // one pair of pixels between the two convolutions

Scale unfold(u<48> w) {
#pragma HLS INLINE
    Scale k;
    k.b = signed_field(w, 0, 25);
    k.m = field(w, 25, 17);
    k.shift = field(w, 42, 4);
    return k;
}

// clamp(((a + b) m) >> s, 0, 255): one DSP slice and a shifter
u<8> lane(s<25> a, const Scale &k) {
#pragma HLS INLINE
    const s<25> d = a + k.b;
    const s<43> p = int64_t(d) * int64_t(k.m);
    const s<43> q = int64_t(p) >> (17 + int(k.shift));
    return q < 0 ? 0 : q > 255 ? 255 : int(q);
}

// N products for two pixels that share their weights, in N DSP slices. The sum of x0 w runs into the field of the sum of x1 w; the latter, computed
// once more modulo 8 in look-up tables, tells by how much.
template <int N>
void chain(const s<8> w[N], const u<8> x0[N], const u<8> x1[N], s<19> &s0, s<19> &s1) {
#pragma HLS INLINE
    s<48> p = 0;
    unsigned c = 0;
    for (int i = 0; i < N; i++) {
#pragma HLS UNROLL
        const s<25> a = int64_t(x1[i]) << 16 | int64_t(x0[i]);
        const s<33> m = int64_t(a) * int64_t(w[i]);
#pragma HLS BIND_OP variable=m op=mul impl=dsp
        p = int64_t(p) + int64_t(m);
        c += (unsigned(int(x1[i])) & 7) * (unsigned(int(w[i])) & 7);
    }
    const int hi = int(int64_t(p) >> 16);
    const int k = signed_field(unsigned(hi) - c, 0, 3);
    s0 = k * 65536 + int(int64_t(p) & 0xFFFF);
    s1 = hi - k;
}

// ------------------------------------------------------------------ tables and pictures
void load(hls::stream<axis_t> &in, int memory, int row, int words) {
    int beat = 0;
    const int beats = memory == 0 ? 16 : memory == 1 ? 3 : 6;
LOAD:
    for (int n = 0; n < words; n++) {
#pragma HLS PIPELINE II=1
        CLOCK;
        const uint64_t d = in.read().data;
        for (int i = 0; i < 8; i++) {
#pragma HLS UNROLL
            const int v = signed_field(d, 8 * i, 8);
            if (memory == 0) pw[row][beat / 2][8 * (beat % 2) + i] = v;
            if (memory == 1) dw[row][8 * beat + i] = v;
        }
        // constants: eight values of 48 bits in six words; the parts are put together word by word
        static u<48> part[8];
#pragma HLS ARRAY_PARTITION variable=part complete
        if (memory >= 2) {
            for (int i = 0; i < 8; i++) {
#pragma HLS UNROLL
                const int byte = 8 * beat + i, k = byte / 6, at = 8 * (byte % 6);
                part[k] = (at == 0 ? 0 : uint64_t(part[k])) | uint64_t(field(d, 8 * i, 8)) << at;
            }
            if (beat == beats - 1)
                for (int k = 0; k < 8; k++) {
#pragma HLS UNROLL
                    if (memory == 2) pc[row][k] = part[k];
                    else dc[row][k] = part[k];
                }
        }
        if (++beat == beats) {
            beat = 0;
            row++;
        }
    }
}

void image(hls::stream<axis_t> &in, int format, int at, int pairs) {
    u<8> wait[24];                                                     // bytes that have arrived and not yet been used
#pragma HLS ARRAY_PARTITION variable=wait complete
    int have = 0;
    const int need = format == 1 ? 6 : format == 0 ? 2 : 16;
IMAGE:
    for (int n = 0; n < pairs;) {
#pragma HLS PIPELINE II=1
        CLOCK;
        if (have < need) {
            const uint64_t d = in.read().data;
            for (int i = 0; i < 8; i++) {
#pragma HLS UNROLL
                wait[have + i] = field(d, 8 * i, 8);
            }
            have += 8;
        }
        if (have >= need) {
            Word w;
            for (int p = 0; p < 2; p++)
                for (int c = 0; c < 8; c++) {
#pragma HLS UNROLL
                    w.x[p][c] = wait[format == 1 ? 3 * p + c % 3 : format == 0 ? p : 8 * p + c];
                }
            feature[at++] = w;
            for (int i = 0; i + need < 24; i++) {
#pragma HLS UNROLL
                wait[i] = wait[i + need];
            }
            have -= need;
            n++;
        }
    }
}

// ------------------------------------------------------------------ the two halves of a layer
// One step of the window: pair `step` of three rows arrives, and with stride 1 the windows around pair step - 1 are complete. Three older pixels of every
// group and row are kept in `past`, so every pixel is read once per output row.
void depth(const Layer &l, const int base[3], bool top, bool below, int step, int at, bool make) {
    static u<8> past[32][3][3][8];                                     // [group][row]: pixel 0 and 1 of the pair before, pixel 1 of the one before that
#pragma HLS ARRAY_PARTITION variable=past complete dim=3
#pragma HLS ARRAY_PARTITION variable=past complete dim=4
#pragma HLS ARRAY_PARTITION variable=past complete dim=2
    static s<20> a0[8], a1[8];
#pragma HLS ARRAY_PARTITION variable=a0 complete
#pragma HLS ARRAY_PARTITION variable=a1 complete
DEPTH:
    for (int i = 0; i < 3 * l.gi; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=past inter false
        CLOCK;
        const int g = i / 3, r = i % 3;
        const bool out = (r == 0 && top) || (r == 2 && below) || step >= l.wp;
        const Word f = feature[(base[r] + at + (l.bcast ? 0 : g)) & 8191];
        for (int c = 0; c < 8; c++) {
#pragma HLS UNROLL
            const u<8> f0 = out ? 0 : int(f.x[0][c]), f1 = out || (l.odd && step + 1 == l.wp) ? 0 : int(f.x[1][c]);
            const u<8> h0 = step == 0 ? 0 : int(past[g][r][0][c]), h1 = step == 0 ? 0 : int(past[g][r][1][c]), far = step <= 1 ? 0 : int(past[g][r][2][c]);
            const u<8> x0[3] = {far, h0, h1};
            const u<8> x1[3] = {l.s2 ? h1 : h0, l.s2 ? f0 : h1, l.s2 ? f1 : f0};
            const s<8> w[3] = {dw[l.dwb + i][c], dw[l.dwb + i][8 + c], dw[l.dwb + i][16 + c]};
            s<19> s0, s1;
            chain<3>(w, x0, x1, s0, s1);
            a0[c] = int(s0) + (r == 0 ? 0 : int(a0[c]));
            a1[c] = int(s1) + (r == 0 ? 0 : int(a1[c]));
            past[g][r][0][c] = f0;
            past[g][r][1][c] = f1;
            past[g][r][2][c] = h1;
            if (r == 2 && make) {
                const Scale k = unfold(dc[l.dpb + g][c]);
                ring[g].x[0][c] = lane(int(a0[c]), k);
                ring[g].x[1][c] = lane(int(a1[c]), k);
            }
        }
    }
}

// A pair of pixels as it is, for pointwise layers without a depthwise step and for the classifier. A map with an odd number of columns has a last pair
// with a single pixel. Its other half is whatever the memory holds, and it must not reach the sums of the classes.
void copy(const Layer &l, int at, bool single) {
COPY:
    for (int g = 0; g < l.gi; g++) {
#pragma HLS PIPELINE II=1
        CLOCK;
        Word f = feature[(at + g) & 8191];
        for (int c = 0; c < 8; c++) {
#pragma HLS UNROLL
            if (single) f.x[1][c] = 0;
        }
        ring[g] = f;
    }
}

void store(const Layer &l, int &to) {
STORE:
    for (int g = 0; g < l.gi; g++) {
#pragma HLS PIPELINE II=1
        CLOCK;
        feature[to++ & 8191] = ring[g];
    }
}

void point(const Layer &l, bool first, int &to, s<32> sum[2][16]) {
    Word late;
    bool full = false;
    int constant = l.ppb;
POINT:
    for (int o = 0; o < l.go; o++)
        for (int g = 0; g < l.gi; g++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_FLATTEN
            CLOCK;
            const int row = l.pwb + o * l.pws + (l.w4 ? g / 2 : g);
            for (int k = 0; k < 16; k++) {
#pragma HLS UNROLL
                s<8> w[8];
                u<8> x0[8], x1[8];
                for (int i = 0; i < 8; i++) {
#pragma HLS UNROLL
                    const int v = pw[row][i][k];
                    w[i] = !l.w4 ? v : signed_field(uint64_t(unsigned(v)), g % 2 ? 4 : 0, 4);
                    x0[i] = ring[g].x[0][i];
                    x1[i] = ring[g].x[1][i];
                }
                s<19> s0, s1;
                chain<8>(w, x0, x1, s0, s1);
                const bool fresh = l.pool ? first && g == 0 : g == 0;
                sum[0][k] = int(s0) + (fresh ? 0 : int(sum[0][k]));
                sum[1][k] = int(s1) + (fresh ? 0 : int(sum[1][k]));
            }
            if (full) {                                                // the second half of the result before leaves one clock later
                feature[to++ & 8191] = late;
                full = false;
            }
            if (g == l.gi - 1 && !l.pool) {
                Word now;
                for (int k = 0; k < 8; k++)
                    for (int p = 0; p < 2; p++) {
#pragma HLS UNROLL
                        now.x[p][k]  = lane(int(sum[p][k]), unfold(pc[constant][k]));
                        late.x[p][k] = lane(int(sum[p][8 + k]), unfold(pc[(constant + 1) & 511][k]));
                    }
                feature[to++ & 8191] = now;
                full = !(l.half && o == l.go - 1);
                constant += 2;
            }
        }
    if (full) feature[to++ & 8191] = late;
}

void layer(const Layer &l, hls::stream<axis_t> &out, int &best, s<32> &top) {
    static s<32> sum[2][16];
#pragma HLS ARRAY_PARTITION variable=sum complete dim=0
    int base[3] = {l.inb, l.inb, l.inb + l.stride};
#pragma HLS ARRAY_PARTITION variable=base complete
    int y0 = 0, to = l.outb;                                           // input row under the centre of the window; next word of the result
    bool first = true;
ROWS:
    for (int y = 0; y < l.ho; y++) {
        int at = 0;
    STEPS:
        for (int st = 0; st < l.steps; st++) {
            const bool make = !l.dw || (l.s2 ? st % 2 == 1 : st != 0);
            if (l.dw) depth(l, base, y == 0, y0 + 1 >= l.hi, st, at, make);
            else copy(l, base[1] + at, l.odd && st + 1 == l.wp);
            if (make && l.dwonly) store(l, to);
            if (make && !l.dwonly) point(l, first, to, sum);
            if (make) first = false;
            at += l.bcast ? 1 : l.gi;
        }
        const int move = l.dw && l.s2 ? 2 : 1;
        y0 += move;
        base[0] = move == 2 ? base[2] : base[1];
        base[1] = move == 2 ? base[2] + l.stride : base[2];
        base[2] += move * l.stride;
    }
    if (!l.pool) return;
    uint64_t pair = 0;
CLASSES:
    for (int k = 0; k < 16; k++) {
#pragma HLS PIPELINE II=1
        CLOCK;
        const s<32> v = int64_t(sum[0][k]) + int64_t(sum[1][k]) + signed_field(pc[l.ppb + k / 8][k % 8], 0, 32);
        if ((l.first == 0 && k == 0) || v > top) {
            top = v;
            best = l.first + k;
        }
        pair = pair >> 32 | uint64_t(uint32_t(int(v))) << 32;
        if (k % 2) out.write(axis(pair, false));
    }
}

void read_back(hls::stream<axis_t> &out, int at, int words) {
READ:
    for (int n = 0; n < 2 * words; n++) {
#pragma HLS PIPELINE II=1
        CLOCK;
        const Word w = feature[(at + n / 2) & 8191];
        uint64_t d = 0;
        for (int c = 0; c < 8; c++) {
#pragma HLS UNROLL
            d |= uint64_t(int(w.x[n % 2][c])) << 8 * c;
        }
        out.write(axis(d, false));
    }
}

}  // namespace

void smart_cam(hls::stream<axis_t> &in, hls::stream<axis_t> &out) {
#pragma HLS INTERFACE axis port=in
#pragma HLS INTERFACE axis port=out
#pragma HLS INTERFACE ap_ctrl_none port=return
#pragma HLS AGGREGATE variable=feature
#pragma HLS AGGREGATE variable=ring
#pragma HLS BIND_STORAGE variable=feature type=ram_s2p impl=bram
#pragma HLS ARRAY_PARTITION variable=pw complete dim=2
#pragma HLS ARRAY_PARTITION variable=pw complete dim=3
#pragma HLS ARRAY_PARTITION variable=dw complete dim=2
#pragma HLS ARRAY_PARTITION variable=pc complete dim=2
#pragma HLS ARRAY_PARTITION variable=dc complete dim=2
    int best = 0;
    s<32> top = 0;
COMMANDS:
    while (true) {
        const uint64_t h = in.read().data;
        const int op = field(h, 0, 4);
        if (op == 1) load(in, field(h, 4, 2), field(h, 16, 16), field(h, 32, 24));
        if (op == 2) image(in, field(h, 4, 2), field(h, 16, 16), field(h, 32, 16));
        if (op == 3) {
            const uint64_t a = in.read().data, b = in.read().data, c = in.read().data;
            Layer l;
            l.dw = field(h, 4, 1);      l.s2 = field(h, 5, 1);    l.bcast = field(h, 6, 1);    l.pool = field(h, 7, 1);
            l.w4 = field(h, 8, 1);      l.odd = field(h, 9, 1);   l.dwonly = field(h, 10, 1);  l.half = field(h, 11, 1);
            l.gi = field(h, 12, 5) + 1; l.go = field(h, 17, 4) + 1;
            l.steps = field(h, 21, 8) + 1;   l.ho = field(h, 29, 8) + 1;   l.wp = field(h, 37, 8);     l.hi = field(h, 45, 8);
            l.inb = field(a, 0, 16);         l.outb = field(a, 16, 16);    l.stride = field(a, 32, 16);  l.first = field(a, 48, 16);
            l.pwb = field(b, 0, 16);         l.pws = field(b, 16, 16);     l.dwb = field(b, 32, 16);
            l.ppb = field(c, 0, 16);         l.dpb = field(c, 16, 16);
            layer(l, out, best, top);
        }
        if (op == 4) read_back(out, field(h, 16, 16), field(h, 32, 16));
        if (op == 5) {
            out.write(axis(uint64_t(best) << 32, true));               // no clock counter in C++: the field is zero
            return;
        }
    }
}
