// The multi-mode engine in C++ for Vitis HLS.
//
// One call handles the commands up to and including END. The memories are static arrays, so the tables stay loaded from call to call. A layer runs row by
// row, and a row is two pipelines, one behind the other. Both start an iteration in every clock:
//
//     DEPTH   one kernel row of two windows, eight channels        48 products    3 iterations per pair of pixels and group of channels
//     POINT   eight inputs, sixteen outputs, two pixels           256 products    1 iteration per pair of pixels, group of outputs and group of inputs
//
// rtl/cam_core.v runs both at the same time on neighbouring pairs of pixels. Here they follow each other: two loops that share one memory cannot overlap
// in HLS without a second copy of the map. A whole row between them, and not a pair as in the Verilog, because every start of a pipeline costs its depth.
#include "common.h"
#include "smart_cam.h"

#if !defined(__SYNTHESIS__)
long iterations, starts, tick;
#endif

namespace {

struct Word  { u<8> x[2][8]; };                                        // two neighbouring pixels, eight channels
struct Past  { u<8> x[3][8]; };                                        // of the row so far: pixel 0 and 1 of the pair before, pixel 1 of the one before that
struct Eight { u<48> k[8]; };                                          // the constants of eight channels

memory<Word, 8192>     feature;
memory<uint64_t, 2048> pw[16];                                         // 128 weights per row: word 2 i + h has input i and the outputs 8 h ... 8 h + 7
memory<uint64_t, 1024> dw[3];                                          // 24 weights per row: word k has column k of a kernel row for eight channels
memory<Eight, 512>     pc, dc;
memory<Word, 512>      line;                                           // one row of the result between the two convolutions
memory<Past, 96>       past;                                           // for every group of channels and row of the kernel

// N products for two pixels that share their weights, in N DSP slices. The sum of x0 w runs into the field of the sum of x1 w; the latter, computed
// once more modulo 8 in look-up tables, tells by how much.
template <int N>
void chain(const s<8> w[N], const u<8> x0[N], const u<8> x1[N], s<19> &s0, s<19> &s1) {
#pragma HLS INLINE
    s<48> p = 0;
    int c = 0;
    for (int i = 0; i < N; i++) {
#pragma HLS UNROLL
        const s<25> a = int(x1[i]) << 16 | int(x0[i]);
        const s<33> m = TIMES(a, w[i]);
#pragma HLS BIND_OP variable=m op=mul impl=dsp
        p = int64_t(p) + int64_t(m);
        const u<3> a3 = int(x1[i]) & 7, w3 = int(w[i]) & 7;
        const u<6> m3 = TIMES(a3, w3);
#pragma HLS BIND_OP variable=m3 op=mul impl=fabric
        c += int(m3);
    }
    const int hi = int(int64_t(p) >> 16);
    const int k = signed_field(uint32_t(hi) - uint32_t(c), 0, 3);
    s0 = k * 65536 + int(int64_t(p) & 0xFFFF);
    s1 = hi - k;
}

// ------------------------------------------------------------------ tables and pictures
void load(hls::stream<axis_t> &in, int table, int row, int words) {
    static u<8> part[48];                                              // constants: eight values of 48 bits arrive in six words
#pragma HLS ARRAY_PARTITION variable=part complete
    const int beats = table == 0 ? 16 : table == 1 ? 3 : 6;
    int beat = 0;
LOAD:
    for (int n = 0; n < words; n++) {
#pragma HLS PIPELINE II=1
        CLOCK(n == 0);
        const uint64_t d = in.read().data;
        if (table == 0) pw[beat][row] = d;
        if (table == 1) dw[beat][row] = d;
        for (int b = 0; b < 48; b++) {
#pragma HLS UNROLL
            if (b / 8 == beat) part[b] = field(d, 8 * (b % 8), 8);
        }
        if (beat != beats - 1) beat++;
        else {
            Eight e;
            for (int k = 0; k < 8; k++) {
#pragma HLS UNROLL
                uint64_t v = 0;
                for (int b = 0; b < 6; b++) {
#pragma HLS UNROLL
                    v |= uint64_t(int(part[6 * k + b])) << 8 * b;
                }
                e.k[k] = v;
            }
            if (table == 2) pc[row] = e;
            if (table == 3) dc[row] = e;
            beat = 0;
            row++;
        }
    }
}

// Pixels: grey, two per memory word, each repeated over its eight channels; colour as RGBRGBRG; plain words
void image(hls::stream<axis_t> &in, int format, int at, int pairs) {
    u<8> wait[24];                                                     // bytes that have arrived and not yet been used
#pragma HLS ARRAY_PARTITION variable=wait complete
    int have = 0;
    const int need = format == 1 ? 6 : format == 0 ? 2 : 16;
IMAGE:
    for (int n = 0; n < pairs;) {
#pragma HLS PIPELINE II=1
        CLOCK(n == 0 && have == 0);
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
            for (int i = 0; i < 16; i++) {
#pragma HLS UNROLL
                w.x[i / 8][i % 8] = format == 1 ? wait[3 * (i / 8) + i % 8 % 3] : format == 0 ? wait[i / 8] : wait[i];
            }
            feature[at++] = w;
            for (int i = 0; i < 24; i++) {
#pragma HLS UNROLL
                const int two = i + 2 < 24 ? int(wait[i + 2]) : 0, six = i + 6 < 24 ? int(wait[i + 6]) : 0, all = i + 16 < 24 ? int(wait[i + 16]) : 0;
                wait[i] = format == 1 ? six : format == 0 ? two : all;
            }
            have -= need;
            n++;
        }
    }
}

// ------------------------------------------------------------------ the two halves of a layer, one row of the result each
// Step by step a pair of pixels of three rows arrives, and with stride 1 the windows around the pair before are complete. Three older pixels of every group
// and row are kept in `past`, so every pixel is read once per row of the result. An address of `past` comes back after three iterations at the earliest.
void depth(const Layer &l, const int base[3], bool top, bool below, int count) {
    static s<20> a0[8], a1[8];
#pragma HLS ARRAY_PARTITION variable=a0 complete
#pragma HLS ARRAY_PARTITION variable=a1 complete
    int step = 0, g = 0, r = 0, i = 0, at = 0, to = 0;                 // i = 3 g + r; at: pair and group in the map
DEPTH:
    for (int n = 0; n < count; n++) {                                  // steps x groups x three rows of the kernel
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=past inter distance=3 true
        CLOCK(n == 0);
        const bool out = (r == 0 && top) || (r == 2 && below) || step >= l.wp, half = l.odd && step + 1 == l.wp;
        const bool make = l.s2 ? step % 2 == 1 : step != 0;
        const Word f = feature[(base[r] + at) & 8191];
        const Past h = past[i];
        const Eight e = dc[(l.dpb + g) & 511];
        const uint64_t word[3] = {dw[0][(l.dwb + i) & 1023], dw[1][(l.dwb + i) & 1023], dw[2][(l.dwb + i) & 1023]};
        Past now;
        Word y;
        for (int c = 0; c < 8; c++) {
#pragma HLS UNROLL
            const u<8> f0 = out ? 0 : int(f.x[0][c]), f1 = out || half ? 0 : int(f.x[1][c]);
            const u<8> h0 = step == 0 ? 0 : int(h.x[0][c]), h1 = step == 0 ? 0 : int(h.x[1][c]), far = step <= 1 ? 0 : int(h.x[2][c]);
            const u<8> x0[3] = {far, h0, h1};
            const u<8> x1[3] = {l.s2 ? h1 : h0, l.s2 ? f0 : h1, l.s2 ? f1 : f0};
            const s<8> w[3] = {signed_field(word[0], 8 * c, 8), signed_field(word[1], 8 * c, 8), signed_field(word[2], 8 * c, 8)};
            s<19> s0, s1;
            chain<3>(w, x0, x1, s0, s1);
            a0[c] = int(s0) + (r == 0 ? 0 : int(a0[c]));
            a1[c] = int(s1) + (r == 0 ? 0 : int(a1[c]));
            now.x[0][c] = f0;
            now.x[1][c] = f1;
            now.x[2][c] = h1;
            const Scale k = unfold(e.k[c]);
            y.x[0][c] = lane(int(a0[c]), k);
            y.x[1][c] = lane(int(a1[c]), k);
        }
        past[i] = now;
        if (r == 2 && make) line[to++] = y;
        const bool last = g == l.gi - 1;
        if (r != 2) {
            r++;
            i++;
        } else {
            r = 0;
            if (!l.bcast || last) at++;
            i = last ? 0 : i + 1;
            g = last ? 0 : g + 1;
            step += last;
        }
    }
}

// A row as it is, for pointwise layers without a depthwise step and for the classifier. A map with an odd number of columns has a last pair with a single
// pixel. Its other half is whatever the memory holds, and it must not reach the sums of the classes.
void copy(const Layer &l, int from, int count) {
    int step = 0, g = 0;
COPY:
    for (int n = 0; n < count; n++) {
#pragma HLS PIPELINE II=1
        CLOCK(n == 0);
        Word f = feature[(from + n) & 8191];
        for (int c = 0; c < 8; c++) {
#pragma HLS UNROLL
            if (l.odd && step + 1 == l.wp) f.x[1][c] = 0;
        }
        line[n] = f;
        const bool last = g == l.gi - 1;
        g = last ? 0 : g + 1;
        step += last;
    }
}

void store(int &to, int count) {
STORE:
    for (int n = 0; n < count; n++) {
#pragma HLS PIPELINE II=1
        CLOCK(n == 0);
        const Word f = line[n];
        feature[to++ & 8191] = f;
    }
}

// Sixteen sums for two pixels are two words of the result, and the memory takes one per clock. So the second word leaves one iteration later, a group of
// outputs takes two iterations at least, and a row has one iteration more than products.
void point(const Layer &l, bool first, int turns, int count, int &to, s<32> sum[2][16]) {
    static s<32> held[2][8];                                           // the second word
#pragma HLS ARRAY_PARTITION variable=held complete dim=0
    const int results = 2 * l.go - l.half;                             // words per pair of pixels
    int from = 0, o = 0, g = 0, weights = l.pwb, word = 0;
    bool full = false;
POINT:
    for (int n = 0; n < count; n++) {                                  // pairs x groups of outputs x turns, and one
#pragma HLS PIPELINE II=1
        CLOCK(n == 0);
        const bool use = n != count - 1 && g < l.gi, end = use && g == l.gi - 1 && !l.pool, fresh = l.pool ? first && n == 0 : g == 0;
        const Word x = line[(from + g) & 511];
        const int row = (weights + (l.w4 ? g / 2 : g)) & 2047;
        uint64_t w64[16];
#pragma HLS ARRAY_PARTITION variable=w64 complete
        for (int b = 0; b < 16; b++) {
#pragma HLS UNROLL
            w64[b] = pw[b][row];
        }
        Word y;
        const Eight e = pc[(l.ppb + word) & 511];
        for (int k = 0; k < 16; k++) {
#pragma HLS UNROLL
            s<8> w[8];
            u<8> x0[8], x1[8];
            for (int i = 0; i < 8; i++) {
#pragma HLS UNROLL
                const uint64_t d = w64[2 * i + k / 8];
                const int lo = 8 * (k % 8);
                w[i] = !l.w4 ? signed_field(d, lo, 8) : g % 2 ? signed_field(d, lo + 4, 4) : signed_field(d, lo, 4);
                x0[i] = use ? int(x.x[0][i]) : 0;
                x1[i] = use ? int(x.x[1][i]) : 0;
            }
            s<19> s0, s1;
            chain<8>(w, x0, x1, s0, s1);
            if (use) {
                sum[0][k] = int(s0) + (fresh ? 0 : int(sum[0][k]));
                sum[1][k] = int(s1) + (fresh ? 0 : int(sum[1][k]));
            }
        }
        for (int i = 0; i < 16; i++) {                                 // sixteen requantisers for whichever word leaves now
#pragma HLS UNROLL
            const int p = i / 8, c = i % 8;
            y.x[p][c] = lane(full ? int(held[p][c]) : int(sum[p][c]), unfold(e.k[c]));
            if (end) held[p][c] = sum[p][8 + c];
        }
        if (full || end) {
            feature[to++ & 8191] = y;
            word = word == results - 1 ? 0 : word + 1;
        }
        full = end && !(l.half && o == l.go - 1);
        if (g != turns - 1) g++;
        else {
            g = 0;
            weights += l.pws;
            if (o != l.go - 1) o++;
            else {                                                     // the next pair of pixels
                o = 0;
                weights = l.pwb;
                from += l.gi;
            }
        }
    }
}

void layer(const Layer &l, hls::stream<axis_t> &out, int &best, s<32> &top) {
    static s<32> sum[2][16];
#pragma HLS ARRAY_PARTITION variable=sum complete dim=0
    int base[3] = {l.inb, l.inb, l.inb + l.stride};
#pragma HLS ARRAY_PARTITION variable=base complete
    const int pairs = !l.dw ? l.steps : l.s2 ? l.steps / 2 : l.steps - 1, words = pairs * l.gi;                         // of the result; words between the halves
    const int turns = l.gi == 1 && !l.pool ? 2 : l.gi;                 // iterations for a group of outputs
    const int front = l.dw ? 3 * l.steps * l.gi : words, back = pairs * l.go * turns + 1;
    int y0 = 0, to = l.outb;                                           // input row under the centre of the window; next word of the result
ROWS:
    for (int y = 0; y < l.ho; y++) {
        if (l.dw) depth(l, base, y == 0, y0 + 1 >= l.hi, front);
        else copy(l, base[1], front);
        if (l.dwonly) store(to, words);
        else point(l, y == 0, turns, back, to, sum);
        const bool two = l.dw && l.s2;
        y0 += two ? 2 : 1;
        base[0] = two ? base[2] : base[1];
        base[1] = two ? base[2] + l.stride : base[2];
        base[2] += two ? 2 * l.stride : l.stride;
    }
    if (!l.pool) return;
    uint64_t pair = 0;
CLASSES:
    for (int k = 0; k < 16; k++) {
#pragma HLS PIPELINE II=1
        CLOCK(k == 0);
        const Eight e = pc[(l.ppb + k / 8) & 511];
        const s<32> v = int64_t(sum[0][k]) + int64_t(sum[1][k]) + signed_field(e.k[k % 8], 0, 32);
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
        CLOCK(n == 0);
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

void smart_cam(hls::stream<axis_t> &s_axis, hls::stream<axis_t> &m_axis) {
#pragma HLS INTERFACE axis port=s_axis
#pragma HLS INTERFACE axis port=m_axis
#pragma HLS INTERFACE ap_ctrl_none port=return
#pragma HLS AGGREGATE variable=feature
#pragma HLS AGGREGATE variable=line
#pragma HLS AGGREGATE variable=past
#pragma HLS AGGREGATE variable=pc
#pragma HLS AGGREGATE variable=dc
#pragma HLS ARRAY_PARTITION variable=pw complete dim=1
#pragma HLS ARRAY_PARTITION variable=dw complete dim=1
#pragma HLS BIND_STORAGE variable=feature type=ram_s2p impl=bram
#pragma HLS BIND_STORAGE variable=pw type=ram_s2p impl=bram
#pragma HLS BIND_STORAGE variable=dw type=ram_s2p impl=bram
#pragma HLS BIND_STORAGE variable=pc type=ram_s2p impl=bram
#pragma HLS BIND_STORAGE variable=dc type=ram_s2p impl=bram
#pragma HLS BIND_STORAGE variable=line type=ram_s2p impl=bram
#pragma HLS BIND_STORAGE variable=past type=ram_s2p impl=lutram
    int best = 0;
    s<32> top = 0;
COMMANDS:
    while (true) {
        const uint64_t h = s_axis.read().data;
        const int op = field(h, 0, 4);
        if (op == 1) load(s_axis, field(h, 4, 2), field(h, 16, 16), field(h, 32, 24));
        if (op == 2) image(s_axis, field(h, 4, 2), field(h, 16, 16), field(h, 32, 16));
        if (op == 3) {
            const uint64_t a = s_axis.read().data, b = s_axis.read().data, c = s_axis.read().data;
            const Layer l = decode(h, a, b, c);
            layer(l, m_axis, best, top);
        }
        if (op == 4) read_back(m_axis, field(h, 16, 16), field(h, 32, 16));
        if (op == 5) {
            m_axis.write(axis(uint64_t(best) << 32, true));               // no clock counter in C++: the field is zero
            return;
        }
    }
}
