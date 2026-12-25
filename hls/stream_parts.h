// One circuit per layer in C++ for Vitis HLS: the parts. stream_net.h, written by camnet/streaming.py, sets their sizes and weights and connects them.
//
//     pixels -> window 3 x 3 -> depthwise -> pointwise -> window 3 x 3 -> ... -> total -> classes
//
// Every part is a process of a dataflow region: all work at the same time on different lines of the picture, or on different pictures. A call of a part
// handles one picture. Beside the data runs a stream of flags, one per call: true, a picture follows; false, the end of a batch passes through.
#pragma once
#include "common.h"

// C simulation counts the iterations of every process. The longest one sets the pace of the chain.
#if !defined(__SYNTHESIS__)
struct Pace {
    long n = 0;
    ~Pace() {
        if (n > iterations) iterations = n;
        starts = 1;
    }
};
#define PROCESS Pace pace
#undef CLOCK
#define CLOCK(first) (tick++, pace.n++)
#else
#define PROCESS
#endif

template <int C, int B> struct Pixel  { u<B> c[C]; };                  // C channels of B bits
template <int C, int B> struct Window { u<B> p[9][C]; };               // position k = 3 row + column
template <int C> struct Totals { u<16> c[C]; };
typedef hls::stream<bool> flags;

// one of the three numbers that bring a sum back: offset, multiplier, shift - 17
struct Factor { int b, m, s; };

inline u<4> limited(int sum, const Factor &f) {                        // the same step as in the other designs, with fifteen as the largest value
#pragma HLS INLINE
    Scale k;
    k.b = f.b;
    k.m = f.m;
    k.shift = f.s;
    const int y = lane(sum, k);
    return y > 15 ? 15 : y;
}

// ------------------------------------------------------------------ the picture leaves the command stream; tables and layers of the other designs are skipped
template <int N, int IN>
void source(hls::stream<axis_t> &in, hls::stream<Pixel<IN, 8>> &out, flags &go) {
    bool more = true, picture = false;
SEARCH:
    while (more) {
        const uint64_t h = in.read().data;
        const int op = field(h, 0, 4), skip = op == 1 ? int(field(h, 32, 24)) : op == 3 ? 3 : 0;
    SKIP:
        for (int n = 0; n < skip; n++) {
#pragma HLS PIPELINE II=1
            in.read();
        }
        picture = op == 2;
        more = op != 2 && op != 5;
    }
    go.write(picture);
    if (!picture) return;
    PROCESS;
    uint64_t d = 0;
    Pixel<IN, 8> p;
#pragma HLS ARRAY_PARTITION variable=p.c complete
    int c = 0;
PIXELS:
    for (int n = 0; n < N * N * IN; n++) {                             // one byte per clock; IN = 3: red, green, blue
#pragma HLS PIPELINE II=1
        CLOCK(n == 0);
        if (n % 8 == 0) d = in.read().data;
        p.c[c] = field(d, 0, 8);
        d >>= 8;
        if (c == IN - 1) out.write(p);
        c = c == IN - 1 ? 0 : c + 1;
    }
}

// which value of the input a channel of the depthwise step reads. The first layer: the grey value, or the colours RGBRGBRG group after group
template <int IN> inline int source_of(int c) {
#pragma HLS INLINE
    return IN == 1 ? 0 : IN == 3 ? c % 8 % 3 : c;
}

// Windows with a border of zeros. The loop walks over (N + 1) x (N + 1) positions: in the first N rows and columns it takes a pixel, and from the second
// on it gives the window whose centre lies one row and one column back. Two lines are stored, nothing else. S: stride.
template <int N, int C, int B, int S>
void window(hls::stream<Pixel<C, B>> &in, flags &go_in, hls::stream<Window<C, B>> &out, flags &go) {
    PROCESS;
    const bool picture = go_in.read();
    go.write(picture);
    if (!picture) return;
    memory<Pixel<C, B>, N> line0, line1;                               // the two lines above
    Pixel<C, B> past[3][2];                                            // the two columns to the left
#pragma HLS AGGREGATE variable=line0
#pragma HLS AGGREGATE variable=line1
#pragma HLS BIND_STORAGE variable=line0 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=line1 type=ram_2p impl=lutram
#pragma HLS ARRAY_PARTITION variable=past complete dim=0
    Pixel<C, B> zero;
    for (int i = 0; i < C; i++) {
#pragma HLS UNROLL
        zero.c[i] = 0;
    }
    for (int i = 0; i < 6; i++) {
#pragma HLS UNROLL
        past[i / 2][i % 2] = zero;
    }
WALK:
    for (int r = 0; r <= N; r++)
        for (int c = 0; c <= N; c++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_FLATTEN
#pragma HLS DEPENDENCE variable=line0 inter false
#pragma HLS DEPENDENCE variable=line1 inter false
            CLOCK(r == 0 && c == 0);
            Pixel<C, B> now = zero, up1 = zero, up2 = zero;
            if (r < N && c < N) now = in.read();
            if (r > 0 && c < N) up1 = line1[c];
            if (r > 1 && c < N) up2 = line0[c];
            if (c < N) {
                line0[c] = up1;
                line1[c] = now;
            }
            const Pixel<C, B> column[3] = {up2, up1, now};
            Window<C, B> w;
            for (int i = 0; i < 3; i++) {
#pragma HLS UNROLL
                for (int k = 0; k < C; k++) {
#pragma HLS UNROLL
                    w.p[3 * i][k]     = c > 1 ? int(past[i][0].c[k]) : 0;
                    w.p[3 * i + 1][k] = c > 0 ? int(past[i][1].c[k]) : 0;
                    w.p[3 * i + 2][k] = column[i].c[k];
                }
                past[i][0] = past[i][1];
                past[i][1] = column[i];
            }
            if (r > 0 && c > 0 && (S == 1 || (r % 2 && c % 2))) out.write(w);
        }
}

// The same windows with P of the C channels at a time, for a depthwise step that takes C / P clocks per pixel anyway. The two columns to the left lie in a
// delay line of C / P places instead of registers for all channels, and only P channels have to be led to the multipliers. The first position of a row also
// finishes the last window of the row above, so the walk takes N + (N N + 1) C / P iterations. For stride 1: with stride 2 all windows come in every
// second row and wait in a queue, where they have to lie as a whole.
template <int N, int C, int P, int B>
void window_in_parts(hls::stream<Pixel<C, B>> &in, flags &go_in, hls::stream<Window<P, B>> &out, flags &go) {
    PROCESS;
    const bool picture = go_in.read();
    go.write(picture);
    if (!picture) return;
    const int F = C / P;
    memory<Pixel<C, B>, N> line0, line1;                               // the two lines above
    u<B> past[F][3][2][P];                                             // delay line: the two columns to the left, one part of the channels per place
    Pixel<C, B> now;
#pragma HLS AGGREGATE variable=line0
#pragma HLS AGGREGATE variable=line1
#pragma HLS BIND_STORAGE variable=line0 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=line1 type=ram_2p impl=lutram
#pragma HLS ARRAY_PARTITION variable=past complete dim=0
#pragma HLS ARRAY_PARTITION variable=now.c complete
    int r = 0, c = 0, f = 0;
WALK:
    for (int n = 0; n < N + (N * N + 1) * F; n++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=line0 inter false
#pragma HLS DEPENDENCE variable=line1 inter false
        CLOCK(n == 0);
        const bool inside = r < N, edge = c == 0, last = r == 0 || f == F - 1;      // row N lies below the picture: zeros
        if (inside && f == 0) now = in.read();
        const Pixel<C, B> up1 = line1[c], up2 = line0[c];
        if (inside && last) {
            line0[c] = up1;
            line1[c] = now;
        }
        Window<P, B> w;
        for (int k = 0; k < P; k++) {
#pragma HLS UNROLL
            const int q = f * P + k;
            const u<B> column[3] = {r > 1 ? int(up2.c[q]) : 0, int(up1.c[q]), inside ? int(now.c[q]) : 0};
            for (int i = 0; i < 3; i++) {
#pragma HLS UNROLL
                w.p[3 * i][k]     = c == 1 ? 0 : int(past[0][i][0][k]);
                w.p[3 * i + 1][k] = past[0][i][1][k];
                w.p[3 * i + 2][k] = edge ? 0 : int(column[i]);
                const u<B> middle = past[0][i][1][k];
                for (int j = 0; j < F - 1; j++) {
#pragma HLS UNROLL
                    past[j][i][0][k] = past[j + 1][i][0][k];
                    past[j][i][1][k] = past[j + 1][i][1][k];
                }
                past[F - 1][i][0][k] = middle;
                past[F - 1][i][1][k] = column[i];
            }
        }
        if (r > 1 || (r == 1 && !edge)) out.write(w);
        f = last ? 0 : f + 1;
        if (last) {
            c = c == N - 1 ? 0 : c + 1;
            if (c == 0) r++;
        }
    }
}

// Depthwise: P of C channels per clock, nine products each. IN: channels in a window; PARTS: the windows come in parts of P channels
template <int PIXELS, int C, int P, int IN, int B, bool PARTS = false>
void depthwise(hls::stream<Window<IN, B>> &in, flags &go_in, hls::stream<Pixel<C, 4>> &out, flags &go, const s<4> w[C][9], const Factor k[C]) {
    PROCESS;
#pragma HLS ARRAY_PARTITION variable=w complete dim=2
#pragma HLS ARRAY_PARTITION variable=w cyclic factor=P dim=1
#pragma HLS ARRAY_PARTITION variable=k cyclic factor=P dim=1
    const bool picture = go_in.read();
    go.write(picture);
    if (!picture) return;
    Window<IN, B> x;
#pragma HLS ARRAY_PARTITION variable=x.p complete dim=0
    Pixel<C, 4> y;
#pragma HLS ARRAY_PARTITION variable=y.c complete
DEPTH:
    for (int n = 0; n < PIXELS; n++)
        for (int f = 0; f < C / P; f++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_FLATTEN
            CLOCK(n == 0 && f == 0);
            if (PARTS || f == 0) x = in.read();
            for (int q = 0; q < P; q++) {
#pragma HLS UNROLL
                const int c = f * P + q;
                s<16> sum = 0;
                for (int i = 0; i < 9; i++) {
#pragma HLS UNROLL
                    const s<12> m = TIMES(w[c][i], x.p[i][PARTS ? q : source_of<IN>(c)]);
#pragma HLS BIND_OP variable=m op=mul impl=fabric
                    sum = int(sum) + int(m);
                }
                y.c[c] = limited(sum, k[c]);
            }
            if (f == C / P - 1) out.write(y);
        }
}

// Pointwise: P outputs and I inputs per clock, so CO / P times CI / I clocks per pixel
template <int PIXELS, int CI, int CO, int P, int I>
void pointwise(hls::stream<Pixel<CI, 4>> &in, flags &go_in, hls::stream<Pixel<CO, 4>> &out, flags &go, const s<4> w[CO][CI], const Factor k[CO]) {
    PROCESS;
#pragma HLS ARRAY_PARTITION variable=w cyclic factor=I dim=2
#pragma HLS ARRAY_PARTITION variable=w cyclic factor=P dim=1
#pragma HLS ARRAY_PARTITION variable=k cyclic factor=P dim=1
    const bool picture = go_in.read();
    go.write(picture);
    if (!picture) return;
    Pixel<CI, 4> x;
#pragma HLS ARRAY_PARTITION variable=x.c complete
    Pixel<CO, 4> y;
#pragma HLS ARRAY_PARTITION variable=y.c complete
    s<16> total[P];
#pragma HLS ARRAY_PARTITION variable=total complete
POINT:
    for (int n = 0; n < PIXELS; n++)
        for (int f = 0; f < CO / P; f++)
            for (int g = 0; g < CI / I; g++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_FLATTEN
                CLOCK(n == 0 && f == 0 && g == 0);
                if (f == 0 && g == 0) x = in.read();
                for (int q = 0; q < P; q++) {
#pragma HLS UNROLL
                    const int o = f * P + q;
                    int sum = g == 0 ? 0 : int(total[q]);
                    for (int i = 0; i < I; i++) {
#pragma HLS UNROLL
                        const s<8> m = TIMES(w[o][g * I + i], x.c[g * I + i]);
#pragma HLS BIND_OP variable=m op=mul impl=fabric
                        sum += int(m);
                    }
                    total[q] = sum;
                    if (g == CI / I - 1) y.c[o] = limited(sum, k[o]);
                }
                if (f == CO / P - 1 && g == CI / I - 1) out.write(y);
            }
}

// The sum of every channel over all pixels
template <int PIXELS, int C>
void total(hls::stream<Pixel<C, 4>> &in, flags &go_in, hls::stream<Totals<C>> &out, flags &go) {
    PROCESS;
    const bool picture = go_in.read();
    go.write(picture);
    if (!picture) return;
    Totals<C> t;
#pragma HLS ARRAY_PARTITION variable=t.c complete
TOTAL:
    for (int n = 0; n < PIXELS; n++) {
#pragma HLS PIPELINE II=1
        CLOCK(n == 0);
        const Pixel<C, 4> x = in.read();
        for (int c = 0; c < C; c++) {
#pragma HLS UNROLL
            t.c[c] = int(x.c[c]) + (n == 0 ? 0 : int(t.c[c]));
        }
    }
    out.write(t);
}

// One product per clock: sixteen sums, as from the other designs, places without a class at the bottom of the range. The end of a batch asks for the status.
template <int C, int K>
void classes(hls::stream<Totals<C>> &in, flags &go_in, hls::stream<axis_t> &out, const s<8> w[K][C], const int b[K]) {
    PROCESS;
    static int best = 0;
    if (!go_in.read()) {
        out.write(axis(uint64_t(best) << 32, true));                   // no clock counter in C++: the field is zero
        return;
    }
    const Totals<C> x = in.read();
#pragma HLS ARRAY_PARTITION variable=x.c complete
    s<32> sum = 0, top = 0;
    uint64_t pair = 0;
CLASSES:
    for (int k = 0; k < 16; k++)
        for (int c = 0; c < C; c++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_FLATTEN
            CLOCK(k == 0 && c == 0);
            const s<8> weight = k < K ? int(w[k < K ? k : 0][c]) : 0;
            const s<24> m = TIMES(weight, x.c[c]);
            sum = int(m) + (c == 0 ? 0 : int(sum));
            if (c == C - 1) {
                const s<32> v = int64_t(sum) + (k < K ? b[k < K ? k : 0] : -(1 << 30));
                if (k == 0 || v > top) {
                    top = v;
                    best = k;
                }
                pair = pair >> 32 | uint64_t(uint32_t(int(v))) << 32;
                if (k % 2) out.write(axis(pair, false));
            }
        }
}
