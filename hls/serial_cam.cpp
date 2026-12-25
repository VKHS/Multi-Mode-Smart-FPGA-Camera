// One multiplier in C++ for Vitis HLS: the loop nest of a processor, as a circuit. It reads the same tables and commands as the large engine.
//
//     for every output pixel:    DEPTH   for every input channel c:  t[c] = requantise(sum over 9 positions)       9 iterations per channel
//                                POINT   for every output o:         y[o] = requantise(sum over the channels)      1 iteration per channel
//
// Every pipelined loop starts one product per clock. A loop inside another one with a bound that is known only at run time would empty the pipeline each
// time it ends, so both steps are single loops, and their indices are counters. Layers are always depthwise + pointwise, or classes, as in rtl/cam_serial.v.
#include "common.h"
#include "serial_cam.h"

#if !defined(__SYNTHESIS__)
long iterations, starts, tick;
#endif

namespace {

// The tables lie in the memories as they arrive, in words of 64 bits: 16, 3, 6 and 6 words per row
memory<u<8>, 8192>           feature[16];                              // bank 8 p + c: pixel p of a pair, channel c
memory<uint64_t, 2048 * 16>  pw;
memory<uint64_t, 1024 * 3>   dw;
memory<uint64_t, 512 * 6, 2> pc, dc;                                   // a constant may lie in two words, so two reads per clock
memory<u<8>, 256>            t;                                        // the pixel between the two steps

// Constant number n of a table: 48 bits
u<48> constant(memory<uint64_t, 512 * 6, 2> &table, int row, int n) {
#pragma HLS INLINE
    const int bit = 48 * (n % 8), at = (row + n / 8) * 6 + bit / 64, by = bit % 64;
    const uint64_t lo = table[at], hi = by > 16 ? uint64_t(table[at + 1]) << (64 - by) : 0;
    return (lo >> by | hi) & 0xFFFFFFFFFFFFull;
}

void load(hls::stream<axis_t> &in, int table, int row, int words) {
    int at = row * (table == 0 ? 16 : table == 1 ? 3 : 6);
LOAD:
    for (int n = 0; n < words; n++, at++) {
#pragma HLS PIPELINE II=1
        CLOCK(n == 0);
        const uint64_t d = in.read().data;
        if (table == 0) pw[at] = d;
        if (table == 1) dw[at] = d;
        if (table == 2) pc[at] = d;
        if (table == 3) dc[at] = d;
    }
}

// Pixels: grey, two per memory word, each repeated over its eight channels; colour as RGBRGBRG; plain words
void image(hls::stream<axis_t> &in, int format, int at, int pairs) {
    uint64_t d = 0;
    int left = 0, k = 0;                                               // bytes of the word that still wait; byte of the pair
    u<8> six[6];
#pragma HLS ARRAY_PARTITION variable=six complete
    const int bytes = format == 1 ? 6 : format == 0 ? 2 : 16, count = pairs * bytes;
IMAGE:
    for (int n = 0; n < count; n++) {
#pragma HLS PIPELINE II=1
        CLOCK(n == 0);
        if (left == 0) {
            d = in.read().data;
            left = 8;
        }
        const u<8> b = field(d, 0, 8);
        d >>= 8;
        left--;
        const bool last = k == bytes - 1;
        for (int m = 0; m < 16; m++) {
#pragma HLS UNROLL
            const int rgb = 3 * (m / 8) + m % 8 % 3, grey = m / 8;     // the byte that belongs to this place
            const int old = format == 1 ? int(six[rgb]) : int(six[grey]);
            const u<8> v = format == 2 || (format == 1 ? rgb : grey) == k ? int(b) : old;
            if (format == 2 ? m == k : last) feature[m][at & 8191] = v;
        }
        if (k < 6) six[k] = b;
        k = last ? 0 : k + 1;
        at += last;
    }
}

// One layer: depthwise 3 x 3 and pointwise for every pixel of the result. All addresses are running sums, so the only products are those of the network.
void separable(const Layer &l) {
    const int ci = 8 * l.gi, co = 16 * l.go - 8 * l.half, wide = 2 * l.wp - l.odd, step = l.s2 ? 2 : 1;                 // wide: columns of the input
    const int cols = l.s2 ? l.wp : wide, words = 2 * l.go - l.half, pair = l.bcast ? 1 : l.gi;                          // cols, words per pair: of the result
    const int products = ci * co;
    int above = l.inb, centre = l.inb, below = l.inb + l.stride;       // addresses of the three rows under the kernel
    int to = l.outb, yc = 0;                                           // where the next pair goes; input row under the centre
ROWS:
    for (int y = 0; y < l.ho; y++) {
        int xc = 0, xo = 0;                                            // input column under the centre, and the offset of its pair
    COLUMNS:
        for (int x = 0; x < cols; x++) {
            int c = 0, r = 0, k = 0, dwr = l.dwb * 3;
            s<32> sum = 0;
        DEPTH:
            for (int n = 0; n < 9 * ci; n++) {
#pragma HLS PIPELINE II=1
                CLOCK(n == 0);
                const bool side = k == 1 ? xc & 1 : !(xc & 1);         // second pixel of a pair
                const bool out = (k == 0 && xc == 0) || (k == 2 && xc + 1 >= wide) || (r == 0 && yc == 0) || (r == 2 && yc + 1 >= l.hi);
                const int row = r == 0 ? above : r == 1 ? centre : below;
                const int col = k == 0 && !(xc & 1) ? xo - pair : k == 2 && (xc & 1) ? xo + pair : xo;
                const u<8> pixel = feature[8 * side + c % 8][(row + col + (l.bcast ? 0 : c / 8)) & 8191], f = out ? 0 : int(pixel);
                const s<8> w = signed_field(dw[dwr + k], 8 * (c % 8), 8);
                const s<17> m = TIMES(f, w);
#pragma HLS BIND_OP variable=m op=mul impl=dsp
                sum = int(m) + (r == 0 && k == 0 ? 0 : int(sum));
                if (r == 2 && k == 2) t[c] = lane(int(sum), unfold(constant(dc, l.dpb, c)));
                if (k != 2) k++;
                else {                                                 // the weights: three rows of 24 bytes per group of eight channels
                    k = 0;
                    dwr += r != 2 || c % 8 == 7 ? 3 : -6;
                    c += r == 2;
                    r = r == 2 ? 0 : r + 1;
                }
            }
            int o = 0, i = 0, weights = l.pwb;
        POINT:
            for (int n = 0; n < products; n++) {
#pragma HLS PIPELINE II=1
                CLOCK(n == 0);
                const int group = i / 8, lo = 8 * (o % 8);
                const uint64_t bytes = pw[((weights + (l.w4 ? group / 2 : group)) * 16 + 2 * (i % 8) + o / 8 % 2) & 32767];
                const s<8> w = l.w4 ? signed_field(bytes, lo + (group % 2 ? 4 : 0), 4) : signed_field(bytes, lo, 8);
                const u<8> f = t[i];
                const s<17> m = TIMES(f, w);
#pragma HLS BIND_OP variable=m op=mul impl=dsp
                sum = int(m) + (i == 0 ? 0 : int(sum));
                if (i != ci - 1) i++;
                else {
                    feature[8 * (x % 2) + o % 8][(to + o / 8) & 8191] = lane(int(sum), unfold(constant(pc, l.ppb, o)));
                    if (o % 16 == 15) weights += l.pws;
                    i = 0;
                    o++;
                }
            }
            if (l.s2 || (xc & 1)) xo += pair;
            xc += step;
            if (x % 2 == 1 || x == cols - 1) to += words;
        }
        yc += step;
        above = l.s2 ? below : centre;
        centre = l.s2 ? below + l.stride : below;
        below += l.s2 ? 2 * l.stride : l.stride;
    }
}

// The end: for each of sixteen classes the sum over all pixels and channels
void classes(const Layer &l, hls::stream<axis_t> &out, int &best, s<32> &top) {
    const int ci = 8 * l.gi, wide = 2 * l.wp - l.odd, count = l.ho * wide * ci;
    uint64_t pair = 0;
CLASSES:
    for (int o = 0; o < 16; o++) {
        s<32> sum = 0;
        int row = l.inb, at = l.inb, x = 0, i = 0;
    SUMS:
        for (int n = 0; n < count; n++) {
#pragma HLS PIPELINE II=1
            CLOCK(n == 0);
            const uint64_t bytes = pw[((l.pwb + i / 8) * 16 + 2 * (i % 8) + o / 8) & 32767];
            const u<8> f = feature[8 * (x % 2) + i % 8][(at + i / 8) & 8191];
            const s<8> w = signed_field(bytes, 8 * (o % 8), 8);
            const s<17> m = TIMES(f, w);
#pragma HLS BIND_OP variable=m op=mul impl=dsp
            sum = int(sum) + int(m);
            if (i != ci - 1) i++;
            else {
                i = 0;
                if (x != wide - 1) {
                    at += x % 2 ? l.gi : 0;
                    x++;
                } else {
                    x = 0;
                    row += l.stride;
                    at = row;
                }
            }
        }
        const s<32> v = int64_t(sum) + signed_field(constant(pc, l.ppb, o), 0, 32);
        if ((l.first == 0 && o == 0) || v > top) {
            top = v;
            best = l.first + o;
        }
        pair = pair >> 32 | uint64_t(uint32_t(int(v))) << 32;
        if (o % 2) out.write(axis(pair, false));
    }
}

void read_back(hls::stream<axis_t> &out, int at, int words) {
READ:
    for (int n = 0; n < 2 * words; n++) {
#pragma HLS PIPELINE II=1
        CLOCK(n == 0);
        uint64_t d = 0;
        for (int c = 0; c < 8; c++) {
#pragma HLS UNROLL
            const u<8> b = feature[8 * (n % 2) + c][(at + n / 2) & 8191];
            d |= uint64_t(int(b)) << 8 * c;
        }
        out.write(axis(d, false));
    }
}

}  // namespace

void serial_cam(hls::stream<axis_t> &s_axis, hls::stream<axis_t> &m_axis) {
#pragma HLS INTERFACE axis port=s_axis
#pragma HLS INTERFACE axis port=m_axis
#pragma HLS INTERFACE ap_ctrl_none port=return
#pragma HLS ARRAY_PARTITION variable=feature complete dim=1
#pragma HLS BIND_STORAGE variable=pw type=ram_s2p impl=bram
#pragma HLS BIND_STORAGE variable=dw type=ram_s2p impl=bram
#pragma HLS BIND_STORAGE variable=pc type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=dc type=ram_2p impl=bram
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
            if (l.pool) classes(l, m_axis, best, top);
            else separable(l);
        }
        if (op == 4) read_back(m_axis, field(h, 16, 16), field(h, 32, 16));
        if (op == 5) {
            m_axis.write(axis(uint64_t(best) << 32, true));               // no clock counter in C++: the field is zero
            return;
        }
    }
}
