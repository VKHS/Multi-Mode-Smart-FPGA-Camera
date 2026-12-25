// Number types. In Vitis HLS s<W> and u<W> are ap_int<W> and ap_uint<W>. With a plain C++ compiler they are native integers, or, with -DCHECK_WIDTHS,
// integers that stop the program at the first value that does not fit in W bits. A run that passes this check never truncates anything, so all kinds of
// numbers give the same words. With -DCHECK_WIDTHS the memories check themselves as well: see below.
#pragma once
#if defined(__SYNTHESIS__) || defined(VITIS)
#include <ap_axi_sdata.h>
#include <ap_int.h>
typedef ap_axiu<64, 0, 0, 0> axis_t;
template <int W> using s = ap_int<W>;
template <int W> using u = ap_uint<W>;
#else
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
struct axis_t {
    uint64_t data;
    bool last;
};
#ifdef CHECK_WIDTHS
template <int W, bool SIGNED>
struct Checked {
    int64_t v;
    Checked() : v(0) {}
    Checked(int64_t x) : v(x) {
        if (x < (SIGNED ? -(int64_t(1) << (W - 1)) : 0) || x >= int64_t(1) << (SIGNED ? W - 1 : W)) {
            std::fprintf(stderr, "%lld does not fit in %d bits (%s)\n", (long long)x, W, SIGNED ? "signed" : "unsigned");
            std::abort();
        }
    }
    operator int64_t() const { return v; }
};
template <int W> using s = Checked<W, true>;
template <int W> using u = Checked<W, false>;
#else
template <int W> using s = typename std::conditional<(W <= 32), int32_t, int64_t>::type;
template <int W> using u = typename std::conditional<(W <= 31), int32_t, int64_t>::type;
#endif
#endif
#include <hls_stream.h>

// A product of two numbers with a width. Vitis HLS sees two operands of exactly these widths, so 25 x 17 bits are one DSP slice.
#if defined(__SYNTHESIS__) || defined(VITIS)
#define TIMES(a, b) ((a) * (b))
#else
#define TIMES(a, b) (int64_t(a) * int64_t(b))
#endif

// What the C simulation counts. CLOCK(first) stands at the top of every pipelined loop. iterations: one clock each, because the loops start one iteration
// per clock. starts: how often a pipeline begins empty, which costs its depth once more, 10 to 20 clocks.
#if !defined(__SYNTHESIS__)
extern long iterations, starts, tick;
#define CLOCK(first) (tick++, iterations++, starts += (first))
#else
#define CLOCK(first)
#endif

// A memory of N words. A block memory has one port for reading and one for writing, and a port serves one address per clock. A loop that uses it more often
// cannot start an iteration per clock, and the tool says so only in its report. R and W: accesses per clock that are allowed. The checked simulation
// counts them in every iteration and stops at the first one too many, or outside of the memory.
#if defined(CHECK_WIDTHS) && !defined(__SYNTHESIS__)
template <class T, int N, int R = 1, int W = 1>
class memory {
    T v[N];
    long now = -1;
    int reads = 0, writes = 0;

    void use(int &n, int most, const char *what) {
        if (now != tick) reads = writes = 0;
        now = tick;
        if (++n > most) {
            std::fprintf(stderr, "a memory of %d words: more than %d %s in one iteration\n", N, most, what);
            std::abort();
        }
    }

public:
    struct Place {
        memory &m;
        int at;
        operator T() const {
            m.use(m.reads, R, "reads");
            return m.v[at];
        }
        const Place &operator=(const T &x) const {
            m.use(m.writes, W, "writes");
            m.v[at] = x;
            return *this;
        }
    };
    Place operator[](int at) {
        if (at < 0 || at >= N) {
            std::fprintf(stderr, "word %d of a memory of %d words\n", at, N);
            std::abort();
        }
        return {*this, at};
    }
};
#else
template <class T, int N, int R = 1, int W = 1>
using memory = T[N];
#endif

inline axis_t axis(uint64_t d, bool last) {
#pragma HLS INLINE
    axis_t a;
#if defined(__SYNTHESIS__) || defined(VITIS)
    a.keep = -1;
    a.strb = -1;
#endif
    a.data = d;
    a.last = last;
    return a;
}

// bits lo ... lo + n - 1 of a word, and the same with sign
inline uint32_t field(uint64_t w, int lo, int n) {
#pragma HLS INLINE
    return uint32_t(w >> lo & ((uint64_t(1) << n) - 1));
}
inline int32_t signed_field(uint64_t w, int lo, int n) {
#pragma HLS INLINE
    return int32_t(int64_t(w << (64 - lo - n)) >> (64 - n));
}
