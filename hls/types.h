// Number types. In Vitis HLS s<W> and u<W> are ap_int<W> and ap_uint<W>. With a plain C++ compiler they are native integers, or, with -DCHECK_WIDTHS,
// integers that stop the program at the first value that does not fit in W bits. A run that passes this check never truncates anything, so all kinds of
// numbers give the same words.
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
