// Inner loops for the Cortex-A9: 16 quad registers, one NEON instruction per clock, multiplications of 8 x 8 -> 16 bits, no dot product, no fused
// multiply-add. A browser gets loops of its own (WebAssembly, web/). The portable versions behind #else compute the same numbers and serve for tests on other
// machines.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace cam {

// ---------------------------------------------------------------- pointwise: 2 pixels x 4 outputs
// s0[o] = sum of w[n / 16][o][n % 16] * a0[n], s1 the same for the second pixel; len is a multiple of 16, w is aligned to 16 bytes.
#if defined(__ARM_NEON) && defined(__arm__)
// Hand-scheduled. One pass takes 16 inputs of two pixels against four filters: 128 products. A widening multiplication and a multiply-accumulate on the
// other half of the registers fill one 16-bit accumulator (2 * 127 * 128 < 2^15), a pairwise accumulate folds it into 32 bits. The fold of a filter
// waits until the products of the next one are under way, across the end of the loop too, so no result is needed before its six clocks have passed.
__attribute__((noinline)) static void kernel_pointwise(const int8_t *x, const int8_t *y, const int8_t *w, int len, int32_t s0[4], int32_t s1[4]) {
    __asm__ volatile(
        "vmov.i32 q8, #0\n vmov.i32 q9, #0\n vmov.i32 q10, #0\n vmov.i32 q11, #0\n"
        "vmov.i32 q12, #0\n vmov.i32 q13, #0\n vmov.i32 q14, #0\n vmov.i32 q15, #0\n"
        "vmov.i32 q5, #0\n vmov.i32 q6, #0\n"
        "2:\n"
        "vld1.8 {d4-d5}, [%[w]:128]!\n"
        "vld1.8 {d0-d1}, [%[x]]!\n"
        "subs %[n], %[n], #16\n"
        "vld1.8 {d2-d3}, [%[y]]!\n"
        "pld [%[w], #192]\n"
        "vmull.s8 q3, d4, d0\n"
        "vmull.s8 q4, d4, d2\n"
        "vmlal.s8 q3, d5, d1\n"
        "vmlal.s8 q4, d5, d3\n"
        "vpadal.s16 q11, q5\n"           // filter 3 of the previous pass
        "vpadal.s16 q15, q6\n"
        "vld1.8 {d4-d5}, [%[w]:128]!\n"
        "vmull.s8 q5, d4, d0\n"
        "vmull.s8 q6, d4, d2\n"
        "vpadal.s16 q8, q3\n"
        "vpadal.s16 q12, q4\n"
        "vmlal.s8 q5, d5, d1\n"
        "vmlal.s8 q6, d5, d3\n"
        "vld1.8 {d4-d5}, [%[w]:128]!\n"
        "vmull.s8 q3, d4, d0\n"
        "vmull.s8 q4, d4, d2\n"
        "vmlal.s8 q3, d5, d1\n"
        "vmlal.s8 q4, d5, d3\n"
        "vpadal.s16 q9, q5\n"
        "vpadal.s16 q13, q6\n"
        "vld1.8 {d4-d5}, [%[w]:128]!\n"
        "vmull.s8 q5, d4, d0\n"
        "vmull.s8 q6, d4, d2\n"
        "vpadal.s16 q10, q3\n"
        "vpadal.s16 q14, q4\n"
        "vmlal.s8 q5, d5, d1\n"
        "vmlal.s8 q6, d5, d3\n"
        "bne 2b\n"
        "vpadal.s16 q11, q5\n"
        "vpadal.s16 q15, q6\n"
        "vpadd.s32 d16, d16, d17\n vpadd.s32 d18, d18, d19\n vpadd.s32 d20, d20, d21\n vpadd.s32 d22, d22, d23\n"
        "vpadd.s32 d24, d24, d25\n vpadd.s32 d26, d26, d27\n vpadd.s32 d28, d28, d29\n vpadd.s32 d30, d30, d31\n"
        "vpadd.s32 d0, d16, d18\n vpadd.s32 d1, d20, d22\n vpadd.s32 d2, d24, d26\n vpadd.s32 d3, d28, d30\n"
        "vst1.32 {d0-d1}, [%[s0]]\n"
        "vst1.32 {d2-d3}, [%[s1]]\n"
        : [x] "+r"(x), [y] "+r"(y), [w] "+r"(w), [n] "+r"(len)
        : [s0] "r"(s0), [s1] "r"(s1)
        : "cc", "memory", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15");
}
#elif defined(__wasm_simd128__)
// The same plan with the instructions of WebAssembly: 2 * 127 * 128 < 2^15, so two products fit into 16 bits before they are widened.
static inline v128_t add16(v128_t sum, v128_t w, v128_t x) {
    return wasm_i32x4_add(sum, wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_add(wasm_i16x8_extmul_low_i8x16(w, x), wasm_i16x8_extmul_high_i8x16(w, x))));
}
static inline void across(const v128_t s[4], int32_t *to) {              // the sum of each register
    const v128_t a = wasm_i32x4_add(wasm_i32x4_shuffle(s[0], s[1], 0, 1, 4, 5), wasm_i32x4_shuffle(s[0], s[1], 2, 3, 6, 7));
    const v128_t b = wasm_i32x4_add(wasm_i32x4_shuffle(s[2], s[3], 0, 1, 4, 5), wasm_i32x4_shuffle(s[2], s[3], 2, 3, 6, 7));
    wasm_v128_store(to, wasm_i32x4_add(wasm_i32x4_shuffle(a, b, 0, 2, 4, 6), wasm_i32x4_shuffle(a, b, 1, 3, 5, 7)));
}
static inline void kernel_pointwise(const int8_t *x, const int8_t *y, const int8_t *w, int len, int32_t s0[4], int32_t s1[4]) {
    v128_t a[4] = {wasm_i32x4_const_splat(0), wasm_i32x4_const_splat(0), wasm_i32x4_const_splat(0), wasm_i32x4_const_splat(0)}, b[4] = {a[0], a[0], a[0], a[0]};
    for (int n = 0; n < len; n += 16) {
        const v128_t p = wasm_v128_load(x + n), q = wasm_v128_load(y + n);
        for (int o = 0; o < 4; o++, w += 16) {
            const v128_t v = wasm_v128_load(w);
            a[o] = add16(a[o], v, p), b[o] = add16(b[o], v, q);
        }
    }
    across(a, s0), across(b, s1);
}
#else
static inline void kernel_pointwise(const int8_t *x, const int8_t *y, const int8_t *w, int len, int32_t s0[4], int32_t s1[4]) {
    for (int o = 0; o < 4; o++) s0[o] = s1[o] = 0;
    for (int n = 0; n < len; n += 16)
        for (int o = 0; o < 4; o++, w += 16)
            for (int j = 0; j < 16; j++) {
                s0[o] += int32_t(w[j]) * x[n + j];
                s1[o] += int32_t(w[j]) * y[n + j];
            }
}
#endif

// ---------------------------------------------------------------- sums -> activations, eight channels
// y = clamp(((a + b) * m) >> s, 0, 255) - 128. The tables hold M = m * 2^(31 - s), a positive number below 2^31. vqdmulh returns the upper half of
// 2 (a + b) M, and floor(2 (a + b) M / 2^32) = floor((a + b) m / 2^s): the shifter of the chip, without a shift.
#if defined(__ARM_NEON)
// Eight bytes at a multiple of eight: one clock, the compiler takes vldr.
static inline int8x8_t load8(const int8_t *p) {
    int8x8_t v;
    std::memcpy(&v, __builtin_assume_aligned(p, 8), 8);
    return v;
}
static inline int8x8_t requantise(int32x4_t a0, int32x4_t a1, const int32_t *b, const int32_t *m) {
    a0 = vqdmulhq_s32(vaddq_s32(a0, vld1q_s32(b)), vld1q_s32(m));
    a1 = vqdmulhq_s32(vaddq_s32(a1, vld1q_s32(b + 4)), vld1q_s32(m + 4));
    return vreinterpret_s8_u8(veor_u8(vqmovn_u16(vcombine_u16(vqmovun_s32(a0), vqmovun_s32(a1))), vdup_n_u8(128)));
}
static inline void requantise8(const int32_t a[8], const int32_t *b, const int32_t *m, int8_t *y) { vst1_s8(y, requantise(vld1q_s32(a), vld1q_s32(a + 4), b, m)); }
#elif defined(__wasm_simd128__)
// Negative sums are zero in the end, so they become zero first; then the products have no sign, and what is left after the shift fits into 32 bits.
static inline v128_t shifted(v128_t a, const int32_t *b, const int32_t *m) {
    const v128_t s = wasm_i32x4_max(wasm_i32x4_add(a, wasm_v128_load(b)), wasm_i32x4_const_splat(0)), t = wasm_v128_load(m);
    return wasm_i32x4_shuffle(wasm_u64x2_shr(wasm_u64x2_extmul_low_u32x4(s, t), 31), wasm_u64x2_shr(wasm_u64x2_extmul_high_u32x4(s, t), 31), 0, 2, 4, 6);
}
static inline void requantise8(v128_t a0, v128_t a1, const int32_t *b, const int32_t *m, int8_t *y) {
    const v128_t t = wasm_i16x8_narrow_i32x4(shifted(a0, b, m), shifted(a1, b + 4, m + 4));
    wasm_v128_store64_lane(y, wasm_v128_xor(wasm_u8x16_narrow_i16x8(t, t), wasm_i8x16_const_splat(-128)), 0);
}
static inline void requantise8(const int32_t a[8], const int32_t *b, const int32_t *m, int8_t *y) { requantise8(wasm_v128_load(a), wasm_v128_load(a + 4), b, m, y); }
#else
static inline void requantise8(const int32_t a[8], const int32_t *b, const int32_t *m, int8_t *y) {
    for (int c = 0; c < 8; c++) {
        const int64_t t = (int64_t(a[c] + b[c]) * m[c]) >> 31;
        y[c] = int8_t(std::min<int64_t>(std::max<int64_t>(t, 0), 255) - 128);
    }
}
#endif

// ---------------------------------------------------------------- depthwise: 8 channels of one pixel, nine positions
// x[k]: the pixel under position k; w [9, 8]. Two products fit into 16 bits, every pair is widened into two registers of 32 bits.
static inline void kernel_depthwise(const int8_t *const x[9], int at, const int8_t *w, const int32_t *b, const int32_t *m, int8_t *y) {
#if defined(__ARM_NEON)
    int16x8_t t = vmull_s8(load8(w), load8(x[0] + at)), u = vmull_s8(load8(w + 16), load8(x[2] + at)), v = vmull_s8(load8(w + 32), load8(x[4] + at));
    t = vmlal_s8(t, load8(w + 8), load8(x[1] + at));
    u = vmlal_s8(u, load8(w + 24), load8(x[3] + at));
    v = vmlal_s8(v, load8(w + 40), load8(x[5] + at));
    int32x4_t lo = vaddl_s16(vget_low_s16(t), vget_low_s16(u)), hi = vaddl_s16(vget_high_s16(t), vget_high_s16(u));
    t = vmull_s8(load8(w + 48), load8(x[6] + at));
    u = vmull_s8(load8(w + 64), load8(x[8] + at));
    lo = vaddw_s16(lo, vget_low_s16(v));
    hi = vaddw_s16(hi, vget_high_s16(v));
    t = vmlal_s8(t, load8(w + 56), load8(x[7] + at));
    lo = vaddw_s16(lo, vget_low_s16(u));
    hi = vaddw_s16(hi, vget_high_s16(u));
    lo = vaddw_s16(lo, vget_low_s16(t));
    hi = vaddw_s16(hi, vget_high_s16(t));
    vst1_s8(y, requantise(lo, hi, b, m));
#elif defined(__wasm_simd128__)
    v128_t lo = wasm_i32x4_const_splat(0), hi = lo;
    for (int k = 0; k < 9; k++) {
        const v128_t p = wasm_i16x8_extmul_low_i8x16(wasm_v128_load64_zero(w + 8 * k), wasm_v128_load64_zero(x[k] + at));
        lo = wasm_i32x4_add(lo, wasm_i32x4_extend_low_i16x8(p)), hi = wasm_i32x4_add(hi, wasm_i32x4_extend_high_i16x8(p));
    }
    requantise8(lo, hi, b, m, y);
#else
    int32_t a[8] = {0};
    for (int k = 0; k < 9; k++)
        for (int c = 0; c < 8; c++) a[c] += int32_t(w[8 * k + c]) * x[k][at + c];
    requantise8(a, b, m, y);
#endif
}

}  // namespace cam
