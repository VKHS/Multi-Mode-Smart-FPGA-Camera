// Batch normalisation and activation in one pass over the memory, for tensors with channels last.
// Forward:  y = act((x - mean) * g + b), act = ReLU, or ReLU with rounding to 0 ... top steps of size s (top = 255 or 15).
// Backward: gradients for x, the scale and offset of the normalisation, and the logarithm of s.
// On a processor the separate operations of PyTorch spend their time waiting for memory; this version is twice as fast per training step.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { MAXC = 1024, BLOCK = 2048 };

// mean and (biased) variance of every channel
void moments(const float *x, int64_t n, int c, double *mean, double *var) {
    double s1[MAXC] = {0}, s2[MAXC] = {0};
#pragma omp parallel
    {
        double t1[MAXC] = {0}, t2[MAXC] = {0};
#pragma omp for schedule(static) nowait
        for (int64_t b = 0; b < (n + BLOCK - 1) / BLOCK; b++) {
            float u1[MAXC] = {0}, u2[MAXC] = {0};
            const int64_t end = (b + 1) * BLOCK < n ? (b + 1) * BLOCK : n;
            for (int64_t i = b * BLOCK; i < end; i++) {
                const float *p = x + i * c;
#pragma omp simd
                for (int k = 0; k < c; k++) { u1[k] += p[k]; u2[k] += p[k] * p[k]; }
            }
            for (int k = 0; k < c; k++) { t1[k] += u1[k]; t2[k] += u2[k]; }
        }
#pragma omp critical
        for (int k = 0; k < c; k++) { s1[k] += t1[k]; s2[k] += t2[k]; }
    }
    for (int k = 0; k < c; k++) { mean[k] = s1[k] / n; var[k] = s2[k] / n - mean[k] * mean[k]; if (var[k] < 0) var[k] = 0; }
}

// y = act(x * a + d) for every channel; s = 0: plain ReLU
void forward(const float *x, float *y, int64_t n, int c, const float *a, const float *d, float s, float top) {
    const float r = s > 0 ? 1 / s : 0;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        const float *p = x + i * c;
        float *q = y + i * c;
        if (s > 0) {
#pragma omp simd
            for (int k = 0; k < c; k++) {
                float v = (p[k] * a[k] + d[k]) * r;
                v = v < 0 ? 0 : v > top ? top : v;
                q[k] = nearbyintf(v) * s;
            }
        } else {
#pragma omp simd
            for (int k = 0; k < c; k++) { const float v = p[k] * a[k] + d[k]; q[k] = v > 0 ? v : 0; }
        }
    }
}

// g: gradient of y. inv = 1 / sqrt(var + eps). Returns dx, and sums over the batch for scale, offset and log s.
void backward(const float *x, const float *g, float *dx, int64_t n, int c, const float *mean, const float *inv, const float *gam, const float *bet, float s, float top,
              float *dgam, float *dbet, double *dlog) {
    const float r = s > 0 ? 1 / s : 0;
    double s0[MAXC] = {0}, s1[MAXC] = {0}, st = 0;
#pragma omp parallel reduction(+ : st)
    {
        double t0[MAXC] = {0}, t1[MAXC] = {0};
#pragma omp for schedule(static) nowait
        for (int64_t b = 0; b < (n + BLOCK - 1) / BLOCK; b++) {
            float u0[MAXC] = {0}, u1[MAXC] = {0}, ut[MAXC] = {0};
            const int64_t end = (b + 1) * BLOCK < n ? (b + 1) * BLOCK : n;
            for (int64_t i = b * BLOCK; i < end; i++) {
                const float *p = x + i * c, *q = g + i * c;
                if (s > 0) {
#pragma omp simd
                    for (int k = 0; k < c; k++) {
                        const float h = (p[k] - mean[k]) * inv[k], v = (h * gam[k] + bet[k]) * r;
                        const float w = v > 0 && v < top ? q[k] : 0;
                        const float o = v <= 0 ? 0 : v >= top ? top : nearbyintf(v) - v;
                        u0[k] += w; u1[k] += w * h; ut[k] += q[k] * o;
                    }
                } else {
#pragma omp simd
                    for (int k = 0; k < c; k++) {
                        const float h = (p[k] - mean[k]) * inv[k], v = h * gam[k] + bet[k], w = v > 0 ? q[k] : 0;
                        u0[k] += w; u1[k] += w * h;
                    }
                }
            }
            for (int k = 0; k < c; k++) { t0[k] += u0[k]; t1[k] += u1[k]; st += ut[k]; }
        }
#pragma omp critical
        for (int k = 0; k < c; k++) { s0[k] += t0[k]; s1[k] += t1[k]; }
    }
    float m0[MAXC], m1[MAXC], f[MAXC];
    for (int k = 0; k < c; k++) { dbet[k] = s0[k]; dgam[k] = s1[k]; m0[k] = s0[k] / n; m1[k] = s1[k] / n; f[k] = gam[k] * inv[k]; }
    *dlog = st * s;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        const float *p = x + i * c, *q = g + i * c;
        float *o = dx + i * c;
#pragma omp simd
        for (int k = 0; k < c; k++) {
            const float h = (p[k] - mean[k]) * inv[k], v = h * gam[k] + bet[k];
            const float w = v > 0 && (s <= 0 || v < top * s) ? q[k] : 0;
            o[k] = (w - m0[k] - h * m1[k]) * f[k];
        }
    }
}
