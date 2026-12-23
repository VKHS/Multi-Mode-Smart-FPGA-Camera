// The engine of ps/, the preparation of frames and the learning of a classifier, for JavaScript: compiled to WebAssembly by web/build.sh, used by web/camera.js.
#include <__verbose_abort>
#include <wasm_simd128.h>

#include <cmath>
#include <cstdlib>

#include "../ps/engine.h"
#include "../ps/frame.h"

// Nobody could catch an exception here. Whatever the C++ library wants to throw stops the program, and JavaScript hears of it.
extern "C" void *__cxa_allocate_exception(size_t) noexcept { std::abort(); }
extern "C" [[noreturn]] void __cxa_throw(void *, void *, void (*)(void *)) { std::abort(); }
[[noreturn]] void std::__libcpp_verbose_abort(const char *, ...) { std::abort(); }

#define EXPORT(name) extern "C" __attribute__((export_name(name)))

EXPORT("room") uint8_t *cam_room(size_t bytes) { return static_cast<uint8_t *>(std::malloc(bytes)); }
EXPORT("leave") void cam_leave(void *p) { std::free(p); }

// model: the bytes of a model file as camnet/export_ps.py writes them
EXPORT("open") cam::Engine *cam_open(const uint8_t *model, size_t bytes) { return new cam::Engine(std::vector<uint8_t>(model, model + bytes), 1); }
EXPORT("close") void cam_close(cam::Engine *e) { delete e; }
EXPORT("run") int cam_run(cam::Engine *e, int profile, const uint8_t *picture, int32_t *sums, uint8_t *maps) { return e->run(profile, picture, sums, cam::NEON, maps); }

// frame: h rows of w pixels with 4 bytes each, red, green, blue and one that does not count, as a canvas delivers them. channels: 3, or 1 if red says it all
EXPORT("prepare") void cam_prepare(const uint8_t *frame, int h, int w, int channels, int size, int colours, uint8_t *out, int gain) {
    cam::prepare_frame({frame, h, w, channels, 4L * w, 4, 1}, size, colours, out, gain);
}
// Returns the side of the square picture in `out`, which has room for 510 x 510 bytes.
EXPORT("cut_out") int cam_cut_out(const uint8_t *frame, int h, int w, int digit, uint8_t *out) {
    std::vector<uint8_t> small;
    const int side = cam::cut_out({frame, h, w, 3, 4L * w, 4, 1}, digit != 0, small);
    std::copy(small.begin(), small.end(), out);
    return side;
}

// ---------------------------------------------------------------------- the classifier: camnet/teach.py, fit()
static inline float dot(const float *a, const float *b, int n) {         // n: a multiple of eight, like every number of channels
    v128_t s = wasm_f32x4_const_splat(0), t = s;
    for (int i = 0; i < n; i += 8) {
        s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a + i), wasm_v128_load(b + i)));
        t = wasm_f32x4_add(t, wasm_f32x4_mul(wasm_v128_load(a + i + 4), wasm_v128_load(b + i + 4)));
    }
    s = wasm_f32x4_add(s, t);
    return wasm_f32x4_extract_lane(s, 0) + wasm_f32x4_extract_lane(s, 1) + wasm_f32x4_extract_lane(s, 2) + wasm_f32x4_extract_lane(s, 3);
}
static inline void add(float *to, float k, const float *a, int n) {
    for (int i = 0; i < n; i++) to[i] += k * a[i];
}

// seen: for every mode n rows of its channels, one mode behind the other. y: class of every picture, or -1 for a picture that is left out. weight: what it
// counts. w [classes, most] and b [modes, classes] are the results; both start at zero.
EXPORT("fit") void cam_fit(const float *seen, const int *channels, int modes, const int *y, const float *weight, int n, int classes, int most, float decay, int steps, float rate, float *w, float *b) {
    const int nw = classes * most, all = nw + modes * classes;
    std::vector<float> p(all, 0.0f), g(all), m(all, 0.0f), v(all, 0.0f), z(classes);
    double c1 = 1, c2 = 1;
    for (int t = 1; t <= steps; t++) {
        for (int i = 0; i < all; i++) g[i] = i < nw ? decay * p[i] : 0.0f;
        const float *s = seen;
        for (int k = 0; k < modes; k++)
            for (int j = 0; j < n; j++, s += channels[k]) {
                if (y[j] < 0) continue;
                float top = -1e30f, sum = 0;
                for (int c = 0; c < classes; c++) top = std::max(top, z[c] = dot(s, &p[size_t(c) * most], channels[k]) + p[nw + k * classes + c]);
                for (int c = 0; c < classes; c++) sum += z[c] = std::exp(z[c] - top);
                for (int c = 0; c < classes; c++) {
                    const float d = (z[c] / sum - (c == y[j] ? 1.0f : 0.0f)) * weight[j];
                    add(&g[size_t(c) * most], d, s, channels[k]);
                    g[nw + k * classes + c] += d;
                }
            }
        c1 *= 0.9, c2 *= 0.999;
        const float step = float(rate * 0.5 * (1 + std::cos(3.14159265358979 * t / steps)) / (1 - c1)), one = float(1 / (1 - c2));
        for (int i = 0; i < all; i++) {                                   // Adam
            m[i] += 0.1f * (g[i] - m[i]);
            v[i] += 0.001f * (g[i] * g[i] - v[i]);
            p[i] -= step * m[i] / (std::sqrt(v[i] * one) + 1e-8f);
        }
    }
    std::copy(p.begin(), p.begin() + nw, w);
    std::copy(p.begin() + nw, p.end(), b);
}
