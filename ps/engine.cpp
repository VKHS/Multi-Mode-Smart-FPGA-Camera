// See engine.h. Five decisions make the NEON version fast:
//   - a map is stored with a border of one pixel that never changes, so the depthwise loop has no special cases;
//   - depthwise and pointwise step are done row by row: the row between them stays in the level-1 cache;
//   - the pointwise step works on two pixels and four outputs at a time: every loaded register is used several times;
//   - activations are stored as x - 128, because the Cortex-A9 cannot multiply signed by unsigned bytes. The offsets b absorb the difference;
//   - the shift of every channel is part of its multiplier, and one instruction (vqdmulh) does multiplication, shift and rounding.
#include "engine.h"

#include <cstdio>
#include <cstdlib>
#ifndef __wasm__                                      // in a browser (web/) there is one thread, and nobody catches an exception
#include <atomic>
#include <stdexcept>
#include <thread>
#endif

#include "kernels.h"

namespace cam {

#define NAME layer_plain
#define HOW __attribute__((optimize("O2", "no-tree-vectorize")))
#include "plain.inc"
#undef NAME
#undef HOW
#define NAME layer_compiler
#define HOW __attribute__((optimize("O3")))
#include "plain.inc"
#undef NAME
#undef HOW

#ifdef __wasm__
struct Pool {
    void both(void (*f)(void *, int), void *a) { f(a, 0), f(a, 1); }
};
[[noreturn]] static void fail(const char *) { std::abort(); }
#else
[[noreturn]] static void fail(const char *why) { throw std::runtime_error(why); }

// ------------------------------------------------------------------ the second core: a thread that waits for work
struct Pool {
    std::atomic<int> ticket{0}, done{0};
    std::atomic<bool> stop{false};
    void (*work)(void *, int) = nullptr;
    void *arg = nullptr;
    std::thread helper;
    Pool() : helper([this] {
        for (int seen = 0;;) {
            for (int spin = 0; ticket.load(std::memory_order_acquire) == seen; spin++)
                if (spin > 2000) std::this_thread::yield();
            if (stop) return;
            seen = ticket;
            work(arg, 1);
            done.store(seen, std::memory_order_release);
        }
    }) {}
    ~Pool() { stop = true; ticket++; helper.join(); }
    void both(void (*f)(void *, int), void *a) {
        work = f;
        arg = a;
        const int t = ++ticket;
        f(a, 0);
        while (done.load(std::memory_order_acquire) != t) std::this_thread::yield();
    }
};

static std::vector<uint8_t> whole(const char *path) {
    FILE *f = std::fopen(path, "rb");
    if (!f) fail("cannot open the model file");
    std::fseek(f, 0, SEEK_END);
    std::vector<uint8_t> bytes(size_t(std::ftell(f)));
    std::fseek(f, 0, SEEK_SET);
    const size_t got = std::fread(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    if (got != bytes.size()) fail("cannot read the model file");
    return bytes;
}

Engine::Engine(const char *path, int threads) : Engine(whole(path), threads) {}
#endif

static const int8_t *align(const std::vector<int8_t> &v) { return reinterpret_cast<const int8_t *>((reinterpret_cast<uintptr_t>(v.data()) + 15) & ~uintptr_t(15)); }

Engine::Engine(std::vector<uint8_t> file, int threads) : file_(std::move(file)) {
    if (file_.size() < 24 || std::memcmp(file_.data(), "CAMN", 4)) fail("not a model file");
    const uint8_t *p = file_.data() + 4;
    auto u = [&] { uint32_t v; std::memcpy(&v, p, 4); p += 4; return int(v); };
    auto many = [&](int n) { std::vector<int32_t> v(n); std::memcpy(v.data(), p, 4 * size_t(n)); p += 4 * size_t(n); return v; };
    u();                                              // version
    const int layers = u(), count = u();
    colours = u(), classes = u();
    struct Full { int ci, co, stride; const int8_t *dw, *pw; };
    std::vector<Full> full(layers);
    for (auto &l : full) { l.ci = u(); l.co = u(); l.stride = u(); }
    for (auto &l : full) {
        l.dw = reinterpret_cast<const int8_t *>(p); p += 9 * l.ci;
        l.pw = reinterpret_cast<const int8_t *>(p); p += l.ci * l.co;
    }
    width_ = full.back().co;
    fc_ = reinterpret_cast<const int8_t *>(p);
    p += classes * width_;
    p = file_.data() + ((p - file_.data() + 3) & ~size_t(3));
    size_t most = 0, row = 0;
    for (int k = 0; k < count; k++) {
        Profile q;
        q.name = reinterpret_cast<const char *>(p);
        p += 16;
        q.size = u();
        int n = q.size;
        most = std::max(most, size_t(n + 2) * size_t(n + 2) * 8);
        for (auto &g : full) {
            Layer l;
            l.ci = u(); l.co = u();
            l.stride = g.stride; l.size = n; l.out = (n + g.stride - 1) / g.stride;
            l.dw = g.dw; l.pw = g.pw; l.row = g.ci;
            l.db = many(l.ci); l.dm = many(l.ci); l.ds = many(l.ci);
            l.pb = many(l.co); l.pm = many(l.co); l.ps = many(l.co);
            prepare(l);
            n = l.out;
            most = std::max(most, size_t(n + 2) * size_t(n + 2) * size_t(l.co));
            row = std::max(row, size_t(n + 1) * size_t((l.ci + 15) / 16 * 16));
            q.layers.push_back(std::move(l));
        }
        q.bias = many(classes);
        profiles.push_back(std::move(q));
        for (auto &l : profiles.back().layers) { l.dwa = align(l.dwn); l.pwa = align(l.pwn); }
    }
    a_.resize(most + 64);
    b_.resize(most + 64);
    for (auto &v : line_) v.assign(row + 64, -128);
    if (threads > 1) pool_ = new Pool;
}

Engine::~Engine() { delete pool_; }

int Engine::find(const std::string &name) const {
    for (size_t i = 0; i < profiles.size(); i++)
        if (profiles[i].name == name) return int(i);
    return -1;
}

void Engine::prepare(Layer &l) {
    l.dwn.assign(size_t(l.ci) * 9 + 16, 0);
    int8_t *d = const_cast<int8_t *>(align(l.dwn));
    l.dbn = l.db;
    for (int c = 0; c < l.ci; c++)
        for (int k = 0; k < 9; k++) {
            d[(c / 8) * 72 + 8 * k + c % 8] = l.dw[9 * c + k];
            l.dbn[c] += 128 * l.dw[9 * c + k];
        }
    const int len = (l.ci + 15) / 16 * 16;            // a group of eight inputs is filled up with weights of zero
    l.pwn.assign(size_t(l.co) * len + 16, 0);
    int8_t *w = const_cast<int8_t *>(align(l.pwn));
    l.pbn = l.pb;
    for (int o = 0; o < l.co; o++)
        for (int c = 0; c < l.ci; c++) {
            w[(o / 4) * 4 * len + (c / 16) * 64 + (o % 4) * 16 + c % 16] = l.pw[o * l.row + c];
            l.pbn[o] += 128 * l.pw[o * l.row + c];
        }
    for (int c = 0; c < l.ci; c++) l.dmn.push_back(l.dm[c] << (31 - l.ds[c]));
    for (int o = 0; o < l.co; o++) l.pmn.push_back(l.pm[o] << (31 - l.ps[o]));
}

int Engine::classify(const Profile &p, const uint32_t *total, int32_t *sums) const {
    const int c = p.layers.back().co;
    int best = 0;
    for (int k = 0; k < classes; k++) {
        int32_t a = p.bias[k];
        for (int i = 0; i < c; i++) a += fc_[k * width_ + i] * int32_t(total[i]);
        sums[k] = a;
        if (a > sums[best]) best = k;
    }
    return best;
}

// ------------------------------------------------------------------ rows of one layer, NEON
struct Job {
    const Layer *l;
    const int8_t *x;                                  // pixel (0, 0) of the input map; rows of (size + 2) pixels
    int8_t *y;                                        // pixel (0, 0) of the output map
    int pitch, step;                                  // channels per input pixel; distance of the groups (0: every group reads the same channels)
    int8_t *line[2];
    int parts;
};

static void rows(void *arg, int part) {
    const Job &j = *static_cast<const Job *>(arg);
    const Layer &l = *j.l;
    const int m = l.out, across = (l.size + 2) * j.pitch, len = (l.ci + 15) / 16 * 16, down = (m + 2) * l.co;
    int8_t *t = j.line[part];
    for (int v = m * part / j.parts; v < m * (part + 1) / j.parts; v++) {
        const int8_t *x = j.x + v * l.stride * across;
        for (int u = 0; u < m; u++) {
            const int8_t *c = x + u * l.stride * j.pitch;
            const int8_t *const k[9] = {c - across - j.pitch, c - across, c - across + j.pitch, c - j.pitch, c, c + j.pitch, c + across - j.pitch, c + across, c + across + j.pitch};
            for (int g = 0; g < l.ci; g += 8)
                kernel_depthwise(k, g / 8 * j.step, l.dwa + 9 * g, &l.dbn[g], &l.dmn[g], t + u * len + g);
        }
        int8_t *y = j.y + v * down;
        for (int u = 0; u < m; u += 2) {
            const int8_t *a = t + u * len, *b = u + 1 < m ? a + len : a;
            int8_t *y0 = y + u * l.co, *y1 = u + 1 < m ? y0 + l.co : nullptr;
            for (int o = 0; o < l.co; o += 8) {
                int32_t s0[8], s1[8];
                kernel_pointwise(a, b, l.pwa + o * len, len, s0, s1);
                kernel_pointwise(a, b, l.pwa + (o + 4) * len, len, s0 + 4, s1 + 4);
                requantise8(s0, &l.pbn[o], &l.pmn[o], y0 + o);
                if (y1) requantise8(s1, &l.pbn[o], &l.pmn[o], y1 + o);
            }
        }
    }
}

// The border of a map is the number zero, stored as -128.
static void border(int8_t *map, int n, int c) {
    const size_t across = size_t(n + 2) * c;
    std::memset(map, -128, across);
    std::memset(map + (n + 1) * across, -128, across);
    for (int v = 1; v <= n; v++) {
        std::memset(map + v * across, -128, size_t(c));
        std::memset(map + v * across + size_t(n + 1) * c, -128, size_t(c));
    }
}

int Engine::run_neon(const Profile &p, const uint8_t *picture, int32_t *sums, uint8_t *maps) {
    int8_t *x = const_cast<int8_t *>(align(a_)), *y = const_cast<int8_t *>(align(b_));
    int n = p.size, pitch = 8, step = 0;
    border(x, n, 8);
    const int from[8] = {0, colours > 1, colours > 1 ? 2 : 0, 0, colours > 1, colours > 1 ? 2 : 0, 0, colours > 1};
    for (int v = 0; v < n; v++) {                     // one byte per colour -> eight channels: RGBRGBRG, or grey eight times
        int8_t *o = x + ((v + 1) * (n + 2) + 1) * 8;
        for (int u = 0; u < n; u++, picture += colours, o += 8)
            for (int c = 0; c < 8; c++) o[c] = int8_t(picture[from[c]] - 128);
    }
    for (const Layer &l : p.layers) {
        border(y, l.out, l.co);
        Job j{&l, x + ((n + 2) + 1) * pitch, y + ((l.out + 2) + 1) * l.co, pitch, step, {const_cast<int8_t *>(align(line_[0])), const_cast<int8_t *>(align(line_[1]))}, pool_ ? 2 : 1};
        if (pool_) pool_->both(rows, &j);
        else rows(&j, 0);
        std::swap(x, y);
        n = l.out;
        pitch = l.co;
        step = 8;
        if (maps)                                     // without the border, as whole bytes from 0 to 255
            for (int v = 1; v <= n; v++)
                for (const int8_t *a = x + (v * (n + 2) + 1) * pitch, *end = a + n * pitch; a < end; a++) *maps++ = uint8_t(*a + 128);
    }
    uint32_t total[1024] = {0};
    for (int v = 1; v <= n; v++) {
        const int8_t *a = x + (v * (n + 2) + 1) * pitch;
        for (int u = 0; u < n; u++, a += pitch)
            for (int c = 0; c < pitch; c++) total[c] += uint32_t(a[c] + 128);
    }
    return classify(p, total, sums);
}

int Engine::run(int profile, const uint8_t *picture, int32_t *sums, Version v, uint8_t *maps) {
    const Profile &p = profiles.at(size_t(profile));
    if (v == NEON) return run_neon(p, picture, sums, maps);
    std::vector<uint8_t> x(size_t(p.size) * p.size * 8), y, t(1024);
    for (size_t i = 0; i < x.size(); i++) x[i] = picture[i / 8 * colours + i % 8 % colours];
    int groups = 1;
    for (const Layer &l : p.layers) {
        y.resize(size_t(l.out) * l.out * l.co);
        (v == PLAIN ? layer_plain : layer_compiler)(l, x.data(), groups, t.data(), y.data());
        x.swap(y);
        groups = l.co / 8;
    }
    const int c = p.layers.back().co;
    uint32_t total[1024] = {0};
    for (size_t i = 0; i < x.size() && i < size_t(p.layers.back().out) * p.layers.back().out * c; i++) total[i % c] += x[i];
    return classify(p, total, sums);
}

}  // namespace cam
