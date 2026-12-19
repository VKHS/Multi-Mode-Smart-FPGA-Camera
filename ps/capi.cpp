// The engine for Python (ctypes): used by camnet/engine.py.
#include <exception>

#include "engine.h"
#include "frame.h"

extern "C" {
void *cam_open(const char *file, int threads) {
    try {
        return new cam::Engine(file, threads);
    } catch (const std::exception &) {
        return nullptr;
    }
}
void cam_close(void *e) { delete static_cast<cam::Engine *>(e); }
int cam_find(void *e, const char *profile) { return static_cast<cam::Engine *>(e)->find(profile); }
// n pictures one behind the other -> sums [n, classes]
void cam_run(void *e, int profile, const uint8_t *pictures, int n, int32_t *sums, int version) {
    auto *g = static_cast<cam::Engine *>(e);
    const size_t bytes = size_t(g->profiles[profile].size) * g->profiles[profile].size * g->colours;
    for (int i = 0; i < n; i++) g->run(profile, pictures + i * bytes, sums + size_t(i) * g->classes, cam::Version(version));
}
void cam_prepare(const uint8_t *frame, int h, int w, int channels, long row, long pixel, long colour, int size, int colours, uint8_t *out) {
    cam::prepare_frame(frame, h, w, channels, row, pixel, colour, size, colours, out);
}
}
