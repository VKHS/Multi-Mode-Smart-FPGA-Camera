// camps model.bin profile pictures.raw [--count N] [--threads T] [--version plain|compiler|neon] [--repeat R] [--sums file]
// Classifies raw pictures (size x size x colours bytes each) and prints the best classes and the time per picture.
//
// camps prepare frame.raw height width channels size colours out.raw [repeat]
// Cuts and scales one frame of a camera (frame.h).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "engine.h"
#include "frame.h"

static int prepare(char **a, int repeat) {
    const int h = std::atoi(a[1]), w = std::atoi(a[2]), c = std::atoi(a[3]), size = std::atoi(a[4]), colours = std::atoi(a[5]);
    std::vector<uint8_t> frame(size_t(h) * w * c), out(size_t(size) * size * colours);
    FILE *f = std::fopen(a[0], "rb");
    if (!f || std::fread(frame.data(), 1, frame.size(), f) != frame.size()) { std::puts("cannot read the frame"); return 2; }
    std::fclose(f);
    for (int r = 0; r < repeat; r++) cam::prepare_frame({frame.data(), h, w, c, long(w) * c, c, 1}, size, colours, out.data());
    f = std::fopen(a[6], "wb");
    std::fwrite(out.data(), 1, out.size(), f);
    std::fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 9 && !std::strcmp(argv[1], "prepare")) return prepare(argv + 2, argc > 9 ? std::atoi(argv[9]) : 1);
    if (argc < 4) {
        std::puts("usage: camps model.bin profile pictures.raw [--count N] [--threads T] [--version plain|compiler|neon] [--repeat R] [--sums file]");
        return 2;
    }
    int count = 1, threads = 1, repeat = 1;
    cam::Version version = cam::NEON;
    const char *out = nullptr;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--count")) count = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--repeat")) repeat = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--sums")) out = argv[i + 1];
        else if (!std::strcmp(argv[i], "--version")) version = !std::strcmp(argv[i + 1], "plain") ? cam::PLAIN : !std::strcmp(argv[i + 1], "compiler") ? cam::COMPILER : cam::NEON;
    }
    cam::Engine e(argv[1], threads);
    const int p = e.find(argv[2]);
    if (p < 0) { std::puts("no such profile"); return 2; }
    const size_t bytes = size_t(e.profiles[p].size) * e.profiles[p].size * e.colours;
    std::vector<uint8_t> x(bytes * size_t(count));
    FILE *f = std::fopen(argv[3], "rb");
    if (!f || std::fread(x.data(), 1, x.size(), f) != x.size()) { std::puts("cannot read the pictures"); return 2; }
    std::fclose(f);
    std::vector<int32_t> sums(size_t(count) * e.classes);
    const auto t = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; r++)
        for (int i = 0; i < count; i++) {
            const int best = e.run(p, x.data() + i * bytes, sums.data() + size_t(i) * e.classes, version);
            if (r == 0 && i < 16) std::printf("%d ", best);
        }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    std::printf("\n%.3f ms per picture\n", 1e3 * s / repeat / (count ? count : 1));
    if (out) {
        FILE *g = std::fopen(out, "wb");
        std::fwrite(sums.data(), 4, sums.size(), g);
        std::fclose(g);
    }
    return 0;
}
