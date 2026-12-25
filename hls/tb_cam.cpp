// Test bench of all three designs, for C simulation and co-simulation: reads words, calls the accelerator until all are used, writes the answers.
//   tb <in> <out> [<expected>]     in: words of 64 bits, the last one is the number of answers; out: (word, last) pairs, as from tb/tb_core.cpp;
//                                  expected: the pairs that have to come out
// -DTOP=... chooses the design: smart_cam (the default), serial_cam or stream_cam.
#include "types.h"
#include <cstdio>
#include <vector>
#ifndef TOP
#define TOP smart_cam
#endif
void TOP(hls::stream<axis_t> &in, hls::stream<axis_t> &out);
#if !defined(__SYNTHESIS__)
extern long iterations, starts;
#endif

static std::vector<uint64_t> words_of(const char *name) {
    std::vector<uint64_t> w;
    if (FILE *f = std::fopen(name, "rb")) {
        uint64_t v;
        while (std::fread(&v, 8, 1, f) == 1) w.push_back(v);
        std::fclose(f);
    }
    return w;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    std::vector<uint64_t> words = words_of(argv[1]), got;
    if (words.empty()) return 2;
    uint64_t wanted = words.back(), answers = 0;
    words.pop_back();
    hls::stream<axis_t> in, out;
    for (uint64_t w : words) in.write(axis(w, false));
    while (!in.empty()) {
        TOP(in, out);
        while (!out.empty()) {
            const axis_t a = out.read();
            got.push_back(uint64_t(a.data));
            got.push_back(uint64_t(a.last));
            answers += got.back();
        }
    }
    if (FILE *f = std::fopen(argv[2], "wb")) {
        std::fwrite(got.data(), 8, got.size(), f);
        std::fclose(f);
    }
#if !defined(__SYNTHESIS__)
    std::printf("%ld iterations, %ld starts of a pipeline\n", iterations, starts);
#endif
    if (argc > 3) {
        const bool right = got == words_of(argv[3]);
        std::printf("%d words, %s\n", int(got.size() / 2), right ? "all as expected" : "NOT as expected");
        if (!right) return 1;
    }
    return answers == wanted ? 0 : 1;
}
