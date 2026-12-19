// Test bench for C simulation and co-simulation: reads words, calls the engine once per END, writes the answers.
//   tb <in> <out>     in: words of 64 bits, the last one is the number of answers; out: (word, last) pairs, as from tb/tb_core.cpp
#include "smart_cam.h"
#include <cstdio>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    std::vector<uint64_t> words;
    if (FILE *f = std::fopen(argv[1], "rb")) {
        uint64_t w;
        while (std::fread(&w, 8, 1, f) == 1) words.push_back(w);
        std::fclose(f);
    }
    if (words.empty()) return 2;
    const uint64_t answers = words.back();
    words.pop_back();
    hls::stream<axis_t> in, out;
    for (uint64_t w : words) in.write(axis(w, false));
    FILE *f = std::fopen(argv[2], "wb");
    for (uint64_t k = 0; k < answers; k++) {
        smart_cam(in, out);
        while (!out.empty()) {
            const axis_t a = out.read();
            const uint64_t v[2] = {uint64_t(a.data), uint64_t(a.last)};
            std::fwrite(v, 8, 2, f);
        }
    }
    std::fclose(f);
#if !defined(__SYNTHESIS__)
    std::printf("%ld iterations\n", iterations);
#endif
    return in.empty() ? 0 : 1;
}
