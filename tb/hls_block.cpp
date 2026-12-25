// The C++ side of hls_block.sv: collects words, knows where a batch ends, calls the accelerator. -DTOP=smart_cam, serial_cam or stream_cam
#include "../hls/types.h"
#include <cstdint>
#include <deque>
#include <vector>
void TOP(hls::stream<axis_t> &s_axis, hls::stream<axis_t> &m_axis);

namespace {
std::vector<uint64_t> batch;                      // words since the last END
std::deque<axis_t> answers;
uint64_t skip = 0;                                // words that belong to the last command
}

extern "C" void hls_clear() {
    batch.clear();
    answers.clear();
    skip = 0;
}

extern "C" void hls_word(unsigned long long w) {
    batch.push_back(w);
    if (skip) {
        skip--;
        return;
    }
    const int op = w & 15, format = w >> 4 & 3;
    const uint64_t n = w >> 32 & 0xFFFF;          // IMAGE: words of the feature memory, two pixels each
    skip = op == 1 ? w >> 32 & 0xFFFFFF : op == 2 ? format == 2 ? 2 * n : n / 4 * (format == 1 ? 3 : 1) : op == 3 ? 3 : 0;
    if (op != 5) return;
    hls::stream<axis_t> in, out;
    for (uint64_t v : batch) in.write(axis(v, false));
    batch.clear();
    while (!in.empty()) TOP(in, out);
    while (!out.empty()) answers.push_back(out.read());
}

extern "C" int hls_answer(unsigned long long *w) {
    if (answers.empty()) return 0;
    const axis_t a = answers.front();
    answers.pop_front();
    *w = a.data;
    return a.last ? 3 : 1;
}
