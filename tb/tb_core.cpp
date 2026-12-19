// An accelerator alone (cam_core, cam_serial or cam_stream): a file of 64-bit words goes in, the answer comes out. Both streams can be interrupted at random.
//
//   tb_core in.bin out.bin [--gap P] [--block P] [--seed S]
//     gap     probability that the source has no word in a clock
//     block   probability that the sink takes no word in a clock
//
// out.bin: every answered word, followed by one word with its TLAST. The last line on the screen: clocks, words in, words out.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "Vtop.h"
#include "verilated.h"

double sc_time_stamp() { return 0; }

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    double gap = 0, block = 0;
    std::mt19937 rng(1);
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--gap")) gap = std::atof(argv[i + 1]);
        if (!std::strcmp(argv[i], "--block")) block = std::atof(argv[i + 1]);
        if (!std::strcmp(argv[i], "--seed")) rng.seed(unsigned(std::atoi(argv[i + 1])));
    }
    std::uniform_real_distribution<double> uni(0, 1);
    std::vector<uint64_t> in, out;
    if (FILE *f = std::fopen(argv[1], "rb")) {
        uint64_t v;
        while (std::fread(&v, 8, 1, f) == 1) in.push_back(v);
        std::fclose(f);
    }
    uint64_t ends = 0, got = 0;                       // one answer with TLAST per END command; the caller says how many in the last word of the file
    const uint64_t want = in.back();
    in.pop_back();
    auto *top = new Vtop;
    auto edge = [&] { top->clk = 1; top->eval(); top->clk = 0; top->eval(); };
    top->clk = 0; top->rst = 1; top->s_tvalid = 0; top->m_tready = 0;
    top->eval();
    for (int i = 0; i < 8; i++) edge();
    top->rst = 0;
    size_t at = 0;
    uint64_t now = 0, moved = 0;
    bool valid = false, held = false;
    uint64_t last = 0;
    while (ends < want) {
        if (!valid) valid = at < in.size() && (gap <= 0 || uni(rng) >= gap);
        top->s_tvalid = valid;
        top->s_tdata = valid ? in[at] : 0x5A5A5A5A5A5A5A5AULL;
        top->m_tready = block <= 0 || uni(rng) >= block;
        top->eval();
        if (held && (!top->m_tvalid || top->m_tdata != last)) { std::printf("the answer changed while it was waiting, clock %llu\n", (unsigned long long)now); return 1; }
        const bool take = valid && top->s_tready, give = top->m_tvalid && top->m_tready;
        held = top->m_tvalid && !top->m_tready;
        last = top->m_tdata;
        if (give) { out.push_back(top->m_tdata); out.push_back(top->m_tlast); ends += top->m_tlast; got++; }
        if (take || give) moved = now;
        edge();
        now++;
        if (take) { at++; valid = false; }
        if (now - moved > 20000000) { std::printf("nothing moves any more: state %d, %zu of %zu words in, %llu out\n", int(top->o_state), at, in.size(), (unsigned long long)got); break; }
    }
    if (FILE *f = std::fopen(argv[2], "wb")) { std::fwrite(out.data(), 8, out.size(), f); std::fclose(f); }
    std::printf("%llu clocks, %zu words in, %llu words out\n", (unsigned long long)now, at, (unsigned long long)got);
    top->final();
    return ends < want;
}
