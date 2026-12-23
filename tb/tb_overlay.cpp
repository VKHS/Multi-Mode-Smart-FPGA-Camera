// The overlay as a process: this program plays the processing system on the pins of the PS7 block. The board driver
// (pynq/smartcam.py) sends register accesses through stdin, the DRAM is a file that both sides map into memory.
//
//   tb_overlay dram.bin base [--latency N] [--duty D] [--poll N] [--seed S]
//     latency  clocks from a read request to its first beat
//     duty     probability that the memory moves a beat, or takes a request, in a given clock
//     poll     clocks between two status reads of the waiting processor
//
//   commands (64-bit words): 1 address value    write a register
//                            2 address          read a register; reply: value. A status read of a channel at work is
//                                               repeated every `poll` clocks until the channel is idle, or until nothing has
//                                               moved on the bus for 2^17 clocks.
//                            3 n                let n clocks pass
//                            4                  reply: clocks so far, words read, words written, protocol errors
//                            5 key value        change the memory system from now on, to see what the driver makes of it:
//                                                 1 width of the data port, 64 or 32 bits (a setting of the processing system that no bitstream changes)
//                                                 2 the n-th word read from now on comes with an error        3 the n-th burst written is refused
//                                                 4 the memory does not move for n clocks                      5 latency      6 duty in thousandths
//                                                 7 clocks without traffic after which a status read gives up
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>

#include "Vtop.h"
#include "Vtop___024root.h"
#include "verilated.h"

#define PS(name) top->rootp->cam_overlay__DOT__u_ps7__DOT__##name

double sc_time_stamp() { return 0; }

static Vtop *top;
static uint8_t *dram;
static uint64_t base, size_, now = 0, moved = 0, rd_words = 0, wr_words = 0, errors = 0;
static int latency = 40, poll = 500, width = 64;
static uint64_t bad_read = 0, bad_write = 0, asleep = 0, silence = 1 << 17;
static double duty = 1;
static std::mt19937 rng(1);
static std::uniform_real_distribution<double> uni(0, 1);
static bool chance() { return now >= asleep && (duty >= 1 || uni(rng) < duty); }

static void fail(const char *what) {
    if (errors++ < 10) std::fprintf(stderr, "protocol, clock %llu: %s\n", (unsigned long long)now, what);
}

struct Burst { uint64_t address, ready; int beats, answer; };        // answer: 0 good, 2 error of the memory, 3 no memory at this address
static std::deque<Burst> reads, writes, answers;
static bool ar_wait = false, aw_wait = false, w_wait = false;
static uint64_t ar_held, aw_held, w_held;

static bool outside(uint64_t a) { return a < base || a + 8 > base + size_; }

// One beat of the port. With 32 bits it moves only the lower half of a word, and the addresses advance by four bytes.
static uint64_t beat_in(uint64_t a) {
    if (outside(a)) return 0x5555555555555555ULL;
    uint64_t v = 0;
    std::memcpy(&v, dram + (a - base), size_t(width / 8));
    return width == 64 ? v : v | 0x55555555ULL << 32;
}

static void beat_out(uint64_t a, uint64_t v) {
    if (!outside(a)) std::memcpy(dram + (a - base), &v, size_t(width / 8));
}

static void check(uint64_t a, int beats) {
    if (a & 7) fail("address not a multiple of 8");
    if ((a >> 12) != ((a + 8 * beats - 1) >> 12)) fail("burst crosses a 4 KB boundary");
    if (outside(a)) fail("address outside the buffers");
}

// One clock of the high-performance port, then the rising edge. The inputs of the logic change right after the edge.
static void tick() {
    top->eval();
    // what is transferred at this edge
    const bool ar = PS(h_arvalid) && PS(hp_arready), r = PS(hp_rvalid) && PS(h_rready);
    const bool aw = PS(h_awvalid) && PS(hp_awready), w = PS(h_wvalid) && PS(hp_wready), b = PS(hp_bvalid) && PS(h_bready);
    const uint64_t arq = uint64_t(PS(h_araddr)) << 4 | PS(h_arlen), awq = uint64_t(PS(h_awaddr)) << 4 | PS(h_awlen), wq = PS(h_wdata);
    if (ar_wait && (!PS(h_arvalid) || arq != ar_held)) fail("read request changed while waiting");
    if (aw_wait && (!PS(h_awvalid) || awq != aw_held)) fail("write request changed while waiting");
    if (w_wait && (!PS(h_wvalid) || wq != w_held)) fail("write data changed while waiting");
    ar_wait = PS(h_arvalid) && !ar; ar_held = arq;
    aw_wait = PS(h_awvalid) && !aw; aw_held = awq;
    w_wait = PS(h_wvalid) && !w; w_held = wq;
    if ((PS(h_arvalid) || PS(h_awvalid)) && !PS(h_fixed)) fail("a constant of the port is wrong");
    if (ar) { check(PS(h_araddr), PS(h_arlen) + 1); reads.push_back({PS(h_araddr), now + latency, int(PS(h_arlen)) + 1, outside(PS(h_araddr)) ? 3 : 0}); }
    if (aw) { check(PS(h_awaddr), PS(h_awlen) + 1); writes.push_back({PS(h_awaddr), 0, int(PS(h_awlen)) + 1, outside(PS(h_awaddr)) ? 3 : 0}); }
    if (w) {
        if (writes.empty()) fail("write data without request");
        else {
            Burst &q = writes.front();
            beat_out(q.address, wq);
            wr_words++;
            q.address += uint64_t(width / 8);
            if (bool(PS(h_wlast)) != (q.beats == 1)) fail("WLAST at the wrong beat");
            if (--q.beats == 0) {
                if (bad_write && --bad_write == 0) q.answer = 2;
                answers.push_back({0, now + latency / 2, 0, q.answer});
                writes.pop_front();
            }
        }
    }
    if (r) {
        rd_words++;
        reads.front().address += uint64_t(width / 8);
        if (--reads.front().beats == 0) reads.pop_front();
    }
    if (b) answers.pop_front();
    if (r || w) moved = now;
    PS(fclk) = 1;
    top->eval();
    now++;
    // new inputs; a valid that was not taken stays
    if (!(PS(hp_rvalid) && !r)) {
        const bool v = !reads.empty() && reads.front().ready <= now && chance();
        PS(hp_rvalid) = v;
        PS(hp_rdata) = v ? beat_in(reads.front().address) : 0x5555555555555555ULL;
        PS(hp_rresp) = v ? uint8_t(reads.front().answer) : 0;
        if (v && bad_read && --bad_read == 0) { PS(hp_rresp) = 2; PS(hp_rdata) = ~PS(hp_rdata); }
    }
    if (!(PS(hp_bvalid) && !b)) {
        PS(hp_bvalid) = !answers.empty() && answers.front().ready <= now && now >= asleep;
        PS(hp_bresp) = PS(hp_bvalid) ? uint8_t(answers.front().answer) : 0;
    }
    PS(hp_arready) = reads.size() < 8 && chance();
    PS(hp_awready) = writes.size() < 8 && chance();
    PS(hp_wready) = !writes.empty() && chance();
    top->eval();
    PS(fclk) = 0;
    top->eval();
}

template <class F> static void until(F done, const char *what) {
    for (int i = 0; !done(); i++) {
        if (i > 100000) { std::fprintf(stderr, "no answer: %s\n", what); std::exit(1); }
        tick();
    }
}

static void reg_write(uint32_t address, uint32_t value) {
    static int id = 0;
    PS(awaddr) = address; PS(awid) = ++id & 0xFFF; PS(awvalid) = 1;
    PS(wdata) = value; PS(wlast) = 1; PS(wvalid) = 1; PS(bready) = 1;
    bool a = false, w = false;
    for (int i = 0; !a || !w; i++) {
        top->eval();
        const bool ta = PS(awvalid) && PS(o_awready), tw = PS(wvalid) && PS(o_wready);
        tick();
        if (ta) { a = true; PS(awvalid) = 0; }
        if (tw) { w = true; PS(wvalid) = 0; }
        if (i > 1000) { std::fprintf(stderr, "register write not accepted\n"); std::exit(1); }
    }
    until([] { top->eval(); return bool(PS(o_bvalid)); }, "write response");
    if (PS(o_bid) != (id & 0xFFF) || PS(o_resp)) fail("write response");
    tick();
    PS(bready) = 0;
}

static uint32_t reg_read(uint32_t address) {
    static int id = 0x800;
    PS(araddr) = address; PS(arid) = ++id & 0xFFF; PS(arlen) = 0; PS(arvalid) = 1; PS(rready) = 1;
    until([] { top->eval(); return bool(PS(o_arready)); }, "read address");
    tick();
    PS(arvalid) = 0;
    until([] { top->eval(); return bool(PS(o_rvalid)); }, "read data");
    const uint32_t v = PS(o_rdata);
    if (PS(o_rid) != (id & 0xFFF) || !PS(o_rlast) || PS(o_resp)) fail("read response");
    tick();
    PS(rready) = 0;
    return v;
}

int main(int argc, char **argv) {
    if (argc < 3) { std::puts("usage: tb_overlay dram.bin base"); return 2; }
    const int fd = open(argv[1], O_RDWR);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { std::puts("cannot open the memory file"); return 2; }
    size_ = uint64_t(st.st_size);
    dram = static_cast<uint8_t *>(mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    base = std::strtoull(argv[2], nullptr, 0);
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--latency")) latency = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--duty")) duty = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--poll")) poll = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--seed")) rng.seed(unsigned(std::atoi(argv[i + 1])));
    }
    top = new Vtop;
    for (int i = 0; i < 20; i++) tick();
    PS(fresetn) = 1;
    for (int i = 0; i < 40; i++) tick();
    uint64_t op, a, v;
    auto get = [&](uint64_t &x) { if (std::fread(&x, 8, 1, stdin) != 1) std::exit(1); };
    while (std::fread(&op, 8, 1, stdin) == 1) {
        if (op == 1) {
            get(a), get(v);
            reg_write(uint32_t(a), uint32_t(v));
        } else if (op == 2) {
            get(a);
            v = reg_read(uint32_t(a));
            if ((a & 0xFF) == 0x04 || (a & 0xFF) == 0x34)
                for (const uint64_t start = now; !(v & 0x73) && now - std::max(start, moved) < silence;) {
                    for (int i = 0; i < poll; i++) tick();
                    v = reg_read(uint32_t(a));
                }
            std::fwrite(&v, 8, 1, stdout);
        } else if (op == 3) {
            get(a);
            for (uint64_t i = 0; i < a; i++) tick();
        } else if (op == 4) {
            const uint64_t out[4] = {now, rd_words, wr_words, errors};
            std::fwrite(out, 8, 4, stdout);
        } else if (op == 5) {
            get(a), get(v);
            if (a == 1) width = int(v);
            else if (a == 2) bad_read = v;
            else if (a == 3) bad_write = v;
            else if (a == 4) asleep = now + v;
            else if (a == 5) latency = int(v);
            else if (a == 6) duty = double(v) / 1000;
            else if (a == 7) silence = v;
        }
        std::fflush(stdout);
    }
    top->final();
    return errors != 0;
}
