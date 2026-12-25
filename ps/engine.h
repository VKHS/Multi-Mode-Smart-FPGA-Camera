// Image classification on the processor alone: the integer network of camnet/integers.py on the two Cortex-A9 cores.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace cam {

// How the arithmetic is written. All versions compute the same numbers.
enum Version {
    PLAIN = 0,       // the loops of a textbook, one number at a time
    COMPILER = 1,    // the same source, vectorised by the compiler
    NEON = 2         // written for the Cortex-A9: kernels.h
};

struct Layer {
    int ci, co, stride, size, out;                    // channels, stride, side of the input and of the output map
    const int8_t *dw, *pw;                            // weights at full width: [ci, 9], [co, row]
    int row;                                          // inputs of the full width
    std::vector<int32_t> db, dm, ds, pb, pm, ps;      // offset, multiplier, shift of both steps
    // prepared for NEON: activations are stored as x - 128, so the offsets contain 128 times the sum of the weights
    std::vector<int8_t> dwn, pwn;                     // [ci / 8, 9, 8]; [co / 4, inputs / 16, 4, 16]
    std::vector<int32_t> dbn, pbn;
    std::vector<int32_t> dmn, pmn;                    // multiplier * 2^(31 - shift)
    const int8_t *dwa, *pwa;                          // aligned starts
};

struct Profile {
    std::string name;
    int size;
    std::vector<Layer> layers;
    std::vector<int32_t> bias;
};

struct Pool;                                          // the second core

class Engine {
public:
    Engine(std::vector<uint8_t> file, int threads);   // the bytes of a model file: camnet/export_ps.py
    Engine(const char *path, int threads);
    ~Engine();
    int find(const std::string &name) const;          // -1: no such profile
    // picture: size x size x colours bytes; sums: one number per class. Returns the best class. maps: room for the map of every layer, if somebody wants to
    // see them (NEON only)
    int run(int profile, const uint8_t *picture, int32_t *sums, Version v = NEON, uint8_t *maps = nullptr);
    std::vector<Profile> profiles;
    int colours = 0, classes = 0;

private:
    std::vector<uint8_t> file_;
    const int8_t *fc_ = nullptr;
    int width_ = 0;                                   // channels in front of the classifier at full width
    std::vector<int8_t> a_, b_;                       // two maps with a border of one pixel
    std::vector<int8_t> line_[2];                     // one row between the two steps, per thread
    Pool *pool_ = nullptr;
    void prepare(Layer &l);
    int classify(const Profile &p, const uint32_t *total, int32_t *sums) const;
    int run_neon(const Profile &p, const uint8_t *picture, int32_t *sums, uint8_t *maps);
};

}  // namespace cam
