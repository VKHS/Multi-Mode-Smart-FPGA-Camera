// From a frame of the camera to the picture that a network reads, in whole numbers, so the result is the one of camnet/data.py on every machine:
//
//   prepare_frame   the middle square, grey if wanted, averaged down to size x size, brighter if the frame is dark
//   cut_out         a digit on paper or a garment on a dark ground, wherever it lies and however large it is, as the datasets show it
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace cam {

// One row of n pixels in grey: (77 R + 150 G + 29 B) / 256, eight pixels at a time. p is the lowest address of the row; `step` bytes lie between two pixels,
// `to` between two colours. Never inlined, because GCC gives up on the first loop where it knows less about n and the addresses.
__attribute__((noinline)) inline void grey_row(const uint8_t *__restrict__ p, int n, int channels, long step, long to, uint8_t *__restrict__ l) {
    if (channels == 3 && step == 3 && std::labs(to) == 1) {
        const uint16_t a = to > 0 ? 77 : 29, b = 150, d = to > 0 ? 29 : 77;
        for (int c = 0; c < n; c++) l[c] = uint8_t(uint16_t(a * p[3 * c] + b * p[3 * c + 1] + d * p[3 * c + 2]) >> 8);
    } else if (channels == 3) {
        for (int c = 0; c < n; c++) l[c] = uint8_t((77 * p[c * step] + 150 * p[c * step + to] + 29 * p[c * step + 2 * to]) >> 8);
    } else {
        for (int c = 0; c < n; c++) l[c] = p[c * step];
    }
}

// Where the pixels are. frame: first byte of the first pixel; steps in bytes to the next row, pixel and colour (a step of -1 between the colours is OpenCV's
// order B G R read as R G B); 1 or 3 channels.
struct View {
    const uint8_t *frame;
    int h, w, channels;
    long row, pixel, colour;
    View square(int s) const { return {frame + (h - s) / 2 * row + (w - s) / 2 * pixel, s, s, channels, row, pixel, colour}; }        // the middle
    bool tight() const { return channels == 3 && pixel == 3 && std::labs(colour) == 1; }
    const uint8_t *line(int i) const { return (tight() && colour < 0 ? frame + 2 * colour : frame) + i * row; }                      // lowest address of a row
    void grey(int i, uint8_t *l) const { grey_row(line(i), w, channels, pixel, colour, l); }
};

// Output pixel j covers [j s, (j + 1) s) on a line where every input pixel is `size` long. gain: brightness in 1/256; it is applied to the exact sums, so
// there is only one rounding.
inline void prepare_frame(View v, int size, int colours, uint8_t *out, int gain = 256) {
    const int s = std::min(v.h, v.w), k = v.channels == 3 && colours == 3 ? 3 : 1, n = s * k;
    v = v.square(s);
    std::vector<uint8_t> line(n + 16);                                    // one row of the square: s grey or 3 s colour bytes
    std::vector<uint32_t> sum(n + 16);                                    // sums over the rows of one output row
    const uint32_t area = uint32_t(s) * uint32_t(s);
    for (int j = 0; j < size; j++) {
        std::fill(sum.begin(), sum.end(), 0u);
        for (int i = j * s / size; i < s && i * size < (j + 1) * s; i++) {
            const uint16_t part = uint16_t(std::min((i + 1) * size, (j + 1) * s) - std::max(i * size, j * s));
            const uint8_t *__restrict__ x = line.data();
            if (k == 1) v.grey(i, line.data());
            else if (v.tight()) x = v.line(i);                            // no copy
            else for (int c = 0; c < s; c++) for (int q = 0; q < 3; q++) line[3 * c + q] = v.frame[i * v.row + c * v.pixel + q * v.colour];
            uint32_t *__restrict__ a = sum.data();
            for (int c = 0; c < n; c++) a[c] += uint16_t(x[c] * part);    // 255 * 64 fits into 16 bits
        }
        const bool swap = k == 3 && v.tight() && v.colour < 0;
        for (int o = 0; o < size; o++)
            for (int q = 0; q < k; q++) {
                uint32_t t = 0;
                const uint32_t *a = sum.data() + (swap ? 2 - q : q);
                for (int c = o * s / size; c < s && c * size < (o + 1) * s; c++)
                    t += a[k * c] * uint32_t(std::min((c + 1) * size, (o + 1) * s) - std::max(c * size, o * s));
                const uint8_t y = gain == 256 ? uint8_t((t + area / 2) / area) : uint8_t(std::min<uint64_t>(255, (uint64_t(t) * uint32_t(gain) + 128ull * area) / (256ull * area)));
                uint8_t *to = out + (j * size + o) * colours;
                if (colours == k) to[q] = y;
                else to[0] = to[1] = to[2] = y;                           // a grey frame for a network that wants colours
            }
    }
}

// The k-th smallest value of a histogram.
inline int nth(const int *count, int k) {
    int v = 0;
    for (int c = count[0]; c <= k; c += count[++v]) {}
    return v;
}

// First and last position of the stretch of ones that is closest to the middle; gaps up to `gap` belong to it. False: there is no one at all.
inline bool nearest_run(const std::vector<int> &count, int gap, int &first, int &last) {
    const int n = int(count.size());
    double best = 0;
    bool found = false;
    int a = -1, b = -1;
    auto end = [&] {
        const double d = std::max({a - n / 2.0, n / 2.0 - b, 0.0});
        if (!found || d < best || (d == best && b - a > last - first)) best = d, first = a, last = b, found = true;
    };
    for (int i = 0; i < n; i++)
        if (count[i] >= 2) {                                              // two pixels at least: a single one is noise
            if (a >= 0 && i - b > gap) end(), a = i;
            if (a < 0) a = i;
            b = i;
        }
    if (a >= 0) end();
    return found;
}

// Returns the side of the square picture in `out`. camnet/data.py says what is done and why.
inline int cut_out(View v, bool digit, std::vector<uint8_t> &out) {
    const int s = std::min(v.h, v.w), f = std::max(1, s / 160), n = s / f, d = f * f;
    v = v.square(n * f);
    std::vector<uint8_t> line(n * f + 16), x(size_t(n) * n), mean(size_t(255 * d + d / 2 + 1));
    for (int i = 0, q = 0, r = 0; i < int(mean.size()); i++) {            // a table in the place of a division: the Cortex-A9 has none for whole numbers
        mean[i] = uint8_t(q);
        if (++r == d) r = 0, q++;
    }
    std::vector<uint16_t> down(n * f);                                    // f rows added up, many pixels at a time; then f neighbours of the sum
    for (int j = 0; j < n; j++) {
        std::fill(down.begin(), down.end(), uint16_t(0));
        for (int i = 0; i < f; i++) {
            v.grey(j * f + i, line.data());
            const uint8_t *__restrict__ l = line.data();
            uint16_t *__restrict__ a = down.data();
            for (int c = 0; c < n * f; c++) a[c] += l[c];
        }
        const uint16_t *a = down.data();
        for (int c = 0; c < n; c++) {
            uint32_t t = d / 2;
            for (int k = 0; k < f; k++) t += *a++;
            x[size_t(j) * n + c] = mean[t];
        }
    }

    int count[528] = {};
    for (int i = 0; i < n; i++) count[x[i]]++, count[x[size_t(n - 1) * n + i]]++, count[x[size_t(i) * n]]++, count[x[size_t(i) * n + n - 1]]++;
    int middle = nth(count, 2 * n);                                       // the edge of the picture: paper or belt
    if (middle > 127) {
        for (uint8_t &p : x) p = uint8_t(255 - p);
        middle = 255 - middle;
    }

    std::vector<int16_t> y(x.size());
    if (digit) {
        const int b = n / 8;
        int g[10][10], low[8][8];
        for (int j = 0; j < 8; j++)
            for (int i = 0; i < 8; i++) {
                std::fill(count, count + 256, 0);
                for (int r = j * b; r < (j + 1) * b; r++) for (int c = i * b; c < (i + 1) * b; c++) count[x[size_t(r) * n + c]]++;
                g[j + 1][i + 1] = nth(count, b * b / 3);
            }
        for (int i = 1; i < 9; i++) g[0][i] = g[1][i], g[9][i] = g[8][i];
        for (int j = 0; j < 10; j++) g[j][0] = g[j][1], g[j][9] = g[j][8];
        for (int j = 0; j < 8; j++) for (int i = 0; i < 8; i++) {
            low[j][i] = 255;
            for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) low[j][i] = std::min(low[j][i], g[j + r][i + c]);
        }
        std::vector<int> k(n), w(n), across(size_t(8) * n), ground(n);
        for (int i = 0; i < n; i++) {
            const int t = std::min(std::max(2 * i + 1 - b, 0), 14 * b);
            k[i] = std::min(t / (2 * b), 6);
            w[i] = (t - 2 * b * k[i]) * 256 / (2 * b);
        }
        for (int j = 0; j < 8; j++) for (int i = 0; i < n; i++) across[size_t(j) * n + i] = low[j][k[i]] * (256 - w[i]) + low[j][k[i] + 1] * w[i];
        for (int j = 0; j < n; j++) {
            const int *a = &across[size_t(k[j]) * n], *c = a + n, e = w[j];
            for (int i = 0; i < n; i++) y[size_t(j) * n + i] = int16_t(x[size_t(j) * n + i] - ((a[i] * (256 - e) + c[i] * e) >> 16) - 8);
        }
    } else {
        for (size_t i = 0; i < x.size(); i++) y[i] = int16_t(x[i] - middle - 10);
    }

    std::fill(count, count + 528, 0);
    for (int16_t p : y) count[p + 265]++;
    const int top = std::max(20, nth(count, n * n - std::max(1, n * n / 737)) - 265);
    uint16_t z[256];
    bool ink[256];
    for (int i = 0; i < 256; i++) {
        int t = std::min(256, i * 256 / top);
        ink[i] = t > (digit ? 90 : 26);
        if (digit) t = t <= 64 ? 0 : std::min(256, (t - 64) * 256 / 141);
        z[i] = uint16_t(t);
    }
    auto at = [&](int r, int c) { return std::max<int>(0, y[size_t(r) * n + c]); };

    std::vector<int> columns(n, 0), rows(n, 0);
    int r0 = 0, r1 = -1, c0 = 0, c1 = -1;
    for (int r = 0; r < n; r++) for (int c = 0; c < n; c++) columns[c] += ink[at(r, c)];
    bool found = nearest_run(columns, n / 16, c0, c1);
    if (found) {
        for (int r = 0; r < n; r++) for (int c = c0; c <= c1; c++) rows[r] += ink[at(r, c)];
        found = nearest_run(rows, n / 8, r0, r1);
    }
    if (found) {
        std::fill(columns.begin(), columns.end(), 0);
        for (int r = r0; r <= r1; r++) for (int c = 0; c < n; c++) columns[c] += ink[at(r, c)];
        nearest_run(columns, n / 16, c0, c1);
    }
    if (!found || std::max(r1 - r0, c1 - c0) < n / 12) {                  // nothing there
        out.resize(x.size());
        for (int r = 0; r < n; r++) for (int c = 0; c < n; c++) out[size_t(r) * n + c] = uint8_t(z[at(r, c)] * 255 >> 8);
        return n;
    }
    const int h = r1 - r0 + 1, w = c1 - c0 + 1, side = int(std::floor(std::max(h, w) * 32.0 / (digit ? 20.5 : 28.0) + 0.5));
    double my = (h - 1) / 2.0, mx = (w - 1) / 2.0;
    if (digit) {
        int64_t all = 0, down = 0, right = 0;
        for (int r = 0; r < h; r++) for (int c = 0; c < w; c++) {
            const int t = z[at(r0 + r, c0 + c)];
            all += t, down += int64_t(t) * r, right += int64_t(t) * c;
        }
        if (all) my = double(down) / double(all), mx = double(right) / double(all);
    }
    const int ty = std::min(std::max(0, int(std::floor((side - 1) / 2.0 - my + 0.5))), side - h), tx = std::min(std::max(0, int(std::floor((side - 1) / 2.0 - mx + 0.5))), side - w);
    out.assign(size_t(side) * side, 0);
    for (int r = 0; r < h; r++) for (int c = 0; c < w; c++) out[size_t(ty + r) * side + tx + c] = uint8_t(z[at(r0 + r, c0 + c)] * 255 >> 8);
    return side;
}

}  // namespace cam
