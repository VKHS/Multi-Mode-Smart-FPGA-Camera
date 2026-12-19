// From a frame of the camera to the picture that a network reads: the middle square, grey if wanted, averaged down to size x size. Whole numbers, so
// the result is the one of camnet/data.py on every machine: output pixel j covers [j s, (j + 1) s) on a line where every input pixel is `size` long.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace cam {

// frame: first byte of the first pixel; steps in bytes to the next row, pixel and colour (a step of -1 between the colours is OpenCV's order B G R read
// as R G B). channels: 1 or 3 in the frame, colours: 1 or 3 in the result.
inline void prepare_frame(const uint8_t *frame, int h, int w, int channels, long row, long pixel, long colour, int size, int colours, uint8_t *out) {
    const int s = std::min(h, w), k = channels == 3 && colours == 3 ? 3 : 1;
    frame += (h - s) / 2 * row + (w - s) / 2 * pixel;
    const bool tight = channels == 3 && pixel == 3 && std::labs(colour) == 1;
    const uint8_t *first = colour < 0 ? frame + 2 * colour : frame;       // lowest address of a pixel
    const int n = s * k;
    std::vector<uint8_t> line(n + 16);                                    // one row of the square: s grey or 3 s colour bytes
    std::vector<uint32_t> sum(n + 16);                                    // sums over the rows of one output row
    const uint32_t area = uint32_t(s) * uint32_t(s);
    for (int j = 0; j < size; j++) {
        std::fill(sum.begin(), sum.end(), 0u);
        for (int i = j * s / size; i < s && i * size < (j + 1) * s; i++) {
            const uint16_t v = uint16_t(std::min((i + 1) * size, (j + 1) * s) - std::max(i * size, j * s));
            const uint8_t *p = first + i * row;
            const uint8_t *__restrict__ x = line.data();
            uint8_t *__restrict__ l = line.data();
            if (k == 3 && tight) x = p;                                   // no copy
            else if (k == 3) for (int c = 0; c < s; c++) for (int q = 0; q < 3; q++) l[3 * c + q] = frame[i * row + c * pixel + q * colour];
            else if (channels == 3 && tight) {
                const uint16_t a = colour > 0 ? 77 : 29, b = 150, d = colour > 0 ? 29 : 77;
                for (int c = 0; c < s; c++) l[c] = uint8_t(uint16_t(a * p[3 * c] + b * p[3 * c + 1] + d * p[3 * c + 2]) >> 8);
            } else if (channels == 3) {
                const uint8_t *f = frame + i * row;
                for (int c = 0; c < s; c++) l[c] = uint8_t((77 * f[c * pixel] + 150 * f[c * pixel + colour] + 29 * f[c * pixel + 2 * colour]) >> 8);
            } else {
                const uint8_t *f = frame + i * row;
                for (int c = 0; c < s; c++) l[c] = f[c * pixel];
            }
            uint32_t *__restrict__ a = sum.data();
            for (int c = 0; c < n; c++) a[c] += uint16_t(x[c] * v);       // 255 * 64 fits into 16 bits
        }
        const bool swap = k == 3 && tight && colour < 0;
        for (int o = 0; o < size; o++)
            for (int q = 0; q < k; q++) {
                uint32_t t = area / 2;
                const uint32_t *a = sum.data() + (swap ? 2 - q : q);
                for (int c = o * s / size; c < s && c * size < (o + 1) * s; c++)
                    t += a[k * c] * uint32_t(std::min((c + 1) * size, (o + 1) * s) - std::max(c * size, o * s));
                const uint8_t y = uint8_t(t / area);
                uint8_t *to = out + (j * size + o) * colours;
                if (colours == k) to[q] = y;
                else to[0] = to[1] = to[2] = y;                           // a grey frame for a network that wants colours
            }
    }
}

}  // namespace cam
