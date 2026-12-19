// The network as it stands in a textbook: every loop visible, one number at a time. engine.cpp includes this file twice and lets the compiler treat it
// differently: NAME is the function, HOW its optimisation attribute.
HOW static void NAME(const Layer &l, const uint8_t *x, int groups, uint8_t *t, uint8_t *y) {
    const int n = l.size, m = l.out;
    const int wide = groups * 8;                                  // channels that the input map really has (the first layer reads them several times)
    for (int v = 0; v < m; v++)
        for (int u = 0; u < m; u++) {
            for (int c = 0; c < l.ci; c++) {                      // depthwise
                int32_t a = 0;
                const uint8_t *z = x + c % wide;
                for (int j = 0; j < 3; j++)
                    for (int i = 0; i < 3; i++) {
                        const int r = v * l.stride + j - 1, q = u * l.stride + i - 1;
                        if (r >= 0 && r < n && q >= 0 && q < n) a += l.dw[9 * c + 3 * j + i] * z[(r * n + q) * wide];
                    }
                const int64_t p = (int64_t(a + l.db[c]) * l.dm[c]) >> l.ds[c];
                t[c] = uint8_t(p < 0 ? 0 : p > 255 ? 255 : p);
            }
            for (int o = 0; o < l.co; o++) {                      // pointwise
                int32_t a = 0;
                const int8_t *w = l.pw + o * l.row;
                for (int c = 0; c < l.ci; c++) a += w[c] * t[c];
                const int64_t p = (int64_t(a + l.pb[o]) * l.pm[o]) >> l.ps[o];
                y[(v * m + u) * l.co + o] = uint8_t(p < 0 ? 0 : p > 255 ? 255 : p);
            }
        }
}
