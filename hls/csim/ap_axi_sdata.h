// A minimal ap_axiu for C simulation with a plain C++ compiler and AMD's open ap_int.h. Vitis HLS uses its own header.
#pragma once
#include <ap_int.h>

template <int D, int U, int TI, int TD>
struct ap_axiu {
    ap_uint<D> data;
    ap_uint<(D + 7) / 8> keep, strb;
    ap_uint<U ? U : 1> user;
    ap_uint<1> last;
    ap_uint<TI ? TI : 1> id;
    ap_uint<TD ? TD : 1> dest;
};
