// The multi-mode engine for Vitis HLS: the same words in, the same words out as rtl/cam_core.v (see camnet/program.py).
#pragma once
#include "types.h"

void smart_cam(hls::stream<axis_t> &in, hls::stream<axis_t> &out);

#if !defined(__SYNTHESIS__)
extern long iterations;                   // of the pipelined loops: the clocks of a design that never waits
#endif
