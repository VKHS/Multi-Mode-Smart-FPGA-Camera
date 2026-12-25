// The multi-mode engine for Vitis HLS: the same words in, the same words out as rtl/cam_core.v (see camnet/program.py).
#pragma once
#include "types.h"

void smart_cam(hls::stream<axis_t> &s_axis, hls::stream<axis_t> &m_axis);
