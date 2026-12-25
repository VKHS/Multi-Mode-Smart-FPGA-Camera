// One circuit per layer for Vitis HLS: the same words in, the same words out as rtl/cam_stream.v.
#pragma once
#include "types.h"

void stream_cam(hls::stream<axis_t> &s_axis, hls::stream<axis_t> &m_axis);
