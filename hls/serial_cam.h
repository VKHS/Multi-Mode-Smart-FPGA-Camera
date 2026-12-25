// The network on one multiplier for Vitis HLS: the same words in, the same words out as rtl/cam_serial.v.
#pragma once
#include "types.h"

void serial_cam(hls::stream<axis_t> &s_axis, hls::stream<axis_t> &m_axis);
