// One circuit per layer in C++ for Vitis HLS: a chain of processes through which the pictures flow (the parts: stream_parts.h). It reads the command stream
// of the other designs: pictures go into the chain, tables and layer commands are skipped, so the driver does not change.
//
// The top function stream_cam() stands in stream_net.h, because here the network is the program: its layers, sizes and weights are written by
// camnet/streaming.py. One call handles one picture, or the end of a batch. The processes restart on their own, so in hardware a picture enters the chain
// while others are still under way, and the slowest process sets the pace: 1,089 iterations, the positions of the first window.
#include "stream_cam.h"
#if defined(NET_FASHION)
#include "nets/fashion.h"
#elif defined(NET_CIFAR10)
#include "nets/cifar10.h"
#elif defined(STREAM_NET)
#include STREAM_NET                       // another network: -DSTREAM_NET=\"my.h\", a file that camnet/streaming.py has written
#else
#include "stream_net.h"                   // MNIST
#endif

#if !defined(__SYNTHESIS__)
long iterations, starts, tick;
#endif
