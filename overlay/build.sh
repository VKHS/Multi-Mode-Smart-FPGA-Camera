#!/usr/bin/env bash
# One of the overlays, from the Verilog sources to the bitstream, with open-source tools only: synthesis (Yosys), place and route
# (nextpnr-himbaechel with overlay/nextpnr.patch), bitstream (overlay/bitstream.py and the Project X-Ray database).
#
#   NEXTPNR=/path/to/nextpnr-himbaechel PRJXRAY_DB=/path/to/prjxray-db overlay/build.sh multi|serial|stream|stream_fashion|stream_cifar10 [target MHz] [seed]
#
# Writes build/overlay/<design>/<name>.bit and .hwh and compares the bits with the routed design. A quarter to half an hour on one core. The seed is the
# beginning of the placer's random numbers. Each design has its own, the best of up to seventeen: from the worst to the best the clock differs by a fifth.
#
#   multi             the multi-mode engine                               smartcam.bit
#   serial            one multiplier                                      smartcam_serial.bit
#   stream            one circuit per layer, weights/mnist_stream.npz     smartcam_stream.bit
#   stream_fashion    one circuit per layer, weights/fashion_stream.npz   smartcam_stream_fashion.bit
#   stream_cifar10    one circuit per layer, weights/cifar10_stream.npz   smartcam_stream_cifar10.bit
#
# Three options come from the patch. "floorplan" assigns regions of the chip to parts of the design; "spread" makes the placer leave more
# room between the cells, because the wires of this chip run out before its logic does; "anneal" lets the last step of the placement begin
# with longer and warmer moves (tiles:temperature), which shortens the wires of the largest chain by 38 %.
set -euo pipefail
cd "$(dirname "$0")/.."
design=${1:?which design: multi, serial, stream, stream_fashion or stream_cifar10}; freq=${2:-}; seed=${3:-}
out=build/overlay/$design
mkdir -p "$out"
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-1798200000}         # the date in the files, 25 December 2026: the same sources give the same files on any day
net=cam_stream_net.v
case $design in
  multi)   define="";       core=cam_core;   name=smartcam;        freq=${freq:-115}; options="--vopt spread=3.0 --vopt floorplan=overlay/floorplan.txt"
           files="cam_back cam_chain cam_control cam_core cam_front cam_lane cam_mem"; seed=${seed:-5} ;;
  serial)  define=-DSERIAL; core=cam_serial; name=smartcam_serial; freq=${freq:-115}; options="--vopt spread=1.6"
           files="cam_control cam_lane cam_mem cam_serial"; seed=${seed:-14} ;;
  stream_cifar10) define=-DSTREAM; core=cam_stream; name=smartcam_$design; freq=${freq:-105}; options="--vopt spread=1.6 --vopt anneal=12:4e-6"; net=nets/cifar10.v; seed=${seed:-6} ;;
  stream*) define=-DSTREAM; core=cam_stream; name=smartcam_$design; freq=${freq:-105}; options="--vopt spread=1.6 --vopt floorplan=overlay/floorplan_right.txt --vopt anneal=12:4e-6"
           data=${design#stream_}; [ "$data" = stream ] || net=nets/$data.v ;;       # the circuit of another network, in the place of the one for MNIST
  *) echo "unknown design $design"; exit 1 ;;
esac
# only the files of this design: any other one would change the numbers that Yosys gives to its cells, and with them the bits
[ "$core" = cam_stream ] && files="cam_lane cam_stream ${net%.v}"
sources=$(printf '%s.v ' $files)
overlay=$(printf '../overlay/rtl/%s.v ' cam_dma cam_overlay cam_pl cam_regs)
# the large blocks keep their borders: their cells keep their names, which the floorplan needs. In the chains the stations are such blocks. There Yosys gives
# many flip-flops a reset gate of their own, all with the same inputs; merged, they save an eighth of the look-up tables, and the flip-flops fit together
blocks="*cam_control* *cam_front* *cam_back* *cam_feature* *cam_dma* *cam_serial* *cam_stream*"; merge=""
[ "$core" = cam_stream ] && blocks="$blocks *st_window* *st_fold* *st_layer* *st_classes*" && merge="opt_merge -share_all t:LUT*; opt_clean; opt_merge -share_all t:LUT* t:FD*; opt_clean;"
(cd rtl && yosys -q -l "../$out/synth.log" -p "read_verilog $define $sources $overlay; hierarchy -top cam_overlay; setattr -mod -set keep_hierarchy 1 $blocks;
    synth_xilinx -family xc7 -top cam_overlay -flatten; $merge tee -o ../$out/stat.txt stat; write_json ../$out/top.json" > "../$out/yosys_messages.log" 2>&1)
begin=$SECONDS
# shellcheck disable=SC2086
"${NEXTPNR:-nextpnr-himbaechel}" --device xc7z020clg400-1 -o xdc=overlay/pynq_z2.xdc --json "$out/top.json" --router router2 --freq "$freq" --seed "${seed:-1}" \
    --timing-allow-fail --report "$out/report.json" --write "$out/placed.json" -o fasm="$out/top.fasm" $options > "$out/pnr.log" 2>&1 || { tail -5 "$out/pnr.log"; exit 1; }
echo "place and route: $((SECONDS - begin)) s" >> "$out/pnr.log"
grep -E "Max frequency" "$out/pnr.log" | tail -1
python3 overlay/bitstream.py write "$out/top.fasm" "$out/$name.bit" --database "$PRJXRAY_DB"
python3 overlay/bitstream.py check "$out/top.fasm" "$out/$name.bit" --database "$PRJXRAY_DB"
python3 overlay/hwh.py "$out/$name.hwh" --mhz 100 --core "$core"
