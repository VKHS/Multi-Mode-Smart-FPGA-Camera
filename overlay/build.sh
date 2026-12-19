#!/usr/bin/env bash
# One of the three overlays, from the Verilog sources to the bitstream, with open-source tools only: synthesis (Yosys), place and route
# (nextpnr-himbaechel with overlay/nextpnr.patch), bitstream (overlay/bitstream.py and the Project X-Ray database).
#
#   NEXTPNR=/path/to/nextpnr-himbaechel PRJXRAY_DB=/path/to/prjxray-db overlay/build.sh multi|serial|stream|stream_fashion [target MHz] [seed]
#
# Writes build/overlay/<design>/<name>.bit and .hwh and compares the bits with the routed design. A quarter to half an hour on one core.
#
#   multi             the multi-mode engine                               smartcam.bit
#   serial            one multiplier                                      smartcam_serial.bit
#   stream            one circuit per layer, weights/mnist_stream.npz     smartcam_stream.bit
#   stream_fashion    one circuit per layer, weights/fashion_stream.npz   smartcam_stream_fashion.bit
#
# Two options come from the patch. "floorplan" assigns regions of the chip to parts of the design; "spread" makes the placer leave more
# room between the cells, because the wires of this chip run out before its logic does.
set -euo pipefail
cd "$(dirname "$0")/.."
design=${1:?which design: multi, serial, stream or stream_fashion}; freq=${2:-}; seed=${3:-1}
out=build/overlay/$design
mkdir -p "$out"
net=cam_stream_net.v
case $design in
  multi)   define="";       core=cam_core;   name=smartcam;        freq=${freq:-115}; options="--vopt spread=3.0 --vopt floorplan=overlay/floorplan.txt" ;;
  serial)  define=-DSERIAL; core=cam_serial; name=smartcam_serial; freq=${freq:-115}; options="--vopt spread=1.6" ;;
  stream*) define=-DSTREAM; core=cam_stream; name=smartcam_$design; freq=${freq:-105}; options="--vopt spread=1.6 --vopt floorplan=overlay/floorplan_right.txt"
           data=${design#stream}; data=${data#_}                # the network becomes a Verilog file of its own
           python3 -m camnet.streaming "weights/${data:-mnist}_stream.npz" --out "$out/cam_stream_net.v"; net=../$out/cam_stream_net.v ;;
  *) echo "unknown design $design"; exit 1 ;;
esac
sources=$(cd rtl && ls ./*.v | grep -v cam_stream_net.v | tr '\n' ' ')
# the large blocks keep their borders: their cells keep their names, which the floorplan needs
(cd rtl && yosys -q -l "../$out/synth.log" -p "read_verilog $define $sources $net ../overlay/rtl/*.v; hierarchy -top cam_overlay;
    setattr -mod -set keep_hierarchy 1 *cam_control* *cam_front* *cam_back* *cam_feature* *cam_dma* *cam_serial* *cam_stream*;
    synth_xilinx -family xc7 -top cam_overlay -flatten; tee -o ../$out/stat.txt stat; write_json ../$out/top.json" > "../$out/yosys_messages.log" 2>&1)
begin=$SECONDS
# shellcheck disable=SC2086
"${NEXTPNR:-nextpnr-himbaechel}" --device xc7z020clg400-1 -o xdc=overlay/pynq_z2.xdc --json "$out/top.json" --router router2 --freq "$freq" --seed "$seed" \
    --timing-allow-fail --report "$out/report.json" --write "$out/placed.json" -o fasm="$out/top.fasm" $options > "$out/pnr.log" 2>&1
echo "place and route: $((SECONDS - begin)) s" >> "$out/pnr.log"
grep -E "Max frequency" "$out/pnr.log" | tail -1
python3 overlay/bitstream.py write "$out/top.fasm" "$out/$name.bit" --database "$PRJXRAY_DB"
python3 overlay/bitstream.py check "$out/top.fasm" "$out/$name.bit" --database "$PRJXRAY_DB"
python3 overlay/hwh.py "$out/$name.hwh" --mhz 100 --core "$core"
