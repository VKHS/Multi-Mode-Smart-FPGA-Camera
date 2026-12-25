#!/bin/sh
# Everything with AMD's tools, on a PC that has them: Vitis HLS and Vivado, 2022.1 or later, with the devices of the Zynq-7000 family. They cost nothing for this
# chip, the xc7z020clg400-1; from 2026.1 on they ask for a licence file, which AMD gives away for a year at a time. Of Python the steps need only NumPy.
#
#   scripts/amd.sh                          all: three designs in C++, one of them for three networks, then five overlays from Verilog and five from C++; several hours
#   scripts/amd.sh hls                      only simulation, synthesis and export of the C++, some minutes per design
#   scripts/amd.sh multi hls_smart ...      only these overlays, names as in vivado/build.tcl
#
# Reports go to results/amd/, overlays to overlay/vivado/. COSIM=1 also simulates the Verilog that Vitis HLS has written.
set -e
cd "$(dirname "$0")/.."
say() { printf '\n== %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

[ $# -eq 0 ] && set -- hls multi serial stream stream_fashion stream_cifar10 hls_smart hls_serial hls_stream hls_stream_fashion hls_stream_cifar10
overlays=""
for x in "$@"; do
    case $x in
        hls) need_hls=1 ;;
        hls_*) d=${x#hls_}; [ -d "build/hls/$d/pynq_z2/impl/ip" ] || need_hls=1; overlays="$overlays $x" ;;
        *) overlays="$overlays $x" ;;
    esac
done

# What is missing is said now and not after an hour.
if [ -n "$need_hls" ]; then
    if have vitis_hls; then hls="vitis_hls -f"
    elif have vitis-run; then hls="vitis-run --mode hls --tcl"
    else echo "neither vitis_hls nor vitis-run in the path: source settings64.sh of Vitis first" >&2; exit 1
    fi
fi
if [ -n "$overlays" ]; then
    have vivado || { echo "vivado is not in the path: source settings64.sh of Vivado first" >&2; exit 1; }
    say "Vivado, the chip"
    vivado -mode batch -nojournal -nolog -source vivado/part.tcl
fi

if [ -n "$need_hls" ]; then
    say "test words from the trained networks"
    python3 sim/test_hls.py --keep build/hls
    say "Vitis HLS"
    $hls hls/run_hls.tcl
fi
for x in $overlays; do
    say "Vivado, $x"
    vivado -mode batch -nojournal -log "build/vivado_$x.log" -source vivado/build.tcl -tclargs "$x" "${MHZ:-100}"
done
say "reports"
python3 scripts/amd_reports.py
