#!/usr/bin/env bash
# Everything behind the documents except training and place and route: tests, simulations, experiments, tables, figures. About twelve hours on two
# cores, eight of them for the complete test sets of the four datasets through every implementation (reproduce.py).
# Needs: Python with requirements.txt, g++, verilator, yosys; for the processor part g++-arm-linux-gnueabihf and qemu-user;
# for its profile a QEMU with plugins (ps/README.md); for the bitstreams the Project X-Ray database (overlay/README.md).
#
#   scripts/run_all.sh            # all
#   scripts/run_all.sh --simple   # the simple datasets only, half an hour
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
simple="mnist fashion"; medium="cifar10 tinyimagenet"
[[ "${1:-}" == "--simple" ]] && medium=""
mkdir -p build/logs
step() {                                  # run, show and keep the output: build/logs/<script>.log
    local a name=pytest
    for a in "$@"; do if [[ "$a" == *.py ]]; then name=$(basename "$a" .py); break; fi; done
    echo; echo "== $*"
    "$@" 2>&1 | tee -a "build/logs/$name.log"
}
rm -f build/logs/*.log

step $PY pynq/smoke.py --simulate
$PY -m camnet.data --test $simple $medium
step $PY experiments/accuracy.py $simple mnist_stream fashion_stream ${medium:+$medium cifar10_w4 cifar10_w25_r32 cifar10_stream}
step $PY experiments/cascade.py $simple $medium
step $PY experiments/accuracy.py shapes     # computed pictures: nothing to download
step $PY experiments/cascade.py shapes
step $PY experiments/synthetic.py
step $PY experiments/design_space.py
[[ -n "$medium" ]] && step $PY experiments/bits.py cifar10
[[ -f data/cifar10.npz ]] && step $PY experiments/pruning.py cifar10      # needs the training pictures: python -m camnet.data cifar10

step $PY sim/test_rtl.py --tasks $simple $medium
step $PY sim/test_rtl.py --serial --tasks $simple $medium
step $PY sim/test_rtl.py --trained --images 2 --tasks $simple $medium
step $PY sim/test_stream.py
step $PY sim/test_stream.py --trained fashion 500
[[ -n "$medium" ]] && step $PY sim/test_stream.py --trained cifar10 200
step $PY sim/test_stream.py --trained mnist 500
step $PY sim/test_stream.py --schedule
step $PY sim/test_hls.py
step $PY sim/test_plain.py --simulator verilator
command -v iverilog > /dev/null && step $PY sim/test_plain.py --simulator iverilog --no-gaps --only mnist_serial mnist mnist_stream
step $PY sim/test_negative.py
step $PY sim/test_ps.py
step $PY sim/test_overlay.py
step $PY sim/test_faults.py
step $PY sim/test_shapes.py
step $PY sim/test_known.py
command -v node > /dev/null && step $PY sim/test_web.py
step $PY experiments/own.py               # downloads 43 MB of photos
if [[ -n "$medium" ]]; then
    step $PY demo/play.py --simulate --films --save
    step $PY experiments/live.py
    step $PY experiments/disturbed.py
    step $PY sim/test_mutants.py --count 120
else
    step $PY demo/play.py --simulate --films digits belt
fi
step $PY syn/synth.py
[[ -n "${QEMU_ARM:-}" ]] && step $PY experiments/ps_profile.py
if [[ -n "${PRJXRAY_DB:-}" ]]; then
    for f in overlay/*.bit; do step $PY sim/test_bitstream.py "$f" --database "$PRJXRAY_DB"; done
fi
step $PY experiments/reconfiguration.py

# the complete test sets through every implementation: chapter 19
if [[ -n "$medium" ]]; then
    for d in mnist fashion-mnist cifar-10 tiny-imagenet; do step $PY reproduce.py $d; done
else
    for d in mnist fashion-mnist; do step $PY reproduce.py $d --pictures 1000 --serial 50; done
fi

for f in front diagrams_system diagrams_ps diagrams_pl diagrams_flow diagrams_chip diagrams_hls results own ${medium:+tests synthetic datasets}; do step $PY figures/scripts/$f.py; done
step $PY scripts/tables.py                # rewrites the generated tables of the documents
step $PY scripts/pages.py                 # and the pages of results/
step $PY -m pytest -q tests
