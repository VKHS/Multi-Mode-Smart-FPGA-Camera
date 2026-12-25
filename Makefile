# Short names for the long commands.
#
#   make mnist                also: fashion-mnist, cifar-10, tiny-imagenet. All test pictures through every implementation, compared with results/
#   make quick                the same for MNIST with 200 pictures, four minutes on two cores
#   make test                 the tests of all parts
#   make rtl                  plain Verilog test bench with real pictures (Icarus and Verilator)
#   make hls                  the three accelerators in C++ against the reference, four kinds of runs
#   make amd                  Vitis HLS and Vivado: reports and overlays (needs AMD's tools, hours)
#   make bitstreams           the overlays with Yosys, nextpnr and Project X-Ray (overlay/README.md says where they come from)
#   make container            a Docker image with fixed versions
PYTHON ?= python3
DATASETS = mnist fashion-mnist cifar-10 tiny-imagenet

.PHONY: help all quick test smoke rtl hls amd bitstreams container $(DATASETS)
help:
	@sed -n 's/^#   //p' Makefile

$(DATASETS):
	$(PYTHON) reproduce.py $@
all: $(DATASETS)
quick:
	$(PYTHON) reproduce.py mnist --pictures 200 --serial 20
test:
	$(PYTHON) -m pytest -q tests
smoke:
	$(PYTHON) pynq/smoke.py --simulate
rtl:
	$(PYTHON) sim/test_plain.py
hls:
	$(PYTHON) sim/test_hls.py
amd:
	scripts/amd.sh
bitstreams:
	for d in multi serial stream stream_fashion stream_cifar10; do overlay/build.sh $$d || exit 1; done
container:
	docker build -t smartcam .
