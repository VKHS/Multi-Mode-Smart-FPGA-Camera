# The HLS version of the engine: C simulation, synthesis, optional co-simulation, IP export.
#   python sim/test_hls.py --keep build/hls.bin          (test words: one picture of every task)
#   vitis_hls -f hls/run_hls.tcl                         (2022.1 to 2024.1)
#   vitis-run --mode hls --tcl hls/run_hls.tcl           (2024.2 and later)
set root [file normalize [file join [file dirname [info script]] ..]]
set flags "-I$root/hls -std=c++14 -DVITIS"
set arguments "[file join $root build hls.bin] [file join $root build hls.out]"
open_project -reset [file join $root build hls]
set_top smart_cam
add_files [file join $root hls smart_cam.cpp] -cflags $flags
add_files -tb [file join $root hls tb_smart_cam.cpp] -cflags $flags
open_solution -reset pynq_z2 -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 10 -name default
csim_design -argv $arguments
csynth_design
if {[info exists ::env(COSIM)]} { cosim_design -rtl verilog -argv $arguments }
export_design -format ip_catalog -description "Multi-mode CNN engine" -vendor smartcam -version 1.0
exit
