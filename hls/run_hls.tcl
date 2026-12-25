# The three accelerators with AMD's tools: C simulation, synthesis, on request co-simulation of the generated Verilog, export as IP for vivado/build.tcl.
#   python sim/test_hls.py --keep build/hls              words of the trained networks for the test bench, and the right answers
#   vitis_hls -f hls/run_hls.tcl                         2022.1 to 2024.1
#   vitis-run --mode hls --tcl hls/run_hls.tcl           2024.2 and later
# Environment variables: DESIGN = smart, serial, stream, stream_fashion, stream_cifar10, or all (default); COSIM = 1; MHZ = 100 (default).
proc setting {name other} { if {[info exists ::env($name)]} { return $::env($name) } else { return $other } }
set root    [file normalize [file join [file dirname [info script]] ..]]
set designs [setting DESIGN all]
if {$designs eq "all"} { set designs {smart serial stream stream_fashion stream_cifar10} }
file mkdir [file join $root build hls]
cd [file join $root build hls]
foreach design $designs {
    set kind  [lindex [split $design _] 0]                               ;# the chain for MNIST, Fashion-MNIST, CIFAR-10: one source, three networks
    set flags "-I[file join $root hls] -std=c++14 -DVITIS -DTOP=${kind}_cam"
    if {[regexp {^stream_(.*)} $design -> task]} { append flags " -DNET_[string toupper $task]" }
    set words [file join $root build hls $design]
    set arguments "$words.bin $words.out $words.expected"
    open_project -reset $design
    set_top ${kind}_cam
    add_files [file join $root hls ${kind}_cam.cpp] -cflags $flags
    add_files -tb [file join $root hls tb_cam.cpp] -cflags $flags
    open_solution -reset pynq_z2 -flow_target vivado
    set_part xc7z020clg400-1
    create_clock -period [expr {1000.0 / [setting MHZ 100]}] -name default
    csim_design -argv $arguments
    csynth_design
    if {[setting COSIM 0]} { cosim_design -rtl verilog -argv $arguments }
    export_design -format ip_catalog -vendor smartcam -library hls -version 1.0 -description "Smart camera, $design"
    close_project
}
exit
