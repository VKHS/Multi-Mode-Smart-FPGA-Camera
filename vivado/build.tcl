# Bitstream for the PYNQ-Z2 with AMD's tools: a block design with the AXI DMA and two SmartConnects around the accelerator.
#   vivado -mode batch -source vivado/build.tcl -tclargs multi 100
# Arguments: the design and the clock in MHz. Writes overlay/vivado/<name>.bit and .hwh.
#   serial, multi                                     from the Verilog in rtl/
#   stream, stream_fashion, stream_cifar10            one circuit per layer, each for its network
#   hls_serial, hls_smart, hls_stream, ...            the blocks that hls/run_hls.tcl has exported; also hls_stream_fashion, hls_stream_cifar10
set design [expr {$argc > 0 ? [lindex $argv 0] : "multi"}]
set mhz    [expr {$argc > 1 ? [lindex $argv 1] : 100}]
set name   [dict get {serial smartcam_serial multi smartcam stream smartcam_stream stream_fashion smartcam_stream_fashion stream_cifar10 smartcam_stream_cifar10
                      hls_serial smartcam_serial_hls hls_smart smartcam_hls hls_stream smartcam_stream_hls
                      hls_stream_fashion smartcam_stream_fashion_hls hls_stream_cifar10 smartcam_stream_cifar10_hls} $design]
set root   [file normalize [file join [file dirname [info script]] ..]]
set work   [file join $root build vivado $design]
set hls    [string match hls_* $design]

create_project smartcam $work -part xc7z020clg400-1 -force
# With the TUL board files installed, the processor preset (DDR3, MIO) comes from them. PYNQ boots the processor system
# from its own image, so a design without the preset also works as an overlay.
set board [lindex [get_board_parts -quiet *pynq-z2*] 0]
if {$board ne ""} { set_property board_part $board [current_project] }

if {$hls} {
    set block [string range $design 4 end]
    set_property ip_repo_paths [file join $root build hls $block pynq_z2 impl ip] [current_project]
    update_ip_catalog
} else {
    set sources [glob [file join $root rtl *.v]]
    if {[regexp {^stream_(.*)} $design -> task]} {                      ;# another network: its circuit in the place of the one for MNIST
        set at [lsearch $sources *cam_stream_net.v]
        set sources [lreplace $sources $at $at [file join $root rtl nets $task.v]]
    }
    add_files $sources
    add_files [file join $root vivado cam_axis.v]
}
update_compile_order -fileset sources_1

# ------------------------------------------------------------------ block design
create_bd_design system
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 ps]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config [list make_external "FIXED_IO, DDR" apply_board_preset [expr {$board ne ""}] Master Disable Slave Disable] $ps
set_property -dict [list CONFIG.PCW_USE_M_AXI_GP0 1 CONFIG.PCW_USE_S_AXI_HP0 1 CONFIG.PCW_S_AXI_HP0_DATA_WIDTH 64 \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $mhz CONFIG.PCW_USE_FABRIC_INTERRUPT 1 CONFIG.PCW_IRQ_F2P_INTR 1] $ps

set dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma dma]
set_property -dict [list CONFIG.c_include_sg 0 CONFIG.c_sg_include_stscntrl_strm 0 CONFIG.c_sg_length_width 23 \
    CONFIG.c_m_axi_mm2s_data_width 64 CONFIG.c_m_axis_mm2s_tdata_width 64 CONFIG.c_mm2s_burst_size 16 \
    CONFIG.c_m_axi_s2mm_data_width 64 CONFIG.c_s2mm_burst_size 16] $dma

if {$hls} {
    create_bd_cell -type ip -vlnv smartcam:hls:[lindex [split $block _] 0]_cam:1.0 camera
    set clock camera/ap_clk
    set reset camera/ap_rst_n
} else {
    set cam [create_bd_cell -type module -reference cam_axis camera]
    set_property CONFIG.KIND [switch -glob $design {serial {expr 1} stream* {expr 3} default {expr 2}}] $cam
    set clock camera/aclk
    set reset camera/aresetn
}
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst]
set ctl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect control]
set dat [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect data]
# Two interrupts into one port. From 2025.1 on Vivado has ilconcat for it and is giving up xlconcat, which is all that the older versions know.
if {[catch {create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconcat:1.0 irq}]} { create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat irq }
set_property -dict {CONFIG.NUM_SI 1 CONFIG.NUM_MI 1} $ctl
set_property -dict {CONFIG.NUM_SI 2 CONFIG.NUM_MI 1} $dat

set clk [get_bd_pins ps/FCLK_CLK0]
foreach p [list ps/M_AXI_GP0_ACLK ps/S_AXI_HP0_ACLK dma/s_axi_lite_aclk dma/m_axi_mm2s_aclk dma/m_axi_s2mm_aclk $clock \
           rst/slowest_sync_clk control/aclk data/aclk] { connect_bd_net $clk [get_bd_pins $p] }
connect_bd_net [get_bd_pins ps/FCLK_RESET0_N] [get_bd_pins rst/ext_reset_in]
foreach p {dma/axi_resetn control/aresetn data/aresetn} {
    connect_bd_net [get_bd_pins rst/peripheral_aresetn] [get_bd_pins $p]
}
connect_bd_net [get_bd_pins dma/mm2s_prmry_reset_out_n] [get_bd_pins $reset]            ;# the reset bit of the DMA clears the accelerator as well
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_GP0]      [get_bd_intf_pins control/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins control/M00_AXI]   [get_bd_intf_pins dma/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_MM2S]    [get_bd_intf_pins data/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_S2MM]    [get_bd_intf_pins data/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins data/M00_AXI]      [get_bd_intf_pins ps/S_AXI_HP0]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S]   [get_bd_intf_pins camera/s_axis]
connect_bd_intf_net [get_bd_intf_pins camera/m_axis]     [get_bd_intf_pins dma/S_AXIS_S2MM]
connect_bd_net [get_bd_pins dma/mm2s_introut] [get_bd_pins irq/In0]
connect_bd_net [get_bd_pins dma/s2mm_introut] [get_bd_pins irq/In1]
connect_bd_net [get_bd_pins irq/dout] [get_bd_pins ps/IRQ_F2P]
if {!$hls} { make_bd_pins_external [get_bd_pins camera/led] }
assign_bd_address
validate_bd_design
save_bd_design

set bd [get_files system.bd]
generate_target all $bd
add_files -norecurse [make_wrapper -files $bd -top]
set_property top system_wrapper [current_fileset]
update_compile_order -fileset sources_1

if {!$hls} {                                                             ;# the four LEDs LD0 to LD3
    set xdc [file join $work leds.xdc]
    set f [open $xdc w]
    foreach {i pin} {0 R14 1 P14 2 N16 3 M14} {
        puts $f "set_property -dict {PACKAGE_PIN $pin IOSTANDARD LVCMOS33} \[get_ports {led_0\[$i\]}\]"
    }
    close $f
    add_files -fileset constrs_1 $xdc
}

# ------------------------------------------------------------------ implementation
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "implementation failed" }
open_run impl_1
report_timing_summary -file [file join $work timing.rpt]
report_utilization -hierarchical -file [file join $work utilisation.rpt]
puts "worst slack at $mhz MHz: [get_property SLACK [get_timing_paths]] ns"

set out [file join $root overlay vivado]
file mkdir $out
file copy -force [file join $work smartcam.runs impl_1 system_wrapper.bit] [file join $out $name.bit]
file copy -force [lindex [glob -nocomplain [file join $work smartcam.gen sources_1 bd system hw_handoff system.hwh] \
                                            [file join $work smartcam.srcs sources_1 bd system hw_handoff system.hwh]] 0] [file join $out $name.hwh]
