# Stands in for Vitis HLS and Vivado: every command that Tcl does not know is written down, so that the scripts can be tried without the tools.
#   tclsh stand_in.tcl <script> <file for the calls> [arguments of the script]
proc unknown {name args} {
    puts $::log [linsert $args 0 $name]
    if {[info exists ::env(OLD_VIVADO)] && "inline_hdl" in $args} { error "Illegal value 'inline_hdl' specified for argument '-type'" }
    switch -glob $name {
        get_board_parts { return "" }
        get_parts       { return [expr {[info exists ::env(UNKNOWN_CHIP)] ? "" : [lindex $args end]}] }
        get_property    { return [expr {[lindex $args 0] eq "PROGRESS" ? "100%" : [lindex $args 0] eq "SLACK" ? 0.7 : ""}] }
        get_bd_* - get_runs - get_ports - get_files - current_* - create_bd_cell { return [lindex $args end] }
        launch_runs     {                                       ;# what the implementation would leave behind
            set w $::work
            file mkdir [file join $w smartcam.runs impl_1] [file join $w smartcam.gen sources_1 bd system hw_handoff]
            close [open [file join $w smartcam.runs impl_1 system_wrapper.bit] w]
            close [open [file join $w smartcam.gen sources_1 bd system hw_handoff system.hwh] w]
        }
        create_project  { file mkdir [lindex $args 1] }
        default         { return "" }
    }
}
set script [lindex $argv 0]
set log    [open [lindex $argv 1] w]
set argv   [lrange $argv 2 end]
set argc   [llength $argv]
rename exit leave
proc exit {{code 0}} { close $::log; leave $code }
proc info_script {} { return $::script }
rename info info_of_tcl
proc info {args} { if {[lindex $args 0] eq "script"} { return $::script } else { return [uplevel 1 [linsert $args 0 info_of_tcl]] } }
source $script
close $log
