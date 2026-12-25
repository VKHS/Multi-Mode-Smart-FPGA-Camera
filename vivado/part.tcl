# Does this installation know the chip of the PYNQ-Z2?   vivado -mode batch -nojournal -nolog -source vivado/part.tcl
set part [get_parts -quiet xc7z020clg400-1]
if {$part eq ""} { puts stderr "This Vivado does not know the xc7z020clg400-1: Help, Add Design Tools or Devices, Zynq-7000"; exit 1 }
puts $part
