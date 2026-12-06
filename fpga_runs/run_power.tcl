# d1p1: check the power-measurement modes (hold reset / stop clock / loop) and that a looped run still ends bit-exact.
# ISSP source: [15] reset, [14] shift, [9] loop, [8] stop clock. probe {nloop7, ncyc32, done, ep13, hits11, so8}
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set tag d1p1
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
proc probe {} { set p [read_probe_data -instance_index 0 -value_in_hex]; return [string map {" " 0} [format %18s $p]] }
proc src {v} { write_source_data -instance_index 0 -value [format %04X $v] -value_in_hex }
set d "$root/$tag"; cd $d
set TOT [string trim [read [open "$d/tot.txt"]]]
L "=== start (power modes): $tag"
if {[catch {exec "$qbin/quartus_sh.exe" --flow compile race_fpga >& compile.log} e]} { L "$tag: COMPILE FAILED"; exit }
if {[catch {exec "$qbin/quartus_pgm.exe" -c 1 -m jtag -o "p;output_files/race_fpga.sof@2" >& pgm.log} e]} { L "$tag: PROGRAM FAILED"; exit }
after 500
set hw [lindex [get_hardware_names] 0]; set dev ""
foreach x [get_device_names -hardware_name $hw] { if {[string match "*5CSEBA6*" $x]} { set dev $x } }
start_insystem_source_probe -device_name $dev -hardware_name $hw
set out [open "$d/power_modes.txt" w]
src 0x8000; after 3000; puts $out "HOLD_RESET [probe]"
src 0x8100; after 1000; src 0x0100; after 3000; puts $out "STOPPED_A [probe]"; after 3000; puts $out "STOPPED_B [probe]"
src 0x8000; after 200; src 0x0200; after 2000; puts $out "LOOP_2s [probe]"; after 28000; puts $out "LOOP_30s [probe]"
src 0x0000; set t0 [clock milliseconds]
while {1} { set p [probe]; if {[expr 0x[string index $p 9] & 1]} break; if {[clock milliseconds] - $t0 > 60000} break; after 200 }
puts $out "FINAL [probe]"
for {set a 0} {$a < $TOT} {incr a} { puts $out "D $a [probe]"; src 0x4000; src 0x0000 }
close $out; end_insystem_source_probe
L "$tag: power modes done"
close $log
