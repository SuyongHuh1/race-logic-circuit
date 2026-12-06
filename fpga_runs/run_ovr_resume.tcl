# V10 resume variant of run_ovr_multi.tcl: args tag:k0 ...; compile only if no .sof yet, run classes k0..9, append to dump.txt.
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
proc probe {} { set p [read_probe_data -instance_index 0 -value_in_hex]; return [string map {" " 0} [format %18s $p]] }
proc src {v} { write_source_data -instance_index 0 -value [format %04X $v] -value_in_hex }
L "=== start (ovr multi): $argv"
foreach arg $argv {
set tag [lindex [split $arg :] 0]; set k0 [lindex [split $arg :] 1]; if {$k0 eq ""} { set k0 0 }
set d "$root/$tag"; cd $d
set TOT [string trim [read [open "$d/tot.txt"]]]
if {![file exists "$d/output_files/race_fpga.sof"]} {
L "$tag: compile"
if {[catch {exec "$qbin/quartus_sh.exe" --flow compile race_fpga >& compile.log} e]} { L "$tag: COMPILE FAILED"; continue }
}
L "$tag: program"
if {[catch {exec "$qbin/quartus_pgm.exe" -c 1 -m jtag -o "p;output_files/race_fpga.sof@2" >& pgm.log} e]} { L "$tag: PROGRAM FAILED"; continue }
after 500
set hw [lindex [get_hardware_names] 0]
set dev ""
foreach x [get_device_names -hardware_name $hw] { if {[string match "*5CSEBA6*" $x]} { set dev $x } }
if {[catch {start_insystem_source_probe -device_name $dev -hardware_name $hw} e]} { L "$tag: ISSP FAILED $e"; continue }
set out [open "$d/dump.txt" a]
for {set k $k0} {$k < 10} {incr k} {
  set kb [expr {$k << 10}]
  src [expr {0x8000 | $kb}]; after 20; src $kb
  set t0 [clock milliseconds]
  while {1} { set p [probe]; set b [string index $p 9]; if {[expr 0x$b & 1]} break; if {[clock milliseconds] - $t0 > 1800000} { L "$tag: TIMEOUT k=$k"; break } ; after 500 }
  puts $out "S $k $p [expr [clock milliseconds] - $t0]"; flush $out
  for {set a 0} {$a < $TOT} {incr a} { puts $out "D $k $a [probe]"; src [expr {0x4000 | $kb}]; src $kb }
  flush $out
  L "$tag: class $k done"
}
close $out
end_insystem_source_probe
L "$tag: dumped"
}
L "=== all done"
close $log
