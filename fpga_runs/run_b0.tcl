# B0: ring-measure both lines' 64 taps, then race all 64x64 tap pairs (2 repeats) into the theta=2 cause latch.
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set tag b0; set d "$root/$tag"; cd $d
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
proc probe {} { set p [read_probe_data -instance_index 0 -value_in_hex]; return [string map {" " 0} [format %18s $p]] }
proc src {v} { write_source_data -instance_index 0 -value [format %04X $v] -value_in_hex }
L "=== start (B0 cause-latch window)"
if {[catch {exec "$qbin/quartus_sh.exe" --flow compile race_fpga >& compile.log} e]} { L "b0: COMPILE FAILED"; exit }
if {[catch {exec "$qbin/quartus_pgm.exe" -c 1 -m jtag -o "p;output_files/race_fpga.sof@2" >& pgm.log} e]} { L "b0: PROGRAM FAILED"; exit }
after 500
set hw [lindex [get_hardware_names] 0]; set dev ""
foreach x [get_device_names -hardware_name $hw] { if {[string match "*5CSEBA6*" $x]} { set dev $x } }
start_insystem_source_probe -device_name $dev -hardware_name $hw
set out [open "$d/b0.txt" w]
foreach ln {0 1} { for {set tp 0} {$tp < 64} {incr tp} { for {set r 0} {$r < 2} {incr r} {
  set b [expr {($ln << 12) | ($tp << (6*$ln))}]
  src [expr {$b | 0x8000}]; src $b; src [expr {$b | 0x4000}]
  set t0 [clock milliseconds]
  while {1} { after 22; set p [probe]; if {[expr 0x[string index $p 9] & 4]} break; if {[clock milliseconds] - $t0 > 1000} break }
  puts $out "R $ln $tp $r $p"; src $b } } ; flush $out; L "b0: ring line $ln" }
for {set r 0} {$r < 2} {incr r} { for {set a 0} {$a < 64} {incr a} { for {set bb 0} {$bb < 64} {incr bb} {
  set b [expr {0x2000 | ($bb << 6) | $a}]
  src [expr {$b | 0x8000}]; src $b; src [expr {$b | 0x4000}]; after 1
  puts $out "X $r $a $bb [probe]"; src $b } } ; flush $out; L "b0: race pass $r" }
close $out; end_insystem_source_probe
L "b0: done"
close $log
