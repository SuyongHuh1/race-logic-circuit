# Phase A: tap-delay sweep of 8 LUT delay lines. src: [15] clear, [14] start, [12:10] line, [5:0] tap. probe {done, cnt32}
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set tag dl1; set d "$root/$tag"; cd $d
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
proc probe {} { set p [read_probe_data -instance_index 0 -value_in_hex]; return [string map {" " 0} [format %18s $p]] }
proc src {v} { write_source_data -instance_index 0 -value [format %04X $v] -value_in_hex }
L "=== start (delay lines): $tag"
if {[catch {exec "$qbin/quartus_sh.exe" --flow compile race_fpga >& compile.log} e]} { L "$tag: COMPILE FAILED"; exit }
if {[catch {exec "$qbin/quartus_pgm.exe" -c 1 -m jtag -o "p;output_files/race_fpga.sof@2" >& pgm.log} e]} { L "$tag: PROGRAM FAILED"; exit }
after 500
set hw [lindex [get_hardware_names] 0]; set dev ""
foreach x [get_device_names -hardware_name $hw] { if {[string match "*5CSEBA6*" $x]} { set dev $x } }
start_insystem_source_probe -device_name $dev -hardware_name $hw
proc meas {ln tp} {
  set b [expr {($ln << 10) | $tp}]
  src [expr {$b | 0x8000}]; src $b; src [expr {$b | 0x4000}]
  set t0 [clock milliseconds]
  while {1} { after 25; set p [probe]; if {[expr 0x[string index $p 9] & 1]} break; if {[clock milliseconds] - $t0 > 2000} break }
  src $b; return $p }
set out [open "$d/dl_sweep.txt" w]
foreach pass {1 2} {
  for {set ln 0} {$ln < 8} {incr ln} { for {set tp 0} {$tp < 64} {incr tp} { for {set r 0} {$r < 3} {incr r} {
    puts $out "M $pass $ln $tp $r [meas $ln $tp] [clock milliseconds]" } } ; flush $out; L "$tag: pass $pass line $ln" }
  if {$pass == 1} { after 120000 }
}
for {set r 0} {$r < 200} {incr r} { puts $out "J 0 0 32 $r [meas 0 32] [clock milliseconds]" }
close $out; end_insystem_source_probe
L "$tag: delay sweep done"
close $log
