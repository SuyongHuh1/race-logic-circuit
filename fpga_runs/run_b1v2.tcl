# B1 v2: learning runs (seed idx 0..31), frozen controls (idx 0..9, no delay updates), 3 repeats of idx 0, delay readout after idx 0.
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
proc probe {} { set p [read_probe_data -instance_index 0 -value_in_hex]; return [string map {" " 0} [format %24s $p]] }
proc src {v} { write_source_data -instance_index 0 -value [format %04X $v] -value_in_hex }
proc run1 {out kind idx frz ne} {
  set b [expr {($frz << 14) | ($idx << 9)}]
  src $b; after 5; src [expr {$b | 0x8000}]; after 5; src $b
  set t0 [clock milliseconds]
  while {1} { after 20; set p [probe]; if {[expr 0x[string index $p 2] & 1]} break; if {[clock milliseconds] - $t0 > 10000} break }
  puts $out "$kind $idx $p"
  if {$ne > 0} { for {set k 0} {$k < $ne} {incr k} { src [expr {$b | $k}]; puts $out "D $idx $k [probe]" } }
  flush $out
}
L "=== start (B1 v2: learning + frozen controls)"
foreach {tag ne} {b1x0v2 188 b1p0v2 300} {
  set d "$root/$tag"; cd $d
  if {[catch {exec "$qbin/quartus_sh.exe" --flow compile race_fpga >& compile.log} e]} { L "$tag: COMPILE FAILED"; continue }
  L "$tag: compiled"
  if {[catch {exec "$qbin/quartus_pgm.exe" -c 1 -m jtag -o "p;output_files/race_fpga.sof@2" >& pgm.log} e]} { L "$tag: PROGRAM FAILED"; continue }
  after 500
  set hw [lindex [get_hardware_names] 0]; set dev ""
  foreach x [get_device_names -hardware_name $hw] { if {[string match "*5CSEBA6*" $x]} { set dev $x } }
  start_insystem_source_probe -device_name $dev -hardware_name $hw
  set out [open "$d/b1.txt" w]
  run1 $out S 0 0 $ne
  for {set i 1} {$i < 32} {incr i} { run1 $out S $i 0 0 }
  for {set i 0} {$i < 10} {incr i} { run1 $out F $i 1 0 }
  foreach i {0 0 0} { run1 $out S $i 0 0 }
  close $out; end_insystem_source_probe
  L "$tag: runs done"
}
L "b1v2: done"
close $log
