# B1-H v3.0 physical, on-chip heating (observation). php1 net + 600 gated ring oscillators (src[16]) + reference ring oscillator count (src[18] start, src[17] read).
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
proc probe {} { set p [read_probe_data -instance_index 0 -value_in_hex]; return [string map {" " 0} [format %36s $p]] }
set HEAT 0
proc src {v} { global HEAT; write_source_data -instance_index 0 -value [format %08X [expr {$v | ($HEAT << 16)}]] -value_in_hex }
proc prog {tag} {
  global root qbin
  catch {end_insystem_source_probe}
  cd "$root/$tag"
  if {[catch {exec "$qbin/quartus_pgm.exe" -c 1 -m jtag -o "p;output_files/race_fpga.sof@2" >& pgm.log} e]} { L "$tag: PROGRAM FAILED"; return 0 }
  after 500
  set hw [lindex [get_hardware_names] 0]; set dev ""
  foreach x [get_device_names -hardware_name $hw] { if {[string match "*5CSEBA6*" $x]} { set dev $x } }
  start_insystem_source_probe -device_name $dev -hardware_name $hw
  return 1
}
proc go {idx frz noinit} {
  set b [expr {($frz << 30) | ($noinit << 29) | ($idx << 9)}]
  src $b; after 2; src [expr {$b | 0x80000000}]; after 2; src $b
  set t0 [clock milliseconds]
  while {1} { after 20; set p [probe]; if {[expr 0x[string index $p 14] & 1]} break; if {[clock milliseconds] - $t0 > 15000} break }
  return $p
}
proc readd {ne} { set D {}; for {set k 0} {$k < $ne} {incr k} { src $k; set p [probe]; set h [string range $p 26 27]; lappend D [expr 0x$h & 63] }; return $D }
proc load {D} { set k 0; foreach v $D { set b [expr {($v << 22) | $k}]; src $b; src [expr {$b | 0x10000000}]; src $b; incr k } }
proc meas {} {
  src 0; after 2; src 0x40000; after 2; src 0
  set t0 [clock milliseconds]
  while {1} { after 10; set p [probe]; if {!([expr 0x[string index $p 14]] & 2)} break; if {[clock milliseconds] - $t0 > 2000} break }
  src 0x20000; after 5; set p [probe]; set a [expr 0x[string range $p 28 35]]
  src 0xA0000; after 5; set p [probe]; set b [expr 0x[string range $p 28 35]]; src 0
  return "$a $b"
}
L "=== start (B1-H v3.0 physical heating, phl3 local heater (heater+refs pinned), refA/refB)"
set tag phl3
cd "$root/$tag"
if {![file exists "output_files/race_fpga.sof"]} {
  if {[catch {exec "$qbin/quartus_sh.exe" --flow compile race_fpga >& compile.log} e]} { L "$tag: COMPILE FAILED"; close $log; exit }
}
L "$tag: compiled"
prog $tag
set out [open "$root/b1hl3.txt" w]
set T0 [clock milliseconds]
proc rec {k a b p} { global out T0; puts $out "$k $a $b [expr [clock milliseconds] - $T0] [meas] $p"; flush $out }
for {set i 0} {$i < 3} {incr i} {
  set HEAT 0
  for {set q 0} {$q < 4} {incr q} { after 30000; rec R $i $q 0 }
  set p [go $i 0 0]; rec S $i 0 $p
  set p [go $i 1 1]; rec F $i 0 $p
  set HEAT 1; src 0
  for {set q 1} {$q <= 10} {incr q} { after 30000; set p [go $i 1 1]; rec H $i $q $p }
  set p [go $i 0 1]; rec B $i 0 $p
  set p [go $i 1 1]; rec G $i 0 $p
  set HEAT 0; src 0
  for {set q 1} {$q <= 10} {incr q} { after 30000; set p [go $i 1 1]; rec O $i $q $p }
  L "$tag: seed $i done"
}
set HEAT 0; src 0
close $out
catch {end_insystem_source_probe}
L "b1h: done"
close $log
