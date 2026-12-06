# B1-T placement transfer (plan doc Z-1b). Per task: compile P1 (fitter SEED 1), P2 (SEED 2).
# On each placement: scratch learning idx 0..9 (read learned delays), self-reload frozen check.
# Then on the other placement: transfer frozen eval and recovery learning from the transferred delays.
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
proc probe {} { set p [read_probe_data -instance_index 0 -value_in_hex]; return [string map {" " 0} [format %24s $p]] }
proc src {v} { write_source_data -instance_index 0 -value [format %08X $v] -value_in_hex }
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
  while {1} { after 20; set p [probe]; if {[expr 0x[string index $p 2] & 1]} break; if {[clock milliseconds] - $t0 > 10000} break }
  return $p
}
proc readd {ne} { set D {}; for {set k 0} {$k < $ne} {incr k} { src $k; set p [probe]; set h [string range $p 14 15]; lappend D [expr 0x$h & 63] }; return $D }
proc load {D} { set k 0; foreach v $D { set b [expr {($v << 22) | $k}]; src $b; src [expr {$b | 0x10000000}]; src $b; incr k } }
L "=== start (B1-T diagnostic: load readback + repeated frozen eval)"
set out [open "$root/bt_diag.txt" w]
foreach {T P ne} {tx 2 188 tx 1 188 tp 1 300 tp 2 300} {
  if {![prog $T$P]} { exit }
  for {set i 0} {$i < 10} {incr i} {
    set p [go $i 0 0]; puts $out "S $T$P $i $p"
    set D [readd $ne]
    load $D; set D2 [readd $ne]
    set nd 0; foreach a $D b $D2 { if {$a != $b} { incr nd } }
    puts $out "B $T$P $i $nd"
    for {set r 0} {$r < 5} {incr r} { load $D; set p [go $i 1 1]; puts $out "R $T$P $i $r $p" }
    flush $out
  }
  L "diag $T$P done"
}
close $out
catch {end_insystem_source_probe}
L "bt diag: done"
close $log
