# v1.5 physical delay-line runs (plan doc 4단계-b). Per task: P1/P2 placements (fitter SEED 1/2).
# S = learning run (eval-margin stop, cap 3000); F = frozen re-run of the learned state (~600 repeated evaluations, counters nev/nfs/nfm);
# C = updates disabled from the initial delays (chance control); T/V/G = transfer frozen eval / recovery learning / frozen eval after recovery.
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
proc probe {} { set p [read_probe_data -instance_index 0 -value_in_hex]; return [string map {" " 0} [format %36s $p]] }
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
  while {1} { after 20; set p [probe]; if {[expr 0x[string index $p 14] & 1]} break; if {[clock milliseconds] - $t0 > 15000} break }
  return $p
}
proc readd {ne} { set D {}; for {set k 0} {$k < $ne} {incr k} { src $k; set p [probe]; set h [string range $p 26 27]; lappend D [expr 0x$h & 63] }; return $D }
proc load {D} { set k 0; foreach v $D { set b [expr {($v << 22) | $k}]; src $b; src [expr {$b | 0x10000000}]; src $b; incr k } }
L "=== start (v1.5 physical KM6: pgx, pgp)"
foreach {T ne} {pgx 130 pgp 190} {
  foreach P {1 2} {
    cd "$root/$T$P"
    if {[file exists "output_files/race_fpga.sof"]} { continue }
    if {[catch {exec "$qbin/quartus_sh.exe" --flow compile race_fpga >& compile.log} e]} { L "$T$P: COMPILE FAILED"; exit }
    L "$T$P: compiled"
  }
  set out [open "$root/pv15k6_$T.txt" w]
  foreach P {1 2} {
    if {![prog $T$P]} { exit }
    set n [expr {$P == 1 ? 32 : 10}]
    for {set i 0} {$i < $n} {incr i} {
      set p [go $i 0 0]; puts $out "S $P $i $p"
      set p [go $i 1 1]; puts $out "F $P $i $p"
      if {$i < 10} { set D [readd $ne]; set DL($P,$i) $D; puts $out "D $P $i $D" }
      flush $out
    }
    for {set i 0} {$i < 10} {incr i} { set p [go $i 1 0]; puts $out "C $P $i $p" }
    flush $out
    L "$T$P: learning + controls done"
  }
  foreach {P Q} {2 1 1 2} {
    if {![prog $T$P]} { exit }
    for {set i 0} {$i < 10} {incr i} {
      load $DL($Q,$i); set p [go $i 1 1]; puts $out "T $Q>$P $i $p"
      load $DL($Q,$i); set p [go $i 0 1]; puts $out "V $Q>$P $i $p"
      set p [go $i 1 1]; puts $out "G $Q>$P $i $p"
      flush $out
    }
    L "$T: transfer into P$P done"
  }
  close $out
}
catch {end_insystem_source_probe}
L "pv15k6: done"
close $log
