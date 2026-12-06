# B1-N v3.0: v3.0 physical (phx recipe: PHYS_V3 PHYS_V15 PHYS_SLEEP KS4 SLEND50 KM6 KE1), other network seeds (plan doc 6.1 B1-N). One placement (SEED 1) per net.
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
L "=== start (B1-N v3.0 physical, net seeds 1-5)"
set out [open "$root/b1nv3.txt" w]
foreach tag {pqx1_1 pqx2_1 pqx3_1 pqx4_1 pqx5_1 pqp1_1 pqp2_1 pqp3_1 pqp4_1 pqp5_1} {
  cd "$root/$tag"
  if {![file exists "output_files/race_fpga.sof"]} {
    if {[catch {exec "$qbin/quartus_sh.exe" --flow compile race_fpga >& compile.log} e]} { L "$tag: COMPILE FAILED"; continue }
  }
  L "$tag: compiled"
  if {![prog $tag]} { continue }
  for {set i 0} {$i < 10} {incr i} {
    set p [go $i 0 0]; puts $out "S $tag $i $p"
    set p [go $i 1 1]; puts $out "F $tag $i $p"
    flush $out
  }
  for {set i 0} {$i < 3} {incr i} { set p [go $i 1 0]; puts $out "C $tag $i $p" }
  flush $out
  L "$tag: done"
}
close $out
catch {end_insystem_source_probe}
L "b1nv3: done"
close $log
