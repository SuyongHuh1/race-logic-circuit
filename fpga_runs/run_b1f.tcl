# B1-F v3.0 physical fault recovery (pre-registered): php1 net (parity3 [12,12,12]) with fault ports, placement SEED 1.
# per fault set fs (1 dead 10% cells, 2 stuck 10% edges, 3 stuck 20% edges) and jitter seed i: S learn (no fault), A frozen eval with fault, B continue learning with fault, G frozen eval after B, C learn from initial delays with fault.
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
proc go {idx frz noinit {fs 0}} {
  set b [expr {($frz << 30) | ($noinit << 29) | ($fs << 14) | ($idx << 9)}]
  src $b; after 2; src [expr {$b | 0x80000000}]; after 2; src $b
  set t0 [clock milliseconds]
  while {1} { after 20; set p [probe]; if {[expr 0x[string index $p 14] & 1]} break; if {[clock milliseconds] - $t0 > 15000} break }
  return $p
}
proc readd {ne} { set D {}; for {set k 0} {$k < $ne} {incr k} { src $k; set p [probe]; set h [string range $p 26 27]; lappend D [expr 0x$h & 63] }; return $D }
proc load {D} { set k 0; foreach v $D { set b [expr {($v << 22) | $k}]; src $b; src [expr {$b | 0x10000000}]; src $b; incr k } }
proc wr1 {k v} { set b [expr {($v << 22) | $k}]; src $b; src [expr {$b | 0x10000000}]; src $b }
set D0 {19 12 14 18 11 15 17 4 1 6 5 17 18 0 10 16 2 16 2 9 16 6 7 5 14 5 20 9 9 10 11 11 10 20 16 16 14 12 6 20 9 4 17 3 17 12 2 0 9 0 2 10 19 9 16 18 16 12 9 10 5 10 7 5 20 0 1 3 19 14 18 4 14 7 10 0 12 17 13 3 10 5 19 18 3 10 19 17 14 13 0 15 9 1 5 11 14 10 12 17 14 7 13 12 2 1 13 7 12 6 4 3 7 16 8 7 11 20 8 12 9 12 9 13 11 13 19 3 11 9 7 4 1 8 16 1 8 19 19 4 0 13 0 6 10 17 1 13 10 2 17 17 9 19 12 18 19 11 5 2 11 3 15 19 5 11 1 3 7 18 19 13 11 11 1 7 20 8 4 4 14 0 19 17 11 9 15 11 9 6}
set S1 {17 4 44 27 50 50 54 17 61 58 62 44 64 8 65 28 78 35 81 23 85 4 100 0 109 25 120 3 140 53 144 52 177 9 185 56 189 24}
set S2 {6 49 12 9 17 4 28 12 31 26 35 4 43 15 44 27 50 50 54 17 61 58 62 44 64 8 65 28 71 47 76 2 78 35 81 23 85 4 97 48 100 0 108 6 109 25 118 39 120 3 126 39 127 38 140 53 144 52 145 46 156 3 164 63 176 32 177 9 178 40 181 56 185 56 189 24}
L "=== start (B1-F v3.0 physical fault)"
set tag pzf1
cd "$root/$tag"
if {![file exists "output_files/race_fpga.sof"]} {
  if {[catch {exec "$qbin/quartus_sh.exe" --flow compile race_fpga >& compile.log} e]} { L "$tag: COMPILE FAILED"; close $log; exit }
}
L "$tag: compiled"
prog $tag
set out [open "$root/b1f.txt" w]
foreach fs {1 2 3} {
  set ST {}; if {$fs == 2} { set ST $S1 }; if {$fs == 3} { set ST $S2 }
  for {set i 0} {$i < 10} {incr i} {
    set p [go $i 0 0 0]; puts $out "S $fs $i $p"
    foreach {k v} $ST { wr1 $k $v }
    set p [go $i 1 1 $fs]; puts $out "A $fs $i $p"
    set p [go $i 0 1 $fs]; puts $out "B $fs $i $p"
    set p [go $i 1 1 $fs]; puts $out "G $fs $i $p"
    puts $out "DB $fs $i [readd 190]"
    load $D0; foreach {k v} $ST { wr1 $k $v }
    set p [go $i 0 1 $fs]; puts $out "C $fs $i $p"
    flush $out
  }
  L "$tag: fault set $fs done"
}
close $out
catch {end_insystem_source_probe}
L "b1f: done"
close $log
