# B1: physical-delay self-learning (XOR [16,16] = b1x0, parity-3 [24,24] = b1p0). Per tag: compile, program,
# 20 jitter-seed restarts (idx 0..19) + 3 repeats of idx 0; full delay readout for idx 0 runs.
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
proc probe {} { set p [read_probe_data -instance_index 0 -value_in_hex]; return [string map {" " 0} [format %16s $p]] }
proc src {v} { write_source_data -instance_index 0 -value [format %04X $v] -value_in_hex }
L "=== start (B1 physical learning)"
foreach tag {b1x0 b1p0} {
  set d "$root/$tag"; cd $d
  set ne [regexp -inline {"E": [0-9]+} [read [open "$d/meta.json"]]]; set ne [lindex $ne 1]
  if {[catch {exec "$qbin/quartus_sh.exe" --flow compile race_fpga >& compile.log} e]} { L "$tag: COMPILE FAILED"; continue }
  L "$tag: compiled"
  if {[catch {exec "$qbin/quartus_pgm.exe" -c 1 -m jtag -o "p;output_files/race_fpga.sof@2" >& pgm.log} e]} { L "$tag: PROGRAM FAILED"; continue }
  after 500
  set hw [lindex [get_hardware_names] 0]; set dev ""
  foreach x [get_device_names -hardware_name $hw] { if {[string match "*5CSEBA6*" $x]} { set dev $x } }
  start_insystem_source_probe -device_name $dev -hardware_name $hw
  set out [open "$d/b1.txt" w]
  foreach idx {0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 0 0 0} {
    set b [expr {$idx << 9}]
    src $b; after 5; src [expr {$b | 0x8000}]; after 5; src $b
    set t0 [clock milliseconds]
    while {1} { after 20; set p [probe]; if {[expr 0x[string index $p 1] & 8]} break; if {[clock milliseconds] - $t0 > 5000} break }
    puts $out "S $idx $p"
    if {$idx == 0} { for {set k 0} {$k < $ne} {incr k} { src [expr {$b | $k}]; puts $out "D $idx $k [probe]" } }
    flush $out
  }
  close $out; end_insystem_source_probe
  L "$tag: runs done"
}
L "b1: done"
close $log
