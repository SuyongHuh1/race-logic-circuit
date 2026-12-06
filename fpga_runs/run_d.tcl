# Digits board run: compile -> program -> wait (long) -> dump. probe = 72 bits: {pad, ncyc32, done, ep13, hits11, dsel8}
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set tags $argv
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
proc probe {} { set p [read_probe_data -instance_index 0 -value_in_hex]; return [string map {" " 0} [format %18s $p]] }
proc src {v} { write_source_data -instance_index 0 -value [format %04X $v] -value_in_hex }
L "=== start (digits): $tags"
foreach tag $tags {
  set d "$root/$tag"; cd $d
  set TOT [string trim [read [open "$d/tot.txt"]]]
  L "$tag: compile"
  if {[catch {exec "$qbin/quartus_sh.exe" --flow compile race_fpga >& compile.log} e]} { L "$tag: COMPILE FAILED"; continue }
  L "$tag: program"
  if {[catch {exec "$qbin/quartus_pgm.exe" -c 1 -m jtag -o "p;output_files/race_fpga.sof@2" >& pgm.log} e]} { L "$tag: PROGRAM FAILED"; continue }
  after 500
  set hw [lindex [get_hardware_names] 0]
  set dev ""
  foreach x [get_device_names -hardware_name $hw] { if {[string match "*5CSEBA6*" $x]} { set dev $x } }
  if {[catch {start_insystem_source_probe -device_name $dev -hardware_name $hw} e]} { L "$tag: ISSP FAILED $e"; continue }
  set out [open "$d/dump.txt" w]
  for {set run 0} {$run < 2} {incr run} {
    src 0x8000; after 20; src 0
    set t0 [clock milliseconds]
    while {1} { set p [probe]; set b [string index $p 9]; if {[expr 0x$b & 1]} break; if {[clock milliseconds] - $t0 > 600000} { L "$tag: TIMEOUT run $run"; break } ; after 200 }
    puts $out "S $run $p [expr [clock milliseconds] - $t0]"; flush $out
    L "$tag: run $run done"
  }
  for {set a 0} {$a < $TOT} {incr a} { src $a; after 1; puts $out "D $a [probe]" }
  close $out
  end_insystem_source_probe
  L "$tag: dumped"
}
L "=== all done"
close $log
