# Run with: quartus_stp -t run_all.tcl   (compile -> program -> JTAG dump for each config)
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set tags [string trim [read [open "$root/tags.txt"]]]
if {[llength $argv] > 0} { set tags $argv }
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
proc probe {} { set p [read_probe_data -instance_index 0 -value_in_hex]; return [string map {" " 0} [format %16s $p]] }
proc src {v} { write_source_data -instance_index 0 -value [format %04X $v] -value_in_hex }
L "=== start: $tags"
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
  for {set run 0} {$run < 3} {incr run} {
    src 0x8000; after 20; src 0
    set t0 [clock milliseconds]
    while {1} { set p [probe]; set b [string range $p 8 9]; if {[expr 0x$b & 0x80]} break; if {[clock milliseconds] - $t0 > 20000} { L "$tag: TIMEOUT run $run"; break } ; after 20 }
    puts $out "S $run $p"
  }
  for {set a 0} {$a < $TOT} {incr a} { src $a; puts $out "D $a [probe]" }
  close $out
  end_insystem_source_probe
  L "$tag: dumped"
}
L "=== all done"
close $log
