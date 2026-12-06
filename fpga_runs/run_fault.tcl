# fault recovery (protocol B): compile -> program -> for fsel in {1 dead, 2 stuck}: clean train, warm restart with fault, scan dump.
# ISSP source: [15] reset, [14] shift, [13:12] fsel, [11] ph2, [10] keep. probe 72 bits {pad, ncyc32, done, ep13, hits11, so8}
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set tags $argv
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
proc probe {} { set p [read_probe_data -instance_index 0 -value_in_hex]; return [string map {" " 0} [format %18s $p]] }
proc src {v} { write_source_data -instance_index 0 -value [format %04X $v] -value_in_hex }
proc waitdone {tag} { set t0 [clock milliseconds]
  while {1} { set p [probe]; set b [string index $p 9]; if {[expr 0x$b & 1]} break; if {[clock milliseconds] - $t0 > 900000} { L "$tag: TIMEOUT"; break }; after 200 }
  return "$p [expr [clock milliseconds] - $t0]" }
L "=== start (fault): $tags"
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
  set out [open "$d/dump_fault.txt" w]
  foreach fsel {1 2} {
    src 0x8000; after 20; src 0
    puts $out "C $fsel [waitdone $tag]"; flush $out; L "$tag: clean done (fsel $fsel run)"
    set base [expr ($fsel << 12) | 0x0C00]
    src [expr $base | 0x8000]; after 20; src $base
    puts $out "F $fsel [waitdone $tag]"; flush $out; L "$tag: fault phase fsel $fsel done"
    for {set a 0} {$a < $TOT} {incr a} { puts $out "D $fsel $a [probe]"; src [expr $base | 0x4000]; src $base }
    flush $out; L "$tag: fsel $fsel dumped"
  }
  close $out
  end_insystem_source_probe
}
L "=== all done"
close $log
