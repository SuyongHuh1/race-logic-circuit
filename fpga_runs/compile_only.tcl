# Stage 6 resource table: compile-only (same qsf settings for v1.3 / v1.4 / v1.5 5x1 f0 net), keep fit summary.
set root [file dirname [file normalize [info script]]]
set qbin "C:/intelFPGA_lite/20.1/quartus/bin64"
set log [open "$root/run_all.log" a]
proc L {m} { global log; puts $log "[clock format [clock seconds] -format %H:%M:%S] $m"; flush $log }
foreach tag $argv {
  cd "$root/$tag"
  if {[catch {exec "$qbin/quartus_sh.exe" --flow compile race_fpga >& compile.log} e]} { L "$tag: COMPILE FAILED" } else { L "$tag: compiled (resource)" }
}
