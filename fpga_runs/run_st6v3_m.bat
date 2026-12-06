@echo off
cd /d C:\Users\impact\Documents\race_fpga\fpga_runs
set Q=C:\intelFPGA_lite\20.1\quartus\bin64\quartus_stp.exe
set R=C:/Users/impact/Documents/race_fpga/fpga_runs
%Q% -t %R%/run_ovr_multi.tcl mv3s101 mv3s102 mv3s103 > st6v3_m.log 2>&1
