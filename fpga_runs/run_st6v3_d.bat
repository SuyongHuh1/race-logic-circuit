@echo off
cd /d C:\Users\impact\Documents\race_fpga\fpga_runs
set Q=C:\intelFPGA_lite\20.1\quartus\bin64\quartus_stp.exe
set R=C:/Users/impact/Documents/race_fpga/fpga_runs
%Q% -t %R%/run_scan.tcl dv3s1 dv3s2 dv3s3 dv3s4 dv3s5 > st6v3_d.log 2>&1
