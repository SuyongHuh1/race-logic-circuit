@echo off
cd /d C:\Users\impact\Documents\race_fpga\fpga_runs
set Q=C:\intelFPGA_lite\20.1\quartus\bin64\quartus_stp.exe
set R=C:/Users/impact/Documents/race_fpga/fpga_runs
%Q% -t %R%/run_all.tcl xor0v3s xor1v3s xor2v3s xor3v3s xor4v3s parity30v3s parity31v3s v3s_5x1_f0 > st6v3_tt.log 2>&1
