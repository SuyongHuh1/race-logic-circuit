@echo off
cd /d C:\Users\impact\Documents\race_fpga\fpga_runs
set Q=C:\intelFPGA_lite\20.1\quartus\bin64\quartus_stp.exe
set R=C:/Users/impact/Documents/race_fpga/fpga_runs
%Q% -t %R%/run_ovr_resume.tcl nmv3s101:9 nmv3s102 nmv3s103 > nmv3b.log 2>&1
