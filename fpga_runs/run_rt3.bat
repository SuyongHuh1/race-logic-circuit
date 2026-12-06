@echo off
cd /d C:\Users\impact\Documents\race_fpga\fpga_runs
C:\intelFPGA_lite\20.1\quartus\bin64\quartus_stp.exe -t C:/Users/impact/Documents/race_fpga/fpga_runs/compile_only.tcl rt3 > rt3.log 2>&1
