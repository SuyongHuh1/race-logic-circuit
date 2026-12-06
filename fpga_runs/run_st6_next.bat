@echo off
cd /d C:\Users\impact\Documents\race_fpga\fpga_runs
C:\intelFPGA_lite\20.1\quartus\bin64\quartus_stp.exe -t C:/Users/impact/Documents/race_fpga/fpga_runs/run_b1f.tcl > b1f.log 2>&1
tar -xf b1n.zip > b1n_unzip.log 2>&1
C:\intelFPGA_lite\20.1\quartus\bin64\quartus_stp.exe -t C:/Users/impact/Documents/race_fpga/fpga_runs/run_b1n.tcl > b1n.log 2>&1
