@echo off
cd /d C:\Users\impact\Documents\race_fpga\fpga_runs\phl1
C:\intelFPGA_lite\20.1\quartus\bin64\quartus_cdb.exe --version > ba_help.log 2>&1
C:\intelFPGA_lite\20.1\quartus\bin64\quartus_cdb.exe race_fpga -c race_fpga --back_annotate=lc > ba2.log 2>&1
copy race_fpga.qsf race_fpga_ba.qsf > nul
echo done > ba2_done.txt
