# 12-06 (2nd audit follow-up): re-run the MEM-path RTL check after fixing the testbench width of hits_o (gen_p2.tb). Same script as v3/v3_memrtl.py,
# v3.0 truth-table RTL settings as in v3/verif_v3.py with SLEND=0 (the original 12-04 run set them in the shell; not recorded).
cd "$(dirname "$0")/.."
export V3CELL=1 GMAX=1 NMAX=63 NMIN=1 RSHARED=1 ORDER=1 TLATE=60 MARGIN=3 EVM=1 NW=6 CW=7 AW=2 V3SLEEP=1 WAKEK=1 SLEEPK=4 SLEND=0
python3 tools/prov.py v3/v3_memrtl_fix2.log -- bash -c "python3 v3/v3_memrtl.py > v3/v3_memrtl_fix2.log 2>&1"
