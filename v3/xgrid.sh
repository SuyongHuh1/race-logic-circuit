cd .
E="env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 UQ=2 UA=2 UE={\"EMAB\":\"4\",\"EMAS\":\"2\"}"
for b in v15 v20 v21 v22 E F1; do for v in "" _S _R _SR; do
  python3 v3/s3d21.py X_${b}${v} v3/xgrid_d.jsonl
  $E SN=30 python3 v3/st2v21.py X_${b}${v} v3/xgrid_tdev.jsonl
  $E TSEED=20261211 S0=300 SN=400 python3 v3/st2v21.py X_${b}${v} v3/xgrid_tc.jsonl
  echo "$b$v done $(date +%H:%M)" >> v3/xgrid.log
done; done
echo ALLDONE >> v3/xgrid.log
