cd .
E="env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 UQ=2 UA=2 UE={\"EMAB\":\"4\",\"EMAS\":\"2\"}"
for c in X_v15_R X_v22_R X_v21 X_v15 X_v22; do $E TSEED=20261213 S0=700 SN=400 python3 v3/st2v21.py $c v3/xgrid_tn.jsonl; done
for c in mX_v15_R mX_v22_R; do for s in 101 102 103 104 105 106; do python3 v3/s3m21.py $c $s v3/s3m21.jsonl; done; done
echo DONE5 >> v3/s3m21.jsonl
