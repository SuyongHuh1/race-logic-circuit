cd .
for c in mfin mk5_s0 mbc; do for s in 101 102; do python3 v3/diag3m.py $c $s v3/diag3m.jsonl; done; done
echo DIAGDONE >> v3/diag3m.jsonl
python3 v3/s3d21.py dv20 v3/s3d21.jsonl
for s in 101 102 103 104 105 106; do python3 v3/s3m21.py mv20 $s v3/s3m21.jsonl; done
echo DONE3 >> v3/s3m21.jsonl
