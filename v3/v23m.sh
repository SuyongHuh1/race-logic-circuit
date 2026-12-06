cd .
for c in mL mL_g; do for s in 101 102 103 104 105 106; do python3 v3/s3m21.py $c $s v3/s3m21.jsonl; done; done
echo DONE4 >> v3/s3m21.jsonl
