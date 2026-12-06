cd .
python3 v3/s3m21.py mfin 101 v3/s3m21.jsonl
for c in mk3 mk4 mk5 mk5_s0; do for s in 101 102 103 104 105 106; do python3 v3/s3m21.py $c $s v3/s3m21.jsonl; done; done
echo DONE >> v3/s3m21.jsonl
