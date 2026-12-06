cd .
for s in 101 102 103 104 105 106; do for c in m14 m14_th3gm1 m14_ot3 mx mx_sig2 mx_cell; do PYTHONPATH=. python v3/s3m.py $c $s v3/s3m.jsonl; done; done
echo DONE >> v3/s3m.jsonl
