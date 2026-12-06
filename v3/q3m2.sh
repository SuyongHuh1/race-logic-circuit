cd .
for s in 101 102 103 104 105 106; do for c in m14_th3 m14_gm1 mm_80 mm_rf5 mm_rf9 mm_e1000; do PYTHONPATH=. python v3/s3m.py $c $s v3/s3m.jsonl; done; done
echo DONE2 >> v3/s3m.jsonl
