cd .
for c in d14_sig2 d14_gmax1 d14_th3 d14_cell d14_q2; do PYTHONPATH=. python v3/s3d.py $c v3/s3d.jsonl; done
echo DONE4 >> v3/s3d.jsonl
