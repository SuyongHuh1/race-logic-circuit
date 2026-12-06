cd .
bash v3/test15_run.sh
for c in d14 v15 v15_q1 v15_sig8 v15_gmax3 v15_th23 v15_fan6 v15_edge; do PYTHONPATH=. python v3/s3d.py $c v3/s3d.jsonl; done
echo DONE >> v3/s3d.jsonl
