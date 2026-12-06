cd .
for c in dx dx_q2nocap dx_cell; do PYTHONPATH=. python v3/s3d.py $c v3/s3d.jsonl; done
echo DONE5 >> v3/s3d.jsonl
