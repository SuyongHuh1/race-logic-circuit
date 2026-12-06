cd .
for c in v15f6_e2000 d14_e2000; do PYTHONPATH=. python v3/s3d.py $c v3/s3d.jsonl; done
echo DONE3 >> v3/s3d.jsonl
