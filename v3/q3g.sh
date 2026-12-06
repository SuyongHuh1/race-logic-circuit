cd .
for c in db_80 db_64_48 db_128; do PYTHONPATH=. python v3/s3d.py $c v3/s3d.jsonl; done
echo DONE7 >> v3/s3d.jsonl
