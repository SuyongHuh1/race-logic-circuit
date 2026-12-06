cd .
until grep -q DONE2 v3/s3m.jsonl; do sleep 10; done
for s in 101 102 103 104 105 106; do PYTHONPATH=. python v3/s3m.py mf $s v3/s3m.jsonl; done
echo DONE3 >> v3/s3m.jsonl
