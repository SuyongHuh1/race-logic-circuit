cd .
for n in L6448 L4832 L8060; do python3 v3/b2s.py $n v3/b2s.jsonl; echo "b2s $n $(date +%H:%M)" >> v3/b23s.log; done
for n in L3216 L6448 L8060; do python3 v3/b3s.py $n v3/b3s.jsonl; echo "b3s $n $(date +%H:%M)" >> v3/b23s.log; done
echo DONE >> v3/b23s.log
