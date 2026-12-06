cd .
for n in L3224 L3624 L4024 L4832 L6448 L8060; do python3 v3/b2s.py $n v3/b2s2.jsonl; echo "$n $(date +%H:%M)" >> v3/b2s2.log; done; echo DONE >> v3/b2s2.log
