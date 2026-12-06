cd .
for n in L1612P3 L1212P4 L3216; do echo "r3s $n $(date +%H:%M)" >> v3/r3s.log; NPROC=2 python3 v3/r3s.py $n v3/r3s.jsonl >> v3/r3s.out 2>&1; done
echo DONE $(date +%H:%M) >> v3/r3s.log
