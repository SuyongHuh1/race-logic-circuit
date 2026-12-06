cd "$(dirname "$0")/.."
while ! grep -q PHYSDONE v3/k2.log 2>/dev/null; do sleep 20; done
for B in 8 32 128; do for p in 1 0.25; do python3 v3/k2_b6.py spsa $B $p 101,102,103 v3/k2_b6grid.jsonl >> v3/k2.out 2>&1; done; done
best=$(python3 -c "
import json,collections
R=collections.defaultdict(list)
for l in open('v3/k2_b6grid.jsonl'): r=json.loads(l); R[(r['B'],r['pu'])].append(r['val'])
b=max(R,key=lambda k:sum(R[k])/len(R[k])); print(b[0],b[1])")
echo "b6 grid best $best $(date +%H:%M)" >> v3/k2.log
python3 v3/k2_b6.py spsa $best 101,102,103,104,105,106,107,108,109,110,111,112,113,114,115 v3/k2_b6.jsonl >> v3/k2.out 2>&1
python3 v3/k2_b6.py cma 101,102,103,104,105 v3/k2_b6.jsonl >> v3/k2.out 2>&1; echo "b6 done $(date +%H:%M)" >> v3/k2.log
python3 v3/k2_drift.py v3/k2_drift.jsonl >> v3/k2.out 2>&1; echo "drift done $(date +%H:%M)" >> v3/k2.log
echo ALLK2 >> v3/k2.log
