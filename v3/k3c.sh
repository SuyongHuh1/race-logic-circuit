cd "$(dirname "$0")/.."
for s in 102 103; do python3 v3/k3_m.py k3_L640 $s v3/k3_scale.jsonl >> v3/k3.out 2>&1; echo "L640 $s $(date +%H:%M)" >> v3/k3.log; done
echo L640DONE >> v3/k3.log
