cd "$(dirname "$0")/.."
for c in k2_acc1 k2_acc2 k2_acc3 k2_acc4 k2_ks3 k2_ks4 k2_ks6; do python3 v3/k2_r13.py $c v3/k2_r13.jsonl >> v3/k2.out 2>&1; echo "r13 $c $(date +%H:%M)" >> v3/k2.log; done
echo R13DONE >> v3/k2.log
