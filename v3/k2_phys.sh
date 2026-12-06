cd "$(dirname "$0")/.."
while ! grep -q R13DONE v3/k2.log 2>/dev/null; do sleep 20; done
for n in 64 32 16 8; do NTAP=$n python3 v3/k2_phys.py a v3/k2_phys.jsonl >> v3/k2.out 2>&1; echo "a $n $(date +%H:%M)" >> v3/k2.log; done
for w in 0 500 1000 2000 4000; do WIN=$w python3 v3/k2_phys.py b v3/k2_phys.jsonl >> v3/k2.out 2>&1; echo "b $w $(date +%H:%M)" >> v3/k2.log; done
echo PHYSDONE >> v3/k2.log
