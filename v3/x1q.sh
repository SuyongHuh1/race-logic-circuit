cd "$(dirname "$0")/.."
while ! grep -q MDONE v3/abl3.log 2>/dev/null; do sleep 60; done
for c in dfin dV3p; do python3 v3/x1q.py $c v3/x1q.jsonl; echo "$c $(date +%H:%M)" >> v3/abl3.log; done
echo XDONE >> v3/abl3.log
