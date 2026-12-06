cd "$(dirname "$0")/.."
while ! grep -q SCALEDONE v3/k3.log 2>/dev/null; do sleep 30; done
for s in 101 102 103 104 105 106; do python3 v3/k3_m.py k3m_h1b1 $s v3/k3_hbm.jsonl >> v3/k3.out 2>&1; echo "hbm $s $(date +%H:%M)" >> v3/k3.log; done
echo HBMDONE >> v3/k3.log
