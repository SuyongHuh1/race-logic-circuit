cd "$(dirname "$0")/.."
while ! grep -q TDONE v3/k1.log 2>/dev/null; do sleep 30; done
for k in 4 3; do for s in 101 102 103 104 105 106; do
  env CRED=$k python3 v3/s3m21.py mV3p_nR $s v3/k1_m$k.jsonl; echo "m$k $s $(date +%H:%M)" >> v3/k1.log
done; done
echo MDONE >> v3/k1.log
