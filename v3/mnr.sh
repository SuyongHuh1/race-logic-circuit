cd "$(dirname "$0")/.."
while ! grep -q XDONE v3/abl3.log 2>/dev/null; do sleep 60; done
for s in 101 102 103 104 105 106; do python3 v3/s3m21.py mV3p_nR $s v3/s3m21.jsonl; done; echo "mV3p_nR $(date +%H:%M)" >> v3/abl3.log
echo NDONE >> v3/abl3.log
