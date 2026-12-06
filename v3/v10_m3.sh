cd "$(dirname "$0")/.."
for s in 101 102 103 104 105 106; do env CRED=3 python3 v3/s3m21.py mV3p_nR $s v3/k1_m3.jsonl; echo "m3 $s $(date +%H:%M)" >> v3/v10.log; done
