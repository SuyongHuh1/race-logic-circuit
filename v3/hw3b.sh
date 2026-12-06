cd "$(dirname "$0")/.."
python3 v3/s3d21.py dH_acc2cell v3/hw3_d.jsonl; echo "dH_acc2cell $(date +%H:%M)" >> v3/hw3.log
for c in mH_acc2 mH_cell mH_acc2cell; do for s in 101 102 103 104 105 106; do python3 v3/s3m21.py $c $s v3/s3m21.jsonl; done; echo "$c $(date +%H:%M)" >> v3/hw3.log; done
echo MDONE >> v3/hw3.log
