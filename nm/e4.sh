cd "$(dirname "$0")/.."
for s in 101 102 103; do python3 nm/nm_run.py E4 $s nm/val.jsonl >> nm/val.out 2>&1; echo "E4 $s $(date +%H:%M)" >> nm/val.log; done
python3 nm/nm_mlp.py E4 val nm/mlp_val.jsonl >> nm/mlp.out 2>&1; echo "MV E4 $(date +%H:%M)" >> nm/val.log
echo E4DONE >> nm/val.log
