cd "$(dirname "$0")/.."
for s in 101 102 103 104 105 106; do python3 nm/nm_run.py E1 $s nm/test.jsonl test >> nm/test.out 2>&1; echo "T $s $(date +%H:%M)" >> nm/val.log; done
for e in E1 count; do python3 nm/nm_mlp.py $e val nm/mlp_val.jsonl >> nm/mlp.out 2>&1; echo "MV $e $(date +%H:%M)" >> nm/val.log; done
for e in E1 count; do python3 nm/nm_mlp.py $e test nm/mlp_test.jsonl >> nm/mlp.out 2>&1; echo "MT $e $(date +%H:%M)" >> nm/val.log; done
echo FDONE >> nm/val.log
