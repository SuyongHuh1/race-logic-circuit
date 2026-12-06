cd "$(dirname "$0")/.."
for s in 101 102 103; do for e in E1 E2 E3; do
  grep -q "\"enc\": \"$e\", \"seed\": $s" nm/val.jsonl 2>/dev/null && continue
  python3 nm/nm_run.py $e $s nm/val.jsonl >> nm/val.out 2>&1; echo "$e $s $(date +%H:%M)" >> nm/val.log
done; done
echo VDONE >> nm/val.log
