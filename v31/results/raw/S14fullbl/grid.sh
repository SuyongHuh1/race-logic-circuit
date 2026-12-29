cd fullbl
run(){ python3 baselines_full.py "$@" >/dev/null; }
run mlp 4224 S7 101,102,103 '{"epochs": 200, "lr": 0.003}' grid.jsonl &
run mlp 4224 S7 101,102,103 '{"epochs": 200, "lr": 0.01}' grid.jsonl &
run fa7 4224 S7 101,102,103 '{"epochs": 200, "thr": 0.3}' grid.jsonl &
run fa7 4224 S7 101,102,103 '{"epochs": 200, "thr": 0.1}' grid.jsonl &
wait
run drtp7 4224 S7 101,102,103 '{"epochs": 200, "thr": 0.3}' grid.jsonl &
run drtp7 4224 S7 101,102,103 '{"epochs": 200, "thr": 0.1}' grid.jsonl &
run fa7 4224 S7 101,102,103 '{"epochs": 200, "thr": 0.5}' grid.jsonl &
run mlp 4224 S7 101,102,103 '{"epochs": 200, "lr": 0.001}' grid.jsonl &
wait
echo done
