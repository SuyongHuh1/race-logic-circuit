jobs_list=()
for t in S4 S6 S7 C8 P6; do
  jobs_list+=("mlp|$t|{\"epochs\": 200, \"lr\": 0.01}")
  jobs_list+=("fa7|$t|{\"epochs\": 200, \"thr\": 0.5}")
  jobs_list+=("drtp7|$t|{\"epochs\": 200, \"thr\": 0.3}")
done
for j in "${jobs_list[@]}"; do
  IFS='|' read m t hp <<< "$j"
  while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 1; done
  python3 baselines_full.py $m 4224 $t 101,102,103,104,105,106,107,108,109,110 "$hp" full_4224.jsonl > /dev/null &
done
wait
