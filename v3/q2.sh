cd "$(dirname "$0")/.."
while ! grep -q ALLDONE v3/v7.log 2>/dev/null; do sleep 30; done
rm -f v3/x1q_rerun.jsonl
python3 tools/prov.py v3/x1q_rerun.jsonl -- bash -c "python3 v3/x1q.py dH_base v3/x1q_rerun.jsonl && python3 v3/x1q.py dfin v3/x1q_rerun.jsonl"; echo "x1q $(date +%H:%M)" >> v3/q2.log
python3 tools/prov.py r6_data_v3.json -- python3 v3/k2_fig.py > v3/k2_rerun.out 2>&1; echo "k2 $(date +%H:%M)" >> v3/q2.log
echo Q2DONE >> v3/q2.log
