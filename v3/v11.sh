# V11: provenance reruns (old files kept as *.prev for comparison). Repo root.
cd "$(dirname "$0")/.."
L=v3/v11.log; : > $L
for f in r2_results.json v3/v10_gate_m.jsonl v3/v10_gate_d.jsonl v3/v10_hw_d.jsonl v3/v10_hw_c.jsonl v3/v10_hw_n.jsonl; do mv $f $f.prev; [ -f $f.prov.json ] && mv $f.prov.json $f.prov.json.prev; done
python3 tools/prov.py r2_results.json -- python3 r2_baselines.py > v3/v11_r2.out 2>&1; echo "r2 $(date +%H:%M:%S)" >> $L
python3 tools/prov.py v3/v10_gate_m.jsonl -- python3 v3/s3m21.py mV3p_nR 101 v3/v10_gate_m.jsonl > v3/v11_gm.out 2>&1; echo "gm $(date +%H:%M:%S)" >> $L
python3 tools/prov.py v3/v10_gate_d.jsonl -- bash v3/v10_gd.sh > v3/v11_gd.out 2>&1; echo "gd $(date +%H:%M:%S)" >> $L
python3 v3/v10_gate.py m > v3/v10_gate.out 2>&1; echo "gate $(tail -1 v3/v10_gate.out) $(date +%H:%M:%S)" >> $L
python3 tools/prov.py v3/v10_hw_d.jsonl -- bash v3/v10_d.sh > v3/v11_d.out 2>&1; echo "d $(date +%H:%M:%S)" >> $L
python3 tools/prov.py v3/v10_hw_c.jsonl -- bash v3/v10_t_c.sh > v3/v11_c.out 2>&1; echo "c $(date +%H:%M:%S)" >> $L
python3 tools/prov.py v3/v10_hw_n.jsonl -- bash v3/v10_t_n.sh > v3/v11_n.out 2>&1; echo "n $(date +%H:%M:%S)" >> $L
echo ALLDONE >> $L
