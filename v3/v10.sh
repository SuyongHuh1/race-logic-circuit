# V10 (pre-registered 2026-12-06 19:15 KST) simulation queue. Repo root.
cd "$(dirname "$0")/.."
L=v3/v10.log
for s in 102 103; do (cd nm && python3 nm_board.py sim $s 1024 nb_${s}_ne.npz) >> v3/v10.out 2>&1; done; echo "A5sim $(date +%H:%M)" >> $L
python3 v3/x1a.py dH_base v3/x1a.jsonl >> v3/v10.out 2>&1; python3 v3/x1a.py dfin v3/x1a.jsonl >> v3/v10.out 2>&1; echo "A1 $(date +%H:%M)" >> $L
for c in dH_Q4 dH_scap4 dH_scap6 dH_real; do python3 tools/prov.py v3/v10_hw_d.jsonl -- python3 v3/s3d21.py $c v3/v10_hw_d.jsonl >> v3/v10.out 2>&1; echo "$c $(date +%H:%M)" >> $L; done
python3 tools/prov.py v3/v10_hw_dev.jsonl -- bash v3/v10_t.sh >> v3/v10.out 2>&1; cp v3/v10_hw_dev.jsonl.prov.json v3/v10_hw_c.jsonl.prov.json; cp v3/v10_hw_dev.jsonl.prov.json v3/v10_hw_n.jsonl.prov.json
echo TDONE >> $L
python3 v3/ttmlp.py dev grid v3/ttmlp_dev.jsonl >> v3/v10.out 2>&1; echo "A4dev $(date +%H:%M)" >> $L
LR=$(python3 -c "
import json,collections
c=collections.Counter(); [c.update({r['lr']: int(r['ok'])}) for r in map(json.loads, open('v3/ttmlp_dev.jsonl'))]
print(sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0])")
echo "A4 lr $LR" >> $L; python3 v3/ttmlp.py test $LR v3/ttmlp_test.jsonl >> v3/v10.out 2>&1; echo "A4test $(date +%H:%M)" >> $L
python3 v3/s3m21.py mV3p_nR 101 v3/v10_gate_m.jsonl >> v3/v10.out 2>&1; python3 v3/v10_gate.py m >> v3/v10.log 2>&1; echo "Mgate $(date +%H:%M)" >> $L
python3 tools/prov.py v3/k1_m3.jsonl -- bash v3/v10_m3.sh >> v3/v10.out 2>&1
echo ALLDONE >> $L
