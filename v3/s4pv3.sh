cd .
for c in q15 v3 v3_ks3 v3_ks5 f1; do for t in xor parity3; do
  seq 0 19 | xargs -P 2 -I{} python3 v3/s4p.py $c $t {} >> v3/s4pv3.jsonl
done; echo "$c $(date +%H:%M)" >> v3/s4pv3.log; done
echo DONE >> v3/s4pv3.log
