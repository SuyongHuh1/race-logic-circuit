cd "$(dirname "$0")/.."
for c in k3_h0 k3_h1b1 k3_h1b2 k3_h1b3 k3_h2b2 k3_h3b2; do python3 v3/k3_hb.py $c v3/k3_hb.jsonl >> v3/k3.out 2>&1; echo "hb $c $(date +%H:%M)" >> v3/k3.log; done
echo HBDONE >> v3/k3.log
for L in 40 160 320; do for s in 101 102 103; do python3 v3/k3_m.py k3_L$L $s v3/k3_scale.jsonl >> v3/k3.out 2>&1; echo "L$L $s $(date +%H:%M)" >> v3/k3.log; done; done
python3 v3/k3_m.py k3_L640 101 v3/k3_scale.jsonl >> v3/k3.out 2>&1; echo "L640 101 $(date +%H:%M)" >> v3/k3.log
echo SCALEDONE >> v3/k3.log
