cd .
( for c in p14 p14_tl40 p15 p15_km4 p15_km6 p15_ke2 p15_kcap2 p15_ntap128 p15_tl130 p15_small p15_fan6; do for t in xor parity3; do for s in $(seq 0 19); do echo "$c $t $s"; done; done; done ) | \
  xargs -P 2 -L1 sh -c 'PYTHONPATH=. python v3/s4p.py $0 $1 $2' >> v3/s4p.jsonl 2>> v3/s4p.err
echo DONE >> v3/s4p.jsonl
