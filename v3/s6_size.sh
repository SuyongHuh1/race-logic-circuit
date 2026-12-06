cd .
until grep -q DONE v3/s2.jsonl; do sleep 20; done
( for s in $(seq 0 19); do for L in "16,16 xor" "24,24 xor" "12,12,12 parity3" "16,16,16 parity3"; do echo "$L $s"; done; done ) | \
  xargs -P 2 -L1 sh -c 'NUMBA_CACHE_DIR=/tmp/nb_s6 PHYS_V3=1 PHYS_V14=1 PHYS_L=$0 SIG1=0.5 GMAX=3 B1E=3000 EVM=600 python b1_size.py $1 0 0 $2' >> v3/s6_size.jsonl 2>> v3/s6_size.err
echo DONE >> v3/s6_size.jsonl
