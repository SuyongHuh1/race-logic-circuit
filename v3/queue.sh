cd .
until grep -q DONE c4v13/res.jsonl; do sleep 30; done
EVM=2 python v3/v3h.py 6000 v3/v3h.jsonl 2> v3/v3h.err
echo DONE >> v3/v3h.jsonl
( for s in $(seq 0 19); do echo "12,12,12,12 parity3 $s"; echo "16,16,16,16 parity3 $s"; echo "16,16 xor $s"; done ) | \
  xargs -P 2 -L1 sh -c 'PHYS_V3=1 PHYS_L=$0 B1E=3000 EVM=600 python b1_size.py $1 0 0 $2' >> v3/size.jsonl 2>> v3/size.err
echo DONE >> v3/size.jsonl
