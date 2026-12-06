cd .
for E in 1500 3000; do for c in "xorshift seq" "numpy seq" "xorshift shuffle" "xorshift stride"; do for s in $(seq 0 39); do echo "$c $s $E"; done; done; done | \
 xargs -P $(nproc) -L1 sh -c 'EVM=2 python c4v2.py $0 $1 $2 $3' >> c4v2/res.jsonl 2>>c4v2/err.log
echo DONE >> c4v2/res.jsonl
