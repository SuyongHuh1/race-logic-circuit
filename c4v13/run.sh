cd .
CONDS="xorshift:stride numpy:stride xorshift:shuffle numpy:shuffle xorshift:seq"
batch(){ # task-prefix E
  for c in $CONDS; do r=${c%%:*}; o=${c##*:}; for s in $(seq 0 39); do
    if [ "$1" = parity3 ]; then echo "$r $o parity3 $s $2"; else echo "$r $o r5x2_$s $s $2"; fi; done; done | \
  xargs -P 2 -L1 sh -c 'EVM=2 python c4v13b.py $0 $1 $2 $3 $4' >> c4v13/res.jsonl 2>>c4v13/err.log
}
capfrac(){ python -c "
import json,sys
R=[json.loads(l) for l in open('c4v13/res.jsonl') if l.startswith('{')]
R=[r for r in R if (r['task']=='parity3')==('$1'=='parity3') and r['E']==$2]
print(1 if any(sum(not r['stop'] for r in R if (r['rand'],r['order'])==k)>2 for k in set((r['rand'],r['order']) for r in R)) else 0)"; }
for T in parity3 r5x2; do
  batch $T 1500
  if [ "$(capfrac $T 1500)" = 1 ]; then batch $T 3000; fi
done
echo DONE >> c4v13/res.jsonl
