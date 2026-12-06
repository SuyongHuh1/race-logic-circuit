cd .
until grep -q DONE2 v3/s4d.jsonl; do sleep 10; done
for s in 1 2 3; do NUMBA_CACHE_DIR=/tmp/nb_s4base EVM=2 python v3/s4m.py base $s v3/s4m.jsonl; NUMBA_CACHE_DIR=/tmp/nb_s4d SIG1=0.5 GMAX=3 NMAX=127 EVM=2 python v3/s4m.py v14d $s v3/s4m.jsonl; done
echo DONE >> v3/s4m.jsonl
