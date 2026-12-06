cd .
until grep -q DONE v3/s4d.jsonl; do sleep 10; done
NUMBA_CACHE_DIR=/tmp/nb_s4d SIG1=0.5 GMAX=3 NMAX=127 EVM=2 python v3/s4d.py v14_edge_rand v3/s4d.jsonl
NUMBA_CACHE_DIR=/tmp/nb_s4d SIG1=0.5 GMAX=3 NMAX=127 EVM=2 python v3/s4d.py v14_edge_stride v3/s4d.jsonl
echo DONE2 >> v3/s4d.jsonl
