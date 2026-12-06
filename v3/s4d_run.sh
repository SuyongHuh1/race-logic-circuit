cd .
until grep -q DONE v3/s6_size.jsonl; do sleep 20; done
for c in base th23 rmode1 order1; do NUMBA_CACHE_DIR=/tmp/nb_s4base EVM=2 python v3/s4d.py $c v3/s4d.jsonl; done
NUMBA_CACHE_DIR=/tmp/nb_s4a SIG1=0.5 EVM=2 python v3/s4d.py sig1_05 v3/s4d.jsonl
NUMBA_CACHE_DIR=/tmp/nb_s4b GMAX=3 EVM=2 python v3/s4d.py gmax3 v3/s4d.jsonl
NUMBA_CACHE_DIR=/tmp/nb_s4c NMAX=127 EVM=2 python v3/s4d.py nmax127 v3/s4d.jsonl
NUMBA_CACHE_DIR=/tmp/nb_s4d SIG1=0.5 GMAX=3 NMAX=127 EVM=2 python v3/s4d.py all_v14 v3/s4d.jsonl
echo DONE >> v3/s4d.jsonl
