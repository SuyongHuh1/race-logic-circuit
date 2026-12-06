cd .
for c in base cont16 gauss_edge gauss_cell b3 slot_edge Q2 Q4 nmax31 nmax63; do NUMBA_CACHE_DIR=/tmp/nb_s2 SIG1=0.5 GMAX=3 NMAX=127 EVM=2 python v3/s2.py $c v3/s2.jsonl; done
echo DONE >> v3/s2.jsonl
