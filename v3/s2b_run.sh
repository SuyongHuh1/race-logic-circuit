cd .
for c in base cont16 gauss_edge gauss_cell slot_edge b3 Q2 nmax63 nmax31; do PYTHONPATH=. NUMBA_CACHE_DIR=/tmp/nb_s2b EVM=2 SIG0=2 SIG1=0.5 TLATE=120 GMAX=1 NMAX=127 python v3/s2b.py $c v3/s2b.jsonl; done
echo DONE >> v3/s2b.jsonl
