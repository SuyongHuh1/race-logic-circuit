cd .
for c in fin fin_ideal; do PYTHONPATH=. NUMBA_CACHE_DIR=/tmp/nb_s2b EVM=2 SIG0=2 SIG1=0.5 TLATE=120 GMAX=1 NMAX=127 python v3/test15.py $c v3/test15.jsonl; done
echo DONE >> v3/test15.jsonl
