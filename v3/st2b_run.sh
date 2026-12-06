cd .
for c in fin fin_ideal fin_rand_ideal fin_order_ideal; do PYTHONPATH=. NUMBA_CACHE_DIR=/tmp/nb_s2b EVM=2 SIG0=2 SIG1=0.5 TLATE=120 GMAX=1 NMAX=127 python v3/st2.py $c v3/st2.jsonl; done
echo DONE2 >> v3/st2.jsonl
