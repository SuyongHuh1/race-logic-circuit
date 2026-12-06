cd .
for c in Q2b Q4 Q2acc2 Q2acc3 Q2acc4 Q2acc6 Q2kcap1; do PYTHONPATH=. NUMBA_CACHE_DIR=/tmp/nb_s2b EVM=2 SIG0=2 SIG1=0.5 TLATE=120 GMAX=1 NMAX=127 python v3/st2.py $c v3/st2.jsonl; done
echo DONE >> v3/st2.jsonl
