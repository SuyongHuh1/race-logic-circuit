cd .
export PYTHONPATH=. NUMBA_CACHE_DIR=/tmp/nb_s5 THETA=2,3 ORDER=1 SIG1=0.5 GMAX=3 NMAX=127 EVM=2
python v3/s5_r10m.py > v3/s5_r10m.out 2>&1
python r10_diag.py > v3/s5_r10diag.out 2>&1 && python r10_diag_an.py > v3/s5_r10diag_an.out 2>&1 && cp r10_diag.json v3/s5_r10_diag.json && cp r10_diag.npz v3/s5_r10_diag.npz
echo DONE >> v3/s5_r10b.done
