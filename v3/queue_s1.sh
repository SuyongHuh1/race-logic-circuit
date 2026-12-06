cd .
until grep -q DONE c4v13/res.jsonl; do sleep 30; done
O=v3/s1.jsonl
for c in base M2 M3 M4 M9 M12 init_10_90 init_35_45 th12 th23 th1234 fan4 fan8 w24 w48 depth_lo rmode1 order1; do EVM=2 python v3/s1.py $c 6000 $O; done
SIG0=4 EVM=2 python v3/s1.py sig0_4 6000 $O
SIG0=16 EVM=2 python v3/s1.py sig0_16 6000 $O
SIG1=0.5 EVM=2 python v3/s1.py sig1_05 6000 $O
SIG1=2 EVM=2 python v3/s1.py sig1_2 6000 $O
NUMBA_CACHE_DIR=/tmp/nb_g3 GMAX=3 EVM=2 python v3/s1.py gmax3 6000 $O
NUMBA_CACHE_DIR=/tmp/nb_g15 GMAX=15 EVM=2 python v3/s1.py gmax15 6000 $O
NUMBA_CACHE_DIR=/tmp/nb_n127 NMAX=127 EVM=2 python v3/s1.py nmax127 6000 $O
NUMBA_CACHE_DIR=/tmp/nb_n255 NMAX=255 EVM=2 python v3/s1.py nmax255 6000 $O
echo DONE >> $O
