cd .
export PYTHONPATH=. NUMBA_CACHE_DIR=/tmp/nb_s5 THETA=2,3 ORDER=1 SIG1=0.5 GMAX=3 NMAX=127 EVM=2
python v3/s5_r1.py v3/s5_r1.jsonl; echo R1DONE >> v3/s5.log
python v3/s5_x1.py; echo X1DONE >> v3/s5.log
python fault.py '[1,2,3,4,5]' '["dead","stuck","drift"]' '[0.05,0.1,0.2,0.3]' > v3/s5_fault.jsonl; echo FAULTDONE >> v3/s5.log
python r5_curve.py && mv r5_curve.json v3/s5_r5_curve.json; echo R5DONE >> v3/s5.log
for n in 127 63 31; do Q_NMAX=$n python dq2.py $n '[101,102,103,104,105,106,107]' >> v3/s5_bits.jsonl; done
for q in 2 4; do python dlocq.py q $q '[101,102,103,104,105,106,107]' >> v3/s5_bits.jsonl; done
for w in 1 0.5 0.25 0.125 0.0625; do python dlocq.py loc $w '[101,102,103,104,105,106,107]' >> v3/s5_loc.jsonl; done; echo BITSDONE >> v3/s5.log
python x3_sim.py && mv x3_sim.json v3/s5_x3_sim.json; echo X3DONE >> v3/s5.log
for w in 500 1000 2000 4000; do for s in 101 102 103; do WIN=$w python x3_win.py $s >> v3/s5_x3win.jsonl; done; done; echo X3WDONE >> v3/s5.log
python r10_div.py > v3/s5_r10.out && mv r10.json v3/s5_r10.json; echo R10DONE >> v3/s5.log
echo ALLDONE >> v3/s5.log
