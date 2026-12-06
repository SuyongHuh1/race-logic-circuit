cd .
E="env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2"
for c in tstall trup; do $E SN=100 python3 v3/st2v2.py $c v3/fa/seen.jsonl; done
echo DONE >> v3/fa/seen.jsonl
for c in tstall trup fin v15esc min2; do $E TSEED=20261209 S0=100 SN=200 python3 v3/st2v2.py $c v3/fa/conf.jsonl; done
echo DONE >> v3/fa/conf.jsonl
