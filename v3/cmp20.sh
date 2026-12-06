cd .
for c in v15 fin cell min2 v15esc v15nocap; do env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 SN=100 python v3/st2v2.py $c v3/cmp20.jsonl; done
echo DONE >> v3/cmp20.jsonl
