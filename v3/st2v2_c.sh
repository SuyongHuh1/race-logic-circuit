cd .
for c in fin fin_ideal; do env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 python v3/st2v2.py $c v3/st2v2.jsonl; done
echo DONEC >> v3/st2v2.jsonl
