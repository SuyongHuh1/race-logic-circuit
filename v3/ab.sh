cd .
E="env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 UQ=2 UA=2 UE={\"EMAB\":\"4\",\"EMAS\":\"2\"}"
for c in U8R U8 G5 G3; do
  $E SN=30 python3 v3/st2v21.py $c v3/ab_dev.jsonl
  $E TSEED=20261211 S0=300 SN=400 python3 v3/st2v21.py $c v3/ab_c.jsonl
  $E TSEED=20261213 S0=700 SN=400 python3 v3/st2v21.py $c v3/ab_n.jsonl
  echo "$c $(date +%H:%M)" >> v3/ab.log
done
echo TDONE >> v3/ab.log
