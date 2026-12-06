cd .
E="env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 UQ=2 UA=2 UE={\"EMAB\":\"4\",\"EMAS\":\"2\"}"
for c in V3a2 V3b2 V3a8; do
  $E SN=30 python3 v3/st2v21.py $c v3/v3_dev.jsonl
  $E TSEED=20261211 S0=300 SN=400 python3 v3/st2v21.py $c v3/v3_c.jsonl
  $E TSEED=20261213 S0=700 SN=400 python3 v3/st2v21.py $c v3/v3_n.jsonl
  echo "$c $(date +%H:%M)" >> v3/v3s2.log
done
echo TDONE >> v3/v3s2.log
for s in 101 102 103 104 105 106; do python3 v3/s3m21.py mV3a2 $s v3/s3m21.jsonl; done
echo MDONE >> v3/v3s2.log
