cd .
E="env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 UQ=2 UA=2 UE={\"EMAB\":\"4\",\"EMAS\":\"2\"}"
for c in V3p_nR V3p_LF; do
  $E SN=30 python3 v3/st2v21.py $c v3/v3_dev.jsonl
  $E TSEED=20261211 S0=300 SN=400 python3 v3/st2v21.py $c v3/v3_c.jsonl
  $E TSEED=20261213 S0=700 SN=400 python3 v3/st2v21.py $c v3/v3_n.jsonl
  echo "$c $(date +%H:%M)" >> v3/abl3.log
done
echo TDONE >> v3/abl3.log
for c in dV3p_nR dV3p_LF; do python3 v3/s3d21.py $c v3/s3d21.jsonl; echo "$c $(date +%H:%M)" >> v3/abl3.log; done
echo DDONE >> v3/abl3.log
for c in mF1R mV3p_LF; do for s in 101 102 103 104 105 106; do python3 v3/s3m21.py $c $s v3/s3m21.jsonl; done; echo "$c $(date +%H:%M)" >> v3/abl3.log; done
echo MDONE >> v3/abl3.log
