cd "$(dirname "$0")/.."
E="env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 UQ=2 UA=2 UE={\"EMAB\":\"4\",\"EMAS\":\"2\"}"
for c in H_base H_ideal X_v15; do
  $E TSEED=20261215 TBASE=15000 S0=2000 SN=30 python3 v3/st2v21.py $c v3/test30.jsonl
  echo "$c $(date +%H:%M)" >> v3/test30.log
done
echo DONE >> v3/test30.log
