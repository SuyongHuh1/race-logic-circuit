cd "$(dirname "$0")/.."
E="env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 UQ=2 UA=2 UE={\"EMAB\":\"4\",\"EMAS\":\"2\"}"
# regression (CRED=0) then PA(3), PS(4)
for k in 0 3 4; do
  env CRED=$k python3 v3/s3d21.py dH_base v3/k1_d$k.jsonl; echo "d$k $(date +%H:%M)" >> v3/k1.log
  $E CRED=$k SN=30 python3 v3/st2v21.py H_base v3/k1_dev$k.jsonl; echo "dev$k $(date +%H:%M)" >> v3/k1.log
  [ $k = 0 ] && continue
  $E CRED=$k TSEED=20261211 S0=300 SN=400 python3 v3/st2v21.py H_base v3/k1_c$k.jsonl
  $E CRED=$k TSEED=20261213 S0=700 SN=400 python3 v3/st2v21.py H_base v3/k1_n$k.jsonl; echo "cn$k $(date +%H:%M)" >> v3/k1.log
done
echo TDONE >> v3/k1.log
