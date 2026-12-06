cd "$(dirname "$0")/.."
E="env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 UQ=2 UA=2 UE={\"EMAB\":\"4\",\"EMAS\":\"2\"}"
while pgrep -f "st2v21.py H_base v3/k1_dev3" > /dev/null; do sleep 10; done
echo "dev3 $(date +%H:%M)" >> v3/k1.log
env CRED=4 python3 v3/s3d21.py dH_base v3/k1_d4.jsonl; echo "d4 $(date +%H:%M)" >> v3/k1.log
$E CRED=4 SN=30 python3 v3/st2v21.py H_base v3/k1_dev4.jsonl; echo "dev4 $(date +%H:%M)" >> v3/k1.log
for s in 101 102 103 104 105 106; do env CRED=4 python3 v3/s3m21.py mV3p_nR $s v3/k1_m4.jsonl; echo "m4 $s $(date +%H:%M)" >> v3/k1.log; done
$E CRED=4 TSEED=20261211 S0=300 SN=400 python3 v3/st2v21.py H_base v3/k1_c4.jsonl; echo "c4 $(date +%H:%M)" >> v3/k1.log
$E CRED=4 TSEED=20261213 S0=700 SN=400 python3 v3/st2v21.py H_base v3/k1_n4.jsonl; echo "n4 $(date +%H:%M)" >> v3/k1.log
echo ALLDONE >> v3/k1.log
