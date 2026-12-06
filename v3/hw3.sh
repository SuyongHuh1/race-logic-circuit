cd "$(dirname "$0")/.."
E="env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 UQ=2 UA=2 UE={\"EMAB\":\"4\",\"EMAS\":\"2\"}"
for c in dH_base dH_cell dH_ideal dH_gauss dH_nmax63 dH_nmax255 dH_acc2 dH_acc3 dH_sqb2 dH_sqb4 dH_sqb6 dH_scap8 dH_scap10 dH_tie; do python3 v3/s3d21.py $c v3/hw3_d.jsonl; echo "$c $(date +%H:%M)" >> v3/hw3.log; done
echo DDONE >> v3/hw3.log
python3 v3/mbv3.py > v3/mbv3.out 2>&1; echo "MB $(date +%H:%M)" >> v3/hw3.log
for c in H_base H_gauss_e H_gauss_c H_edge H_ideal H_Q1 H_Q4 H_nmax63 H_nmax255 H_acc3 H_accF H_sqb2 H_sqb4 H_scap4 H_scap6 H_tie H_cont16; do
  $E SN=30 python3 v3/st2v21.py $c v3/hw3_dev.jsonl
  $E TSEED=20261211 S0=300 SN=400 python3 v3/st2v21.py $c v3/hw3_c.jsonl
  $E TSEED=20261213 S0=700 SN=400 python3 v3/st2v21.py $c v3/hw3_n.jsonl
  echo "$c $(date +%H:%M)" >> v3/hw3.log
done
echo TDONE >> v3/hw3.log
