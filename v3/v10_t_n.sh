# V11 provenance rerun of v3/v10_hw_n.jsonl (same commands as v3/v10_t.sh, one result file per run). Repo root.
cd "$(dirname "$0")/.."
E="env -i PATH=$PATH HOME=$HOME EVM=2 TLATE=120 GMAX=1 NMAX=127 TOKMODE=2 TOKK=3 TOKA=0.2 TOKMIN=2 UQ=2 UA=2 UE={\"EMAB\":\"4\",\"EMAS\":\"2\"}"
for c in H_ks3 H_ks4 H_scap8 H_scap10 H_acc1 H_acc4; do $E TSEED=20261213 S0=700 SN=400 python3 v3/st2v21.py $c v3/v10_hw_n.jsonl; done
