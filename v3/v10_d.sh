# V11 provenance rerun of v3/v10_hw_d.jsonl: all four digits conditions under one record. Repo root.
cd "$(dirname "$0")/.."
for c in dH_Q4 dH_scap4 dH_scap6 dH_real; do python3 v3/s3d21.py $c v3/v10_hw_d.jsonl; done
