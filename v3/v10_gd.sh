# V11 provenance rerun of the V10 digits gate (RRES/NE_T unset must reproduce stored rows). Repo root.
cd "$(dirname "$0")/.."
for c in dH_base dfin; do python3 v3/s3d21.py $c v3/v10_gate_d.jsonl; done
