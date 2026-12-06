cd .
python - <<'P' > /tmp/s1c_cmds.sh
import json
for n,sp in json.load(open('v3/s1c_steps.json')):
    env=f"NUMBA_CACHE_DIR=/tmp/nb_{n} SIG1={sp['SIG1']} GMAX={sp['GMAX']} NMAX={sp['NMAX']} EVM=2"
    print(f"{env} python v3/s1c.py {n} '{json.dumps(sp)}' 6000 v3/s1c.jsonl")
P
bash /tmp/s1c_cmds.sh
echo DONE >> v3/s1c.jsonl
