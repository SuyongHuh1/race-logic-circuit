"""Greedy continuation of S1 combination: from kept state, try each remaining candidate; keep if non-inferior (lower > -5%p)."""
import json, subprocess, math, sys
sys.path.insert(0, 'v3'); from rstat import ci
def load(f):
    by = {}
    for l in open(f):
        if l.startswith('{'):
            r = json.loads(l); by.setdefault(r['c'], {})[(r['g'], r['f'])] = r
    return by
steps = json.load(open('v3/s1c_steps.json'))
kept = dict(steps[4][1]); kept_name = 'c4_gmax3'
import shutil
src = load('v3/s1c.jsonl')
with open('v3/s1g.jsonl', 'w') as fo:
    for r in src[kept_name].values(): fo.write(json.dumps(r) + '\n')
log = open('v3/s1g.log', 'a')
for name, ch in [('g_depth_lo', dict(depth='lo')), ('g_rmode1', dict(rmode=1)), ('g_order_seq', dict(order=1)), ('g_w24', dict(w=24))]:
    sp = dict(kept); sp.update(ch)
    env = f"NUMBA_CACHE_DIR=/tmp/nb_{name} SIG1={sp['SIG1']} GMAX={sp['GMAX']} NMAX={sp['NMAX']} EVM=2"
    subprocess.run(f"{env} python v3/s1c.py {name} '{json.dumps(sp)}' 6000 v3/s1g.jsonl", shell=True, check=True)
    by = load('v3/s1g.jsonl'); n, b10, b01, d, lo, hi, p = ci(by[name], by[kept_name])
    keep = lo > -5.0
    log.write(json.dumps(dict(step=name, vs=kept_name, succ=sum(r['ok'] for r in by[name].values()), base=sum(r['ok'] for r in by[kept_name].values()),
                              a_only=b10, b_only=b01, diff=d, lo=lo, hi=hi, p=p, keep=keep, spec=sp)) + '\n'); log.flush()
    if keep: kept, kept_name = sp, name
json.dump(kept, open('v3/spec_s1.json', 'w')); log.write('FINAL ' + kept_name + ' ' + json.dumps(kept) + '\n'); log.close()
