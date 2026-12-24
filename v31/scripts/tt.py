"""S8 truth tables: st2v21 H_base dev 330 with the M1 late-rail rule (TLATE = 20 x cell layers), ORDPAD env selects order.
Usage (repo root): ORDPAD=0|1 python3 tt.py <out.jsonl>   (runs only the groups not yet in out; ~160 s per call)"""
import sys, os, json, subprocess, math
out = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
# (group, TLATE) per the M1 rule as in S1 ruleB2: layers = ceil(log2 nin)+1 hidden + 1 output; xor [24,24] 3 layers, parity3 4
G = [('3x1', 80), ('4x1', 80), ('4x2', 80), ('5x1', 100), ('5x2', 100), ('6x1', 100), ('6x2', 100), ('7x1', 100), ('7x2', 100), ('xor', 60), ('par', 80)]
done = {}
if os.path.exists(out):
    for l in open(out): q = json.loads(l); done[q['g']] = done.get(q['g'], 0) + 1
if os.environ.get('TLMAP'): _m = json.loads(os.environ['TLMAP']); G = [(g, _m.get(g, tl)) for g, tl in G]
if os.environ.get('TLFIX'): G = [(g, int(os.environ['TLFIX'])) for g, _ in G]
for g, tl in G:
    if done.get(g, 0) >= 30: continue
    print('group', g, tl, flush=True)
    env = dict(os.environ, TLATE=str(tl), NUMBA_CACHE_DIR=f'/tmp/nbc_TL{tl}', ONLYG=g)
    subprocess.run(['python3', os.path.join(HERE, 'tt_one.py'), out, str(tl)], env=env)
