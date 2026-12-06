"""Audit follow-up: training cost of v3.0 vs v1.5. Truth tables: v3/test30.jsonl (330 new tables, simulator), frames = epochs*N + sleep frames.
Physical boards: B1-N (v3/b1nv3.json vs v3/b1n15.json), per-network median wall time to stop on the board."""
import json, numpy as np
R = [json.loads(l) for l in open('v3/test30.jsonl')]; D = {(r['c'], r['g'], r['f']): r for r in R}
keys = [(g, f) for (c, g, f) in D if c == 'H_base' and ('X_v15', g, f) in D and D[('H_base', g, f)]['ok'] and D[('X_v15', g, f)]['ok']]
ep = np.array([D[('H_base',) + k]['epochs'] / max(D[('X_v15',) + k]['epochs'], 1) for k in keys])
fr = np.array([(D[('H_base',) + k]['epochs'] * D[('H_base',) + k]['N'] + D[('H_base',) + k]['sframes']) / max(D[('X_v15',) + k]['epochs'] * D[('X_v15',) + k]['N'] + D[('X_v15',) + k].get('sframes', 0), 1) for k in keys])
g = lambda a: float(np.exp(np.mean(np.log(np.maximum(a, 1e-9)))))
out = dict(truth_tables=dict(n=len(keys), epochs_ratio_geomean=round(g(ep), 3), frames_ratio_geomean=round(g(fr), 3), frames_ratio_median=round(float(np.median(fr)), 3)))
a = json.load(open('v3/b1n15.json')); b = json.load(open('v3/b1nv3.json'))
for t, nm in (('x', 'xor'), ('p', 'parity3')):
    A = [v['us_med'] for k, v in a.items() if k[2] == t]; B = [v['us_med'] for k, v in b.items() if k[2] == t]
    out['board_' + nm] = dict(v15_us=A, v3_us=B, ratio_geomean=round(g(np.array(B)) / g(np.array(A)), 2), ratio_of_medians=round(float(np.median(B) / np.median(A)), 2), v15_median=float(np.median(A)), v3_median=float(np.median(B)))
print(json.dumps(out, indent=1)); json.dump(out, open('v3/epoch_cost.json', 'w'), indent=1)
# Images: both versions run a fixed number of epochs; v3.0 adds the sleep-replay frames.
import sys; sys.path.insert(0, "."); import dgray as d
R = [json.loads(l) for l in open('v3/s3d21.jsonl') if l.strip()]
x = [r['sframes'] for r in R if r['c'] == 'dV3p_nR']   # = dH_base (bit-identical)
out['digits_frames_ratio'] = round(1 + float(np.mean(x)) / (1000 * len(d.tr)), 3)
M = [json.loads(l) for l in open('v3/s3m21.jsonl') if l.startswith('{')]
y = [r['sframes'] for r in M if r['c'] == 'mV3p_nR']
out['mnist_frames_ratio'] = round(1 + float(np.mean(y)) / (500 * 4096), 3)
print(out['digits_frames_ratio'], out['mnist_frames_ratio']); json.dump(out, open('v3/epoch_cost.json', 'w'), indent=1)
