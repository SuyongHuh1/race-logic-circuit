"""Stage 6: longer v1.5 RTL checks on dev tables (5x1 f0 = board task, 6x2 f0, 7x1 f0) + negative control (RTL margin 3 -> 4)."""
import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'v2')
import gen_p2, json, math
from v12test import tables
T = {(t['g'], t['f']): t for t in tables(seed=20261203, groups=((5, 1), (6, 2), (7, 1)), base=3000)}
out = []
for g in ['5x1', '6x2', '7x1']:
    it = T[(g, 0)]; L = [24 + 12 * (it['nout'] - 1)] * (math.ceil(math.log2(it['nin'])) + 1)
    kw = dict(cell='rtl/race_cell3.v', netkw=dict(skip=False, disjoint_out=True, fan_in=5), n_init=(10, 30), XY=(it['X'], it['Y']), maxcyc=60_000_000)
    r = gen_p2.run('xor', L, (3,), it['seed'], 6000, f'v15_{g}', **kw)
    m = gen_p2.run('xor', L, (3,), it['seed'], 6000, f'v15_{g}m', mutate=lambda t: t.replace("< 13'sd3;", "< 13'sd4;"), **kw)
    for name, x in (('v1.5', r), ('mutant margin 4', m)):
        d = dict(cfg=g, rtl=name, frames=x['rtl_train_frames'], golden_frames=x['golden_train_frames'], bad=x['frames_with_any_delay_mismatch'], first_bad=x['first_bad_frame'],
                 evals_equal=x['evals_equal'], last_eval=x['rtl_evals'][-1] if x['rtl_evals'] else None, golden_last=x['golden_evals'][-1])
        print(json.dumps(d), flush=True); out.append(d)
json.dump(out, open('v3/v15_rtlcheck2.json', 'w'))
