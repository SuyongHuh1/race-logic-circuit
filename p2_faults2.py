import json, numpy as np, gen_p2, golden, p2_cov
from racesim import task
from golden import GoldenNet, train_hw
CELL = open('rtl/race_cell2.v').read()
out = {}
def det(r):
    ne = min(len(r['rtl_evals']), len(r['golden_evals']))
    return r['frames_with_any_delay_mismatch'] > 0 or r['rtl_evals'][:ne] != [tuple(a) for a in r['golden_evals']][:ne]
cfgs = {'A_lowclip': ('adder2', [3,24], 0, (20,60)), 'B_highclip': ('adder2', [3,24], 0, (185,200))}
for cname, (tk, L, s, ni) in cfgs.items():
    r = gen_p2.run(tk, L, (1,2,3), s, 200, 'c'+cname, n_init=ni)
    out[cname+'_clean'] = dict(frames=r['rtl_train_frames'], gold=r['golden_train_frames'], bad=r['frames_with_any_delay_mismatch'], evals_equal=r['evals_equal'])
    print(cname, 'clean', out[cname+'_clean'], flush=True)
    # route coverage: most-used cell->cell edge
    X, Y = task(tk); p2_cov.route.clear()
    net = GoldenNet(len(X[0]), len(Y[0]), L, fan_in=6, theta_choices=(1,2,3), seed=s, n_init=ni)
    train_hw(net, X, Y, epochs=200)
    cand = [(n, c, j) for (c, j), n in p2_cov.route.items() if int(net.src[c][j]) >= net.n_src]
    n, c, j = max(cand)
    term = f"(cs[{3*c+2}:{3*c}] == 3'd{j})"; bad = f"(cs[{3*c+2}:{3*c}] == 3'd{(j+1) % len(net.src[c])})"
    muts = {'clip_low_3': ('cell', ("(nnew < 11'sd2) ? 8'd2", "(nnew < 11'sd3) ? 8'd3")),
            'clip_high_199': ('cell', ("(nnew > 11'sd200) ? 8'd200", "(nnew > 11'sd199) ? 8'd199")),
            f'route_c{c}_s{j}_used{n}': ('top', (term, bad))}
    for mname, (kind, (a, b)) in muts.items():
        cp, tm = 'rtl/race_cell2.v', None
        if kind == 'cell':
            assert CELL.count(a) == 1; cp = f'rtl/mut2_{mname}.v'; open(cp, 'w').write(CELL.replace(a, b))
        else:
            tm = (lambda s_, a=a, b=b: (s_.count(a) == 1 or (_ for _ in ()).throw(AssertionError(a))) and s_.replace(a, b))
        r = gen_p2.run(tk, L, (1,2,3), s, 200, f'm{cname}{mname[:10]}', mutate=tm, cell=cp, n_init=ni, maxcyc=400000)
        out[f'{cname}:{mname}'] = dict(detected=det(r), first_bad=r['first_bad_frame'], bad=r['frames_with_any_delay_mismatch'])
        print(cname, mname, out[f'{cname}:{mname}'], flush=True)
json.dump(out, open('p2_results2.json', 'w'), indent=1)
