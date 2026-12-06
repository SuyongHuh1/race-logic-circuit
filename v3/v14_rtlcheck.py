import gen_p2, json
out = []
for tk, L, s, tag in [('xor', [24, 24], 0, 'v14x0'), ('parity3', [24, 24, 24], 1, 'v14p1')]:
    kw = dict(cell='rtl/race_cell3.v', netkw=dict(skip=False, disjoint_out=True))
    r = gen_p2.run(tk, L, (2, 3), s, 6000, tag, **kw)
    m = gen_p2.run(tk, L, (2, 3), s, 6000, tag + 'm', mutate=lambda t: t.replace(".SHARED(1)", ".SHARED(0)"), **kw)
    for name, x in (('v1.4', r), ('mutant per-slot random', m)):
        d = dict(cfg=f'{tk}{s}', rtl=name, frames=x['rtl_train_frames'], golden_frames=x['golden_train_frames'], bad=x['frames_with_any_delay_mismatch'],
                 evals_equal=x['evals_equal'], last_eval=x['rtl_evals'][-1] if x['rtl_evals'] else None, golden_last=x['golden_evals'][-1])
        print(json.dumps(d), flush=True); out.append(d)
json.dump(out, open('v3/v14_rtlcheck.json', 'w'))
