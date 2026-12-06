"""Stage 6 (v3.0): digital truth-table RTL with proportional sleep vs golden.train_hw (V3SLEEP), every training frame incl. sleep frames.
Env (2-tick units): V3CELL=1 GMAX=1 NMAX=63 NMIN=1 RSHARED=1 ORDER=1 TLATE=60 MARGIN=3 EVM=1 NW=6 CW=7 AW=2 V3SLEEP=1 WAKEK=1 SLEEPK=4 SLEND=50."""
import sys; sys.path.insert(0, '.')
import gen_p2, json
out = []
for tk, L, s, tag in [('xor', [24, 24], 0, 'v3x0'), ('parity3', [24, 24, 24], 1, 'v3p1')]:
    kw = dict(cell='rtl/race_cell3.v', netkw=dict(skip=False, disjoint_out=True, fan_in=5), n_init=(10, 30))
    r = gen_p2.run(tk, L, (3,), s, 6000, tag, **kw)
    m = gen_p2.run(tk, L, (3,), s, 6000, tag + 'm', mutate=lambda t: t.replace("mask <= sl ? 5'd15", "mask <= sl ? 5'd7"), **kw)
    for name, x in (('v3.0', r), ('mutant sleep mask 7', m)):
        d = dict(cfg=f'{tk}{s}', rtl=name, frames=x['rtl_train_frames'], golden_frames=x['golden_train_frames'], bad=x['frames_with_any_delay_mismatch'],
                 first_bad=x['first_bad_frame'], evals_equal=x['evals_equal'], last_eval=x['rtl_evals'][-1] if x['rtl_evals'] else None, golden_last=x['golden_evals'][-1])
        print(json.dumps(d), flush=True); out.append(d)
json.dump(out, open('./v3/v3_rtlcheck.json', 'w'))
