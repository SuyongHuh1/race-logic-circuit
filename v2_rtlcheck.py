import gen_p2, json
out = []
for tk, L, s, E, tag in [('xor', [32, 32], 0, 1500, 'v2x0'), ('parity3', [32, 32, 32, 32], 1, 1500, 'v2p1')]:
    r = gen_p2.run(tk, L, (1, 2, 3), s, E, tag)
    m = gen_p2.run(tk, L, (1, 2, 3), s, E, tag + 'm', mutate=lambda t: t.replace("13'sd2)", "13'sd1)"))
    for name, x in (('v2', r), ('mutant m_eval=1', m)):
        d = dict(cfg=f'{tk}{s}', rtl=name, frames=x['rtl_train_frames'], golden_frames=x['golden_train_frames'], bad=x['frames_with_any_delay_mismatch'],
                 evals_equal=x['evals_equal'], last_eval=x['rtl_evals'][-1] if x['rtl_evals'] else None, golden_last=x['golden_evals'][-1])
        print(json.dumps(d)); out.append(d)
json.dump(out, open('v2_rtlcheck.json', 'w'))
