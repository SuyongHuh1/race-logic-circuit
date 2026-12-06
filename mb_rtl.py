import gen_p2, json, sys
cfg = sys.argv[1]
if cfg == 'xor':
    runs = [('xor', [32, 32], s, 1, 3) for s in (0, 1, 2)]
for tk, L, s, cut, k in runs:
    for kk in (0, k):
        r = gen_p2.run(tk, L, (1, 2, 3), s, 1500, f'mb{tk}{s}k{kk}', netkw=dict(skip=False, disjoint_out=True), cut=cut if kk else None, klink=kk)
        print(json.dumps(dict(task=tk, seed=s, cut=cut, k=kk, frames=r['rtl_train_frames'], gold=r['golden_train_frames'],
                              bad=r['frames_with_any_delay_mismatch'], evals_equal=r['evals_equal'], end=r['rtl_end'])), flush=True)
