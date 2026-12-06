"""Learning-path fault injection: each mutant must diverge from golden."""
import json, shutil, subprocess, numpy as np, copy, gen_p2
CELL = open('rtl/race_cell2.v').read()
cell_mut = {
 'token_sign':  ("n[cause]}) - gc;", "n[cause]}) + gc;"),
 'sat_6':       ("(acc > 10'sd7) ? 4'sd7 : (acc < -10'sd7) ? -4'sd7", "(acc > 10'sd6) ? 4'sd6 : (acc < -10'sd6) ? -4'sd6"),
 'clip_low_3':  ("(nnew < 11'sd2) ? 8'd2", "(nnew < 11'sd3) ? 8'd3"),
 'clip_high_199': ("(nnew > 11'sd200) ? 8'd200", "(nnew > 11'sd199) ? 8'd199"),
 'no_pass_tok': ("assign tok_out = bstep ? gc : 4'sd0;", "assign tok_out = 4'sd0;"),
 'dec_ignored': ("(dstep ? {{8{dec_tok[1]}}, dec_tok} : 10'sd0)", "10'sd0"),
}
top_mut = {
 'margin_5':    lambda s: s.replace("< 11'sd6;", "< 11'sd5;"),
 'route_wrong_slot': lambda s: s.replace("(cs[", "(cs[", 1).replace("== 3'd0) ?", "== 3'd1) ?", 1),
 'sweep_stop_L2': lambda s: s.replace("if (lcnt == 4'd1) begin", "if (lcnt == 4'd2) begin"),
 'order_stride_even': lambda s: s.replace("<< 1) | 1)", "<< 1) | 0)"),
}
res = {}
def go(name, cm=None, tm=None):
    try:
        cp = 'rtl/race_cell2.v'
        if cm:
            assert CELL.count(cm[0]) == 1, name
            cp = f'rtl/mut_{name}.v'; open(cp,'w').write(CELL.replace(*cm))
        if tm:
            t0 = open('rtl/race_top_xor2.v').read(); assert tm(t0) != t0, name
        r = gen_p2.run('xor', [32,32], (1,2,3), 2, 1500, 'f'+name, mutate=tm, cell=cp, maxcyc=60000)
        ne = min(len(r['rtl_evals']), len(r['golden_evals']))
        det = r['frames_with_any_delay_mismatch'] > 0 or r['rtl_evals'][:ne] != [tuple(a) for a in r['golden_evals']][:ne] or (r['rtl_end'] and r['rtl_end'][0].split()[1]=='1' and r['rtl_train_frames'] != r['golden_train_frames'])
        res[name] = dict(detected=det, first_bad_frame=r['first_bad_frame'], bad=r['frames_with_any_delay_mismatch'])
    except SystemExit:
        res[name] = dict(detected=True, note='compile fail')
    print(name, res[name], flush=True)
for k,v in cell_mut.items(): go(k, cm=v)
for k,v in top_mut.items(): go(k, tm=v)
for s in [0,1,2,3,4]:
    r = gen_p2.run('xor', [32,32], (1,2,3), s, 1500, f'xor{s}')
    res[f'clean_seed{s}'] = {k:r[k] for k in ['rtl_train_frames','frames_with_any_delay_mismatch','evals_equal','rtl_end']}
    print(s, res[f'clean_seed{s}'], flush=True)
json.dump(res, open('p2_results.json','w'), indent=1)
