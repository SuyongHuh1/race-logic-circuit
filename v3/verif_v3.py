"""V1 (pre-registered 2026-12-06 02:05): v3.0 RTL mutation controls + fire/cause-only sensitivity.
Usage (from repo root): python3 v3/verif_v3.py mut   -> v3/verif_v3_mut.jsonl
                        python3 v3/verif_v3.py sens  -> v3/verif_v3_sens.json"""
import os, sys, json, copy
for k, v in dict(V3CELL='1', GMAX='1', NMAX='63', NMIN='1', RSHARED='1', ORDER='1', TLATE='60', MARGIN='3', EVM='1',
                 NW='6', CW='7', AW='2', V3SLEEP='1', WAKEK='1', SLEEPK='4', SLEND='50').items():
    os.environ[k] = v
sys.path.insert(0, '.'); sys.path.insert(0, './tools')
import numpy as np
import gen_p2, prov

CELL = open('rtl/race_cell3.v').read()
LOOP = "for (i = 0; i < FANIN; i = i + 1)\n            if (A[i] && !A_prev[i]) begin"
CELL_MUT = {
    'C1_token_sign': ("$signed({1'b0, n[cause]}) - gc;", "$signed({1'b0, n[cause]}) + gc;"),
    'C2_cause_first_new': ("if (seen == need) sel = i;", "if (seen == 1) sel = i;"),
    'C3_tie_priority_reversed': (LOOP, LOOP.replace("for (i = 0; i < FANIN; i = i + 1)", "for (i = FANIN - 1; i >= 0; i = i - 1)")),
    'C4_lower_clip_plus1': ("(nnew < NMIN) ? NMIN :", "(nnew < NMIN + 1) ? NMIN + 1 :"),
    'C5_no_update_cap': ("wire signed [3:0] gc = (acc > GMAX) ? GMAX : (acc < -GMAX) ? -GMAX : acc;", "wire signed [3:0] gc = acc;"),
    'C6_acc_wrap': ("acc <= (AW >= 10) ? acc + tok_in + (dstep ? {{8{dec_tok[1]}}, dec_tok} : 10'sd0) : asat;",
                    "acc <= (AW >= 10) ? acc + tok_in + (dstep ? {{8{dec_tok[1]}}, dec_tok} : 10'sd0) : asum[AW-1:0];"),
    'C7_delay1_fix_reverted': ("if (n[e] + (rs[e] & mask) == 1) begin", "if (1'b0) begin"),
    'C8_token_not_passed': ("assign tok_out = bstep ? gc : 4'sd0;", "assign tok_out = 4'sd0;"),
}
TOP_MUT = {
    'T1_margin_3_to_4': ("< 13'sd3;", "< 13'sd4;"),
    'T2_eval_margin_1_to_2': (">= 13'sd1);", ">= 13'sd2);"),
    'T3_sleep_mask_15_to_7': ("mask <= sl ? 5'd15", "mask <= sl ? 5'd7"),
}
CFG = [('xor', [24, 24], 0, 'vx0'), ('parity3', [24, 24, 24], 1, 'vp1')]
MAXC = 400_000
KW = dict(netkw=dict(skip=False, disjoint_out=True, fan_in=5), n_init=(10, 30))


def summarize(name, cfg, x):
    # RTL may be cut at maxcyc for mutants that never converge: compare only the overlapping prefix in that case
    done = any(l.split()[1] == '1' for l in x['rtl_end']) if x['rtl_end'] else False
    ev_r, ev_g = [tuple(e) for e in x['rtl_evals']], [tuple(e) for e in x['golden_evals']]
    ev_diff = ev_r != ev_g[:len(ev_r)] or (done and len(ev_r) != len(ev_g))
    len_diff = done and x['rtl_train_frames'] != x['golden_train_frames']
    det = bool(x['frames_with_any_delay_mismatch'] > 0 or ev_diff or len_diff)
    return dict(mut=name, cfg=cfg, detected=det, frames=x['rtl_train_frames'], golden_frames=x['golden_train_frames'],
                bad=x['frames_with_any_delay_mismatch'], first_bad=x['first_bad_frame'], evals_prefix_differ=bool(ev_diff), rtl_done=done)


def mut():
    out = open('v3/verif_v3_mut.jsonl', 'w'); files = ['rtl/race_cell3.v']
    for tk, L, s, tag in CFG:
        x = gen_p2.run(tk, L, (3,), s, 6000, f'{tag}_orig', cell='rtl/race_cell3.v', **KW)
        r = summarize('original', tk, x); print(json.dumps(r), flush=True); out.write(json.dumps(r) + '\n')
        for name, (a, b) in TOP_MUT.items():
            x = gen_p2.run(tk, L, (3,), s, 6000, f'{tag}_{name[:2]}', cell='rtl/race_cell3.v', maxcyc=MAXC,
                           mutate=lambda t, a=a, b=b: (t.replace(a, b) if t.count(a) >= 1 else (_ for _ in ()).throw(ValueError(a))), **KW)
            r = summarize(name, tk, x); print(json.dumps(r), flush=True); out.write(json.dumps(r) + '\n')
        for name, (a, b) in CELL_MUT.items():
            assert CELL.count(a) == 1, name
            fn = f'rtl/race_cell3_{name[:2]}.v'; open(fn, 'w').write(CELL.replace(a, b)); files.append(fn)
            x = gen_p2.run(tk, L, (3,), s, 6000, f'{tag}_{name[:2]}', cell=fn, maxcyc=MAXC, **KW)
            r = summarize(name, tk, x); print(json.dumps(r), flush=True); out.write(json.dumps(r) + '\n')
    out.close(); prov.write('v3/verif_v3_mut.jsonl', extra_files=files)


def sens(n_inj=200, window=50):
    """Inject a +-1 delay error into a copy of the golden net at a random training frame; drive both with the same
    inputs and jitter for `window` frames; count injections that change any cell fire time or cause."""
    from golden import GoldenNet, GSEED, xorshift32, backward_checked, MARGIN
    from racesim import task
    res = {}
    for tk, L, s, tag in CFG:
        X, Y = task(tk); N = len(X)
        net0 = GoldenNet(len(X[0]), len(Y[0]), L, fan_in=5, theta_choices=(3,), seed=s, n_init=(10, 30), skip=False, disjoint_out=True)
        # record the clean v3.0 frame schedule (pattern index, jitter mask) as train_hw does
        sched = []; gx = GSEED; petok = 0; sptr = 0; net = copy.deepcopy(net0)
        for ep in range(400):
            gx = xorshift32(gx); nsf = petok if ep < 400 - 50 else 0; etok = 0
            for j in range(N + nsf):
                if j >= N: i = sptr; sptr = (sptr + 1) % N; kk = 4
                else: i = j; kk = 1
                sched.append((i, kk)); t, cause, _ = net.forward(X[i], kk); ok, tokens = net.decide(t, Y[i], MARGIN)
                if tokens:
                    if j < N: etok += 1
                    backward_checked(net, cause, tokens)
            petok = etok
        rng = np.random.default_rng(7); same_frame = within = 0
        for _ in range(n_inj):
            f0 = int(rng.integers(0, len(sched) - window)); a = copy.deepcopy(net0)
            for (i, kk) in sched[:f0]:
                t, cause, _ = a.forward(X[i], kk); ok, tokens = a.decide(t, Y[i], MARGIN)
                if tokens: backward_checked(a, cause, tokens)
            b = copy.deepcopy(a); c = int(rng.integers(b.n_cells)); e = int(rng.integers(len(b.dly[c])))
            b.dly[c][e] = int(np.clip(b.dly[c][e] + (1 if rng.random() < 0.5 else -1), 1, 63))
            if b.dly[c][e] == a.dly[c][e]: b.dly[c][e] += 1
            hit = None
            for w, (i, kk) in enumerate(sched[f0:f0 + window]):
                ta, ca, _ = a.forward(X[i], kk); tb, cb, _ = b.forward(X[i], kk)
                if hit is None and (not np.array_equal(ta, tb) or not np.array_equal(ca, cb)): hit = w
                for net_, t_, c_ in ((a, ta, ca), (b, tb, cb)):
                    ok, tokens = net_.decide(t_, Y[i], MARGIN)
                    if tokens: backward_checked(net_, c_, tokens)
            same_frame += int(hit == 0); within += int(hit is not None)
        res[tk] = dict(injections=n_inj, window=window, fire_cause_detect_same_frame=same_frame / n_inj, fire_cause_detect_within_window=within / n_inj)
        print(tk, json.dumps(res[tk]), flush=True)
    json.dump(res, open('v3/verif_v3_sens.json', 'w'), indent=1); prov.write('v3/verif_v3_sens.json')


def forced():
    """Mutants not detected on the natural runs: re-test on configurations that exercise their code paths.
    F1 floor: delays start at the lower clip (n_init 1..3) so NMIN and the delay-1 path are used.
    F2 two outputs: random 4-input 2-output table, so tokens from two output pairs meet in shared cells (update cap, accumulator).
    F3 five inputs: random 5-input 1-output table (longer runs, more evaluations near the eval margin)."""
    prev = [json.loads(l) for l in open('v3/verif_v3_mut.jsonl')]
    und = sorted({r['mut'] for r in prev if r['mut'] != 'original'} - {r['mut'] for r in prev if r['detected']})
    rng = np.random.default_rng(20261206)
    X4 = [list(map(int, np.binary_repr(i, 4))) for i in range(16)]; Y42 = [list(map(int, rng.integers(0, 2, 2))) for _ in range(16)]
    X5 = [list(map(int, np.binary_repr(i, 5))) for i in range(32)]; Y51 = [[int(v)] for v in rng.integers(0, 2, 32)]
    F = [('F1_floor_xor', 'xor', [24, 24], 0, dict(netkw=KW['netkw'], n_init=(1, 3)), None),
         ('F1_floor_par', 'parity3', [24, 24, 24], 1, dict(netkw=KW['netkw'], n_init=(1, 3)), None),
         ('F2_two_outputs', 'tab42', [36, 36, 36], 2, KW, (X4, Y42)),
         ('F3_five_inputs', 'tab51', [24, 24, 24, 24], 3, KW, (X5, Y51))]
    out = open('v3/verif_v3_forced.jsonl', 'w'); files = ['rtl/race_cell3.v']
    for fname, tk, L, s, kw, XY in F:
        kwx = dict(kw); 
        if XY is not None: kwx['XY'] = XY
        x = gen_p2.run(tk if XY is None else 'xor', L, (3,), s, 6000, f'{fname}_orig', cell='rtl/race_cell3.v', **kwx)
        r = summarize('original', fname, x); print(json.dumps(r), flush=True); out.write(json.dumps(r) + '\n')
        for name in und:
            if name in TOP_MUT:
                a, b = TOP_MUT[name]
                x = gen_p2.run(tk if XY is None else 'xor', L, (3,), s, 6000, f'{fname}_{name[:2]}', cell='rtl/race_cell3.v', maxcyc=MAXC,
                               mutate=lambda t, a=a, b=b: t.replace(a, b), **kwx)
            else:
                a, b = CELL_MUT[name]; fn = f'rtl/race_cell3_{name[:2]}.v'; open(fn, 'w').write(CELL.replace(a, b)); files.append(fn)
                x = gen_p2.run(tk if XY is None else 'xor', L, (3,), s, 6000, f'{fname}_{name[:2]}', cell=fn, maxcyc=MAXC, **kwx)
            r = summarize(name, fname, x); print(json.dumps(r), flush=True); out.write(json.dumps(r) + '\n')
    out.close(); prov.write('v3/verif_v3_forced.jsonl', extra_files=sorted(set(files)))


if __name__ == '__main__':
    {'mut': mut, 'sens': sens, 'forced': forced}[sys.argv[1]]()
