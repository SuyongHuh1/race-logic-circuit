"""Audit follow-up (12-06): saved outputs for the Mirsadeghi et al. (2026) reimplementation (SI S11), using mirsa2.run and mirsa_best_cfgs.json.
honest : same split as the race models (train 1,024 / val / test 500), 7 seeds, final epoch, test set; ev = [tie_ok, tie_v, first].
favour : stratified 80/20 split (split seed = seed), evaluation every epoch, ties counted correct (tie_ok), best epoch. Writes mirsa_eval.jsonl."""
import json, sys, numpy as np, mirsa2 as m
C = json.load(open('mirsa_best_cfgs.json')); out = open('mirsa_eval.jsonl', 'a')
for key in ('2L', '3L', '2L_bin', '3L_bin'):
    for s in range(7):
        kw = dict(C[key]); kw.update(seed=s, evalset='test', every=kw['epochs'])
        h = m.run(**kw)[-1]; r = dict(proto='honest', cfg=key, seed=s, ep=h['ep'], tie_ok=h['ev'][0], tie_v=h['ev'][1], first=h['ev'][2], ties=h['ties'])
        out.write(json.dumps(r) + '\n'); out.flush(); print(r, flush=True)
for key in ('2L', '3L'):
    for s in range(7):
        kw = dict(C[key]); kw.update(seed=s, split=s, every=1)
        H = m.run(**kw); b = max(H, key=lambda h: h['ev'][0])
        r = dict(proto='favour', cfg=key, seed=s, best_ep=b['ep'], best_tie_ok=b['ev'][0], best_first=b['ev'][2], ties_at_best=b['ties'], max_ties=max(h['ties'] for h in H))
        d = max(H, key=lambda h: h['ties']); r.update(degen_ep=d['ep'], degen_ties=d['ties'], degen_tie_ok=d['ev'][0], degen_first=d['ev'][2])
        out.write(json.dumps(r) + '\n'); out.flush(); print(r, flush=True)

R = [json.loads(l) for l in open('mirsa_eval.jsonl')]; S = {}
for k in ('2L', '3L', '2L_bin', '3L_bin'):
    x = [r for r in R if r['proto'] == 'honest' and r['cfg'] == k]
    S['honest_' + k] = {m: [round(100 * np.mean([r[m] for r in x]), 1), round(100 * np.std([r[m] for r in x], ddof=1), 1)] for m in ('tie_ok', 'tie_v', 'first')}
for k in ('2L', '3L'):
    x = [r for r in R if r['proto'] == 'favour' and r['cfg'] == k]
    S['favour_' + k] = dict(best_tie_ok_mean=round(100 * np.mean([r['best_tie_ok'] for r in x]), 1), best_tie_ok_max=round(100 * max(r['best_tie_ok'] for r in x), 1),
                            degenerate=[(r['seed'], r['degen_ep'], r['degen_ties'], r['degen_tie_ok'], r['degen_first']) for r in x])
json.dump(S, open('mirsa_eval_summary.json', 'w'), indent=1); print(json.dumps(S, indent=1))
