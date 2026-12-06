"""Optuna TPE tuning of the Mirsadeghi re-implementation. usage: mtune.py NAME T q dl sizes ntrials epochs [binar]"""
import sys, json, numpy as np, optuna, mirsa2 as m
optuna.logging.set_verbosity(optuna.logging.WARNING)
name, T, q, dl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
sizes = tuple(json.loads(sys.argv[5])); N = int(sys.argv[6]); ep = int(sys.argv[7]); binar = len(sys.argv) > 8 and sys.argv[8] == '1'
L = len(sizes) - 1
def cfg(tr):
    hi = [tr.suggest_float(f'hi{l}', 0.2, 10, log=True) for l in range(L)]
    neg = [tr.suggest_float(f'neg{l}', 0, 0.5) for l in range(L)]
    thf = [tr.suggest_float(f'thf{l}', 0.02, 1.5, log=True) for l in range(L)]
    act = [0.5] + [0.8] * (L - 1)
    th = [sizes[l] * act[l] * hi[l] * (1 - neg[l]) / 2 * thf[l] for l in range(L)]
    lr = [tr.suggest_float(f'lr{l}', 1e-3, 2, log=True) for l in range(L)]
    return dict(T=T, q=q, dl=dl, sizes=sizes, th=th, init=[[-neg[l] * hi[l], hi[l]] for l in range(L)], lr=lr,
                gamma=tr.suggest_int('gamma', 1, 3 if T <= 20 else 20), lam=tr.suggest_categorical('lam', [0, 1e-6, 1e-4, 1e-3]),
                tgt_paper=tr.suggest_categorical('tgt_paper', [False, True]), le=tr.suggest_categorical('le', [False, True]),
                l1=tr.suggest_categorical('l1', [False, True]), epochs=ep, every=ep, binar=binar)
def obj(tr):
    k = cfg(tr); h = m.run(**k)[-1]; tr.set_user_attr('k', k); tr.set_user_attr('h', h); return h['ev'][1]
st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=60))
st.optimize(obj, n_trials=N, n_jobs=1)
top = sorted([t for t in st.trials if t.value is not None], key=lambda t: -t.value)[:5]
for t in top: print(name, round(t.value, 4), t.user_attrs['h']['tr'][1], t.user_attrs['h']['ties'])
json.dump([t.user_attrs['k'] for t in top], open(f'/tmp/opt_{name}.json', 'w'))
