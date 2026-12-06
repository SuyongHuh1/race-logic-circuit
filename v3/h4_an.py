import numpy as np, itertools, json, os
from scipy.stats import spearmanr
Z = np.load('./r10_diag.npz')
def met(P, S, y):
    C = P == y[None]; s = C.mean(); o = C.any(0).mean(); e = (S.sum(0).argmax(1) == y).mean()
    dis = np.mean([(C[i] != C[j]).mean() for i, j in itertools.combinations(range(len(P)), 2)])
    return dict(single=s, oracle=o, head=o - s, ens=e, gain=e - s, real=(e - s) / max(o - s, 1e-9), divr=dis / max(1 - s, 1e-9))
rows = []
for task, conds, models in (('m', [(sz, n) for sz in 'sbl' for n in (1024, 4096)], ('mV3p_nR', 'mX_v15_R')), ('d', [(sz, 0) for sz in 'sbl'], ('dH_base', 'dfin'))):
    y = Z['yv_m' if task == 'm' else 'yv_d']
    for sz, n in conds:
        mf = f'h4_mlp_{task}_{sz}_{n}.npz' if task == 'm' else f'h4_mlp_d_{sz}.npz'
        if not os.path.exists(mf): continue
        q = np.load(mf); MP, MS = q['p'], q['s']
        for model in models:
            for k, s0 in enumerate((401, 408, 415) if task == 'm' else (501, 508, 515)):
                rf = f'ext_ensm_{model}_{s0}_h4_{sz}_{n}.npz' if task == 'm' else f'ext_ensd_{model}_{s0}_h4_{sz}.npz'
                if not os.path.exists(rf): continue
                r = np.load(rf); R = met(r['p'], r['s'], y); M = met(MP[7 * k:7 * k + 7], MS[7 * k:7 * k + 7], y)
                rows.append(dict(task=task, size=sz, ntr=n, model=model, set=k, race=R, mlp=M, adv=R['ens'] - M['ens']))
json.dump(rows, open('h4_rows.json', 'w'), default=float)
for task in ('m', 'd'):
    for model in (('mV3p_nR', 'mX_v15_R') if task == 'm' else ('dH_base', 'dfin')):
        rr = [r for r in rows if r['task'] == task and r['model'] == model]
        if not rr: continue
        print('==', task, model, 'sets', len(rr))
        for key in sorted({(r['size'], r['ntr']) for r in rr}, key=lambda k: ('slb'.index(k[0]), k[1])):
            g = [r for r in rr if (r['size'], r['ntr']) == key]
            f = lambda fn: np.array([fn(r) for r in g])
            print('  %s n%-5s race single %.1f head %.1f gain %.1f real %.2f divr %.2f | MLP single %.1f head %.1f gain %.1f real %.2f divr %.2f | adv %+.2f (%s)' % (
                key[0], key[1], 100 * f(lambda r: r['race']['single']).mean(), 100 * f(lambda r: r['race']['head']).mean(), 100 * f(lambda r: r['race']['gain']).mean(), f(lambda r: r['race']['real']).mean(), f(lambda r: r['race']['divr']).mean(),
                100 * f(lambda r: r['mlp']['single']).mean(), 100 * f(lambda r: r['mlp']['head']).mean(), 100 * f(lambda r: r['mlp']['gain']).mean(), f(lambda r: r['mlp']['real']).mean(), f(lambda r: r['mlp']['divr']).mean(),
                100 * f(lambda r: r['adv']).mean(), ' '.join('%+.2f' % (100 * a) for a in f(lambda r: r['adv']))))
        allreal = all(r['race']['real'] > r['mlp']['real'] for r in rr)
        print('  judgement 1 (race realization > MLP in every set):', allreal, '%d/%d' % (sum(r['race']['real'] > r['mlp']['real'] for r in rr), len(rr)))
        if task == 'm':
            x = [1 - r['mlp']['single'] for r in rr]; a = [r['adv'] for r in rr]; rho, p = spearmanr(x, a)
            x2 = [r['race']['head'] for r in rr]; rho2, p2 = spearmanr(x2, a)
            print('  judgement 2: Spearman(MLP error, advantage) rho=%.3f p=%.4f ; (race headroom, advantage) rho=%.3f p=%.4f' % (rho, p, rho2, p2))
