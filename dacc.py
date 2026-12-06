import numpy as np, copy, warnings, json
warnings.filterwarnings('ignore')
from multiprocessing import Pool
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from digits import split, build, onehot, predict
from fasthw import train_fast
X, y, tr, va, te = split()
def job(a):
    s, ep = a
    net = build([128, 64, 32], s)
    r = train_fast(copy.deepcopy(net), X[tr], onehot(y[tr]), ep)
    _, Mv = predict(net, r['final'], X[va]); _, Mt = predict(net, r['final'], X[tr])
    return s, ep, Mv, Mt
if __name__ == '__main__':
    d = load_digits()
    lr_bin = LogisticRegression(max_iter=3000).fit(X[tr], y[tr]).score(X[va], y[va])
    lr_gray = LogisticRegression(max_iter=3000).fit(d.data[tr], y[tr]).score(d.data[va], y[va])
    print(f'logistic: binarized {lr_bin:.1%}  vs  16-level gray {lr_gray:.1%}  (cost of binarization)')
    with Pool(2) as p:
        R = list(p.imap_unordered(job, [(s, 1000) for s in range(1, 8)] + [(s, 3000) for s in (1, 2)]))
    A = sorted([r for r in R if r[1] == 1000]); B = [r for r in R if r[1] == 3000]
    acc = [(Mv.argmax(1) == y[va]).mean() for _, _, Mv, _ in A]
    tra = [(Mt.argmax(1) == y[tr]).mean() for _, _, _, Mt in A]
    print(f'single nets (7 seeds, 1000 ep): val {np.mean(acc):.1%} ± {np.std(acc):.1%} (min {min(acc):.1%}, max {max(acc):.1%}); train {np.mean(tra):.1%}')
    print('3000 ep (seeds 1,2): val', [f'{(Mv.argmax(1)==y[va]).mean():.1%}' for _, _, Mv, _ in B],
          ' train', [f'{(Mt.argmax(1)==y[tr]).mean():.1%}' for _, _, _, Mt in B])
    for k in (3, 5, 7):
        S = sum(np.sign(Mv) + Mv / 1000.0 for _, _, Mv, _ in A[:k])      # sum of per-class margins
        V = np.zeros((len(va), 10))
        for _, _, Mv, _ in A[:k]: V[np.arange(len(va)), Mv.argmax(1)] += 1
        print(f'ensemble of {k} nets: margin-sum {(np.argmax(sum(Mv for _,_,Mv,_ in A[:k]),1)==y[va]).mean():.1%}, majority vote {(V.argmax(1)==y[va]).mean():.1%}')
    pv = A[0][2].argmax(1); cm = confusion_matrix(y[va], pv)
    print('per-class val acc (seed 1):', {c: f'{cm[c,c]/cm[c].sum():.0%}' for c in range(10)})
    off = [(cm[i, j], i, j) for i in range(10) for j in range(10) if i != j]
    print('top confusions (true->pred:count):', [f'{i}->{j}:{n}' for n, i, j in sorted(off, reverse=True)[:5]])
    ties = np.mean([(np.sort(Mv, 1)[:, -1] - np.sort(Mv, 1)[:, -2] == 0).mean() for _, _, Mv, _ in A])
    print(f'fraction of val samples where the top-2 classes tie exactly: {ties:.1%}')
