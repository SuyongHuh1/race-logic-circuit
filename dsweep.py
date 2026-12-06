import json, numpy as np
from multiprocessing import Pool
from digits import run
CFG = [[64, 64], [128, 64], [128, 128], [256, 128], [64, 64, 64], [128, 64, 32], [128, 128, 64, 32],
       [32] * 12, [64] * 6, [256, 256]]
EP = [100, 300]
def job(a):
    L, ep, s = a; return run(L, s, ep)
if __name__ == '__main__':
    jobs = [(L, ep, s) for L in CFG for ep in EP for s in (1, 2, 3)]
    with Pool(2) as p: R = list(p.imap_unordered(job, jobs))
    json.dump(R, open('dsweep.json', 'w'))
    for L in CFG:
        for ep in EP:
            S = [r for r in R if r['layers'] == L and r['epochs'] == ep]
            print(f"{str(L):24s} ep{ep:4d} edges {S[0]['edges']:5d}  val {np.mean([r['eval_acc'] for r in S]):.1%} "
                  f"(±{np.std([r['eval_acc'] for r in S]):.1%})  train {np.mean([r['train_acc'] for r in S]):.1%}  cells-learning {np.mean([r['upd_frac'] for r in S]):.0%}", flush=True)
