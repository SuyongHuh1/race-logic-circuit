"""Forced coverage: 10 of the 12 parents of one output cell are dead -> theta=4th arrival is a dead cell,
so tokens must reach dead cells. Check sim coverage, then RTL (orig must match, 'dead passes token' mutant must not)."""
import json, copy, numpy as np, sys, fault_rtl, p4_graded as p
from golden import GoldenNet
from fasthw_f import train_fast
s = 0
net = GoldenNet(4, 2, [24, 24], fan_in=6, theta_choices=(1, 2, 3), seed=s, **p.NETKW)
o = int(net.out_nodes[0]) - net.n_src
par = sorted(int(x) - net.n_src for x in net.src[o] if int(x) >= net.n_src)
dead = par[:10]
print('out cell', o, 'theta', net.theta[o], 'parents', par, 'dead', dead, flush=True)
F = dict(dead=dead, stk={})
if sys.argv[1] == 'cov':
    X, Y = p.task(s); a = train_fast(copy.deepcopy(net), X, Y, 400)
    dv = np.zeros(net.n_cells, np.int64); dv[dead] = 1
    b = train_fast(copy.deepcopy(net), X, Y, 100, dly0=a['final'], dead=dv)
    print('dead-token events', b['tok_frames'] >> 32, 'hits', b['hits'], 'ep', b['epochs'])
else:
    orig = open('rtl/race_cell2f.v').read()
    try:
        print('orig', json.dumps(fault_rtl.check(s, 'dead', F=F, tagx='forced'), default=str), flush=True)
        open('rtl/race_cell2f.v', 'w').write(orig.replace("assign tok_out = (bstep && !dead) ? gc : 4'sd0;", "assign tok_out = bstep ? gc : 4'sd0;"))
        print('mutant', json.dumps(fault_rtl.check(s, 'dead', F=F, tagx='forcedm'), default=str), flush=True)
    finally:
        open('rtl/race_cell2f.v', 'w').write(orig)
