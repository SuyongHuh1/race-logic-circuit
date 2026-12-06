"""R3 on v3.0 (audit follow-up 12-06): Icarus check of pair_score + judge against the software pair-vote judge on all 10,000 validation images,
using the v3.0 MNIST board delays (fpga_runs/mv3s<seed>/expected.json, board = simulator). Usage: python3 r3_judge_v3.py <seed> [mut]. Appends JSON to v3/r3_judge_v3.jsonl."""
import os; os.environ.update(dict(SIG0='8', SIG1='0.5', THETA='3', NMAX='127', NMIN='2', EVM='2'))   # as v3/test_v3.py
import json, subprocess, sys, numpy as np, mnist_size as M
from golden import GoldenNet
from race_judge import out_times
SEED = int(sys.argv[1]); MUT = sys.argv[2] if len(sys.argv) > 2 else ''
def mnet(seed):   # identical to v3/test_v3.py
    net = GoldenNet(196, 8, [80, 60], fan_in=6, seed=seed, skip=False, disjoint_out='all', out_fan_in=12, out_theta=3)
    rr = np.random.default_rng(seed + 5)
    for nd in net.layer_nodes[0]:
        c = nd - net.n_src; cy, cx = rr.integers(0, 10, size=2)
        rails = [2 * ((cy + i) * 14 + cx + j) + b for i in range(5) for j in range(5) for b in (0, 1)]
        net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
    return net
e = json.load(open(f'fpga_runs/mv3s{SEED}/expected.json')); net = mnet(SEED); X, y = M.load(); va = np.arange(50000, 60000); yv = y[va]; P = 8
T = np.stack([out_times(net, np.array(e['classes'][str(k)]['final']), X[va]) for k in range(10)], 1)   # (n,10,2P)
TY, TN = T[:, :, 0::2], T[:, :, 1::2]
assert T.max() < 4096
score = (TY < TN).sum(2); best = score.max(1, keepdims=True)
sw = np.where(score == best, np.arange(10)[None, :], 99).argmin(1)
with open('rtl/judge_vec.hex', 'w') as f:
    for i in range(len(yv)):
        bits = 0; sh = 0
        for k in range(10):
            for p in range(P):
                bits |= int(TY[i, k, p]) << sh; sh += 12
            for p in range(P):
                bits |= int(TN[i, k, p]) << sh; sh += 12
        f.write(f'{bits:0{10 * 2 * P * 3}x}\n')
src = open('rtl/score_judge.v').read()
if MUT == 'le': src = src.replace("ty[i*TB +: TB] < tn[i*TB +: TB]", "ty[i*TB +: TB] <= tn[i*TB +: TB]")
if MUT == 'tie_high': src = src.replace("score[k*SB +: SB] > best", "score[k*SB +: SB] >= best")
open('rtl/score_judge_t.v', 'w').write(src)
W = 10 * 2 * P * 12; N = len(yv)
tb = f"""module tbj; reg [{W-1}:0] mem [0:{N-1}]; reg [{W-1}:0] v; wire [39:0] sc; wire [3:0] cls; integer i, fh;
genvar k; generate for (k = 0; k < 10; k = k + 1) begin : g
  pair_score #(.P({P})) u (.ty(v[k*{2*P*12} +: {P*12}]), .tn(v[k*{2*P*12}+{P*12} +: {P*12}]), .score(sc[k*4 +: 4]));
end endgenerate
judge j (.score(sc), .cls(cls));
initial begin $readmemh("rtl/judge_vec.hex", mem); fh = $fopen("rtl/judge_out.txt", "w");
  for (i = 0; i < {N}; i = i + 1) begin v = mem[i]; #1; $fwrite(fh, "%0d %0d\\n", cls, sc); end
  $fclose(fh); $finish; end
endmodule"""
open('rtl/tbj.v', 'w').write(tb)
subprocess.run(['iverilog', '-g2012', '-o', 'rtl/simj', 'rtl/score_judge_t.v', 'rtl/tbj.v'], check=True)
subprocess.run(['vvp', 'rtl/simj'], check=True, capture_output=True)
O = np.array([list(map(int, l.split())) for l in open('rtl/judge_out.txt')])
hw = O[:, 0]; hs = np.array([[(v >> (4 * k)) & 15 for k in range(10)] for v in O[:, 1]])
res = dict(seed=SEED, mut=MUT or 'orig', class_match=int((hw == sw).sum()), n=N, score_match=int((hs == score).all(1).sum()), ties_at_max=int(((score == best).sum(1) > 1).sum()),
           hw_acc=float((hw == yv).mean()), sw_acc=float((sw == yv).mean()))
print(json.dumps(res)); open('v3/r3_judge_v3.jsonl', 'a').write(json.dumps(res) + '\n')
