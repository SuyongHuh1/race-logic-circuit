"""R3: Icarus check of pair_score + judge against the software pair-vote judge on all 10,000 validation images (mn1b board delays)."""
import json, subprocess, sys, numpy as np, mnist_size as M, mn_rtl
from race_judge import out_times
MUT = sys.argv[1] if len(sys.argv) > 1 else ''
e = json.load(open('fpga_runs/mn1b/expected.json')); net = mn_rtl.make_net(); X, y = M.load(); va = np.arange(50000, 60000); yv = y[va]; P = 8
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
print(MUT or 'orig', 'class match', int((hw == sw).sum()), '/', N, '| score match', int((hs == score).all(1).sum()),
      '| ties at max', int(((score == best).sum(1) > 1).sum()), '| hw acc', float((hw == yv).mean()), 'sw acc', float((sw == yv).mean()))
