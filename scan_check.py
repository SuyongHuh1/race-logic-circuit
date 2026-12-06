"""A: scan-chain readout check in Icarus. Train gr0 to done, shift the chain out, compare with golden final delays."""
import copy, subprocess, sys, numpy as np, gen_p2, p4_graded as p
from golden import GoldenNet, train_hw
s = int(sys.argv[1]) if len(sys.argv) > 1 else 0
X, Y = p.task(s); tag = f'scan{s}'; EP = 400
net = GoldenNet(4, 2, [24, 24], fan_in=6, theta_choices=(1, 2, 3), seed=s, **p.NETKW)
net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
top, TOT = gen_p2.build_top(copy.deepcopy(net), X, Y, EP, tag, scan=True)
open(f'rtl/race_top_{tag}.v', 'w').write(top)
tb = f"""`timescale 1ns/1ps
module tbs_{tag}; reg clk = 0, rst = 1, sh = 0; wire done, tf_done, ev_done; wire [12:0] ep, ep_o; wire [7:0] hits_o, so; integer q, fh, ncyc = 0;
 race_top_{tag} dut(.clk(clk), .rst(rst), .done(done), .tf_done(tf_done), .ev_done(ev_done), .ep(ep), .ep_o(ep_o), .hits_o(hits_o), .sh(sh), .so(so));
 always #5 clk = ~clk;
 initial begin fh = $fopen("rtl/scan_{tag}.txt", "w"); @(negedge clk); @(negedge clk) rst = 0;
   wait (done); repeat (5) @(negedge clk);
   $fwrite(fh, "E %0d %0d\\n", ep_o, hits_o);
   for (q = 0; q < {TOT}; q = q + 1) begin $fwrite(fh, "S %0d\\n", so); sh = 1; @(negedge clk); sh = 0; repeat (2) @(negedge clk); end
   $fclose(fh); $finish; end
endmodule"""
open(f'rtl/tbs_{tag}.v', 'w').write(tb)
r = subprocess.run(['iverilog', '-g2012', '-o', f'rtl/sims_{tag}', 'rtl/race_cell2.v', f'rtl/race_top_{tag}.v', f'rtl/tbs_{tag}.v'], capture_output=True, text=True)
if r.returncode: print(r.stderr[:2000]); sys.exit(1)
subprocess.run(['vvp', f'rtl/sims_{tag}'], check=True, capture_output=True)
L = open(f'rtl/scan_{tag}.txt').read().split('\n')
sv = [int(l.split()[1]) for l in L if l.startswith('S ')]
g = copy.deepcopy(net); res = train_hw(g, X, Y, epochs=EP)
exp = np.concatenate(g.dly)[::-1]          # chain order: last cell's last slot first
print(tag, [l for l in L if l.startswith('E ')], 'golden stop', res['alog'][-1], '| scan values', len(sv), 'match', int(np.sum(np.array(sv) == exp)), '/', len(exp))
