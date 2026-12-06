"""Stage 6 (v3.0) fault build check: race_cell3f + build_top_f(V3S) vs fasthw_q15 (dead = xl +1023 on all inputs of a cell, stuck = frz + stuck value, warm restart).
Small MEM-path net: graded 8-input N=512, [24,24], E1 phase 6 epochs, E2 phase 4 epochs, SLEND=2 (sleep present in both phases). Final delays compared after each phase."""
import sys, os, copy, json, subprocess, numpy as np; sys.path.insert(0, '.')
import gen_p2
from golden import GoldenNet
from fasthw_q15 import train_fast
E1, E2 = int(os.environ.get('TE1', 6)), int(os.environ.get('TE2', 4))
rng = np.random.default_rng(5); X = 100000 + 4 * 100 + rng.integers(0, 16, (512, 8)); Y = rng.integers(0, 2, (512, 1))
net = GoldenNet(8, 1, [24, 24], fan_in=5, theta_choices=(3,), seed=3, n_init=(10, 30), skip=False, disjoint_out=True)
net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
nc = net.n_cells; fan = [len(s) for s in net.src]; F = max(fan); off = np.concatenate([[0], np.cumsum(fan)])
rs = np.random.default_rng(11); outc = set(int(o) - net.n_src for o in net.out_nodes); hid = [c for c in range(nc) if c not in outc]
dead = sorted(int(c) for c in rs.choice(hid, 5, replace=False))
E = [(c, e) for c in range(nc) for e in range(fan[c])]
stk = {E[k]: int(rs.integers(2, 128)) for k in rs.choice(len(E), 25, replace=False)}
tag = 'v3f'
top, TOT = gen_p2.build_top_f(copy.deepcopy(net), X, Y, E1, tag, dict(dead=dead, stk=stk, E2=E2))
for fn, txt in gen_p2.build_top.hex.items(): open(fn, 'w').write(txt)
open(f'rtl/race_top_{tag}.v', 'w').write(top)
tb = f"""`timescale 1ns/1ps
module tbf;
  reg clk = 0, rst = 1; reg [1:0] fsel = 0; reg keep = 0, ph2 = 0; wire done, tf_done, ev_done; wire [12:0] ep, ep_o; wire [15:0] hits_o;
  wire [{8*TOT-1}:0] dl; integer fh, q, ph;
  race_top_{tag} dut(.clk(clk), .rst(rst), .fsel(fsel), .keep(keep), .ph2(ph2), .done(done), .tf_done(tf_done), .ev_done(ev_done), .ep(ep), .ep_o(ep_o), .hits_o(hits_o), .dl(dl));
  always #5 clk = ~clk;
  task runph; begin @(negedge clk) rst = 1; @(negedge clk); @(negedge clk) rst = 0; wait (done); @(negedge clk);
    $fwrite(fh, "P %0d %0d %0d", ph, ep_o, hits_o); for (q = 0; q < {TOT}; q = q + 1) $fwrite(fh, " %0d", dl[8*q +: 8]); $fwrite(fh, "\\n"); ph = ph + 1; end endtask
  initial begin fh = $fopen("rtl/p2_{tag}.txt", "w"); ph = 0;
    fsel = 0; keep = 0; ph2 = 0; runph;          // clean E1
    fsel = 1; keep = 1; ph2 = 1; runph;          // dead, warm restart E2
    fsel = 0; keep = 0; ph2 = 0; runph;          // clean E1 again
    fsel = 2; keep = 1; ph2 = 1; runph;          // stuck, warm restart E2
    $fclose(fh); $finish; end
endmodule
"""
open(f'rtl/tbf_{tag}.v', 'w').write(tb)
r = subprocess.run(['iverilog', '-g2012', '-o', f'rtl/simf_{tag}', 'rtl/race_cell3f.v', f'rtl/race_top_{tag}.v', f'rtl/tbf_{tag}.v'], capture_output=True, text=True)
if r.returncode: print(r.stderr[:3000]); sys.exit(1)
if not os.environ.get('REUSE'): subprocess.run(['vvp', f'rtl/simf_{tag}'], check=True, capture_output=True)
P = [list(map(int, l.split()[1:])) for l in open(f'rtl/p2_{tag}.txt') if l.startswith('P')]
rm = int(os.environ.get('RSHARED', '0'))
a = train_fast(copy.deepcopy(net), X, Y, E1, rmode=rm, order=1, margin=int(os.environ.get('MARGIN', 6)))
xl = np.zeros((nc, F), np.int64); xl[dead, :] = 1023
b = train_fast(copy.deepcopy(net), X, Y, E2, rmode=rm, order=1, margin=int(os.environ.get('MARGIN', 6)), xl=xl, dly0=a['final'])
frz = np.zeros((nc, F), np.int64); fA = a['final'].copy()
for (c, e), v in stk.items(): frz[c, e] = 1; fA[off[c] + e] = v
s_ = train_fast(copy.deepcopy(net), X, Y, E2, rmode=rm, order=1, margin=int(os.environ.get('MARGIN', 6)), frz=frz, dly0=fA)
reg = s_['final'].copy()
for (c, e) in stk: reg[off[c] + e] = a['final'][off[c] + e]     # RTL register keeps the learned value; timing uses SVAL
out = []
for name, p, f in (('clean', P[0], a), ('dead', P[1], b), ('clean2', P[2], a), ('stuck', P[3], dict(s_, final=reg))):
    d = np.array(p[3:]); m = int((d != np.asarray(f['final'])).sum())
    out.append(dict(phase=name, rtl_ep=p[1], rtl_hits=p[2], exp_ep=int(f['epochs'] - 1), exp_hits=int(f['hits']), delay_mismatch=m, TOT=TOT, sleep_frames=int(f.get('sleep_frames', 0))))
    print(json.dumps(out[-1]), flush=True)
moved = dict(dead=int((np.asarray(b['final']) != np.asarray(a['final'])).sum()), stuck=int((reg != np.asarray(a['final'])).sum()))
print('delays changed in phase 2 (expected):', moved, 'dead', dead, 'n_stuck', len(stk))
