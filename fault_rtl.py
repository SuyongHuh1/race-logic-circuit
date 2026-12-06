"""Icarus check of the fault-injection RTL against fasthw_f (bit-exact).
Sequence (same as the board protocol B): phase 1 clean training E1 epochs (fsel=0, keep=0, ph2=0);
then reset with keep=1 (delays kept), fsel=1 (dead set) or 2 (stuck set), ph2=1 -> E2 epochs; dump delays."""
import copy, json, subprocess, sys, numpy as np
import gen_p2, p4_graded as p
from golden import GoldenNet
from fasthw_f import train_fast

def tb(tag, TOT, fsel, maxcyc):
    return "\n".join([
        "`timescale 1ns/1ps", f"module tbf_{tag};",
        "  reg clk = 0, rst = 1, keep = 0, ph2 = 0; reg [1:0] fsel = 0; wire done, tf_done, ev_done; wire [12:0] ep, ep_o; wire [7:0] hits_o;",
        f"  wire [{8*TOT-1}:0] dl; integer fh, q; integer ncyc = 0, phase = 1;",
        f"  race_top_{tag} dut(.clk(clk), .rst(rst), .fsel(fsel), .keep(keep), .ph2(ph2), .done(done), .tf_done(tf_done), .ev_done(ev_done), .ep(ep), .ep_o(ep_o), .hits_o(hits_o), .dl(dl));",
        "  always #5 clk = ~clk;",
        f"  initial begin fh = $fopen(\"rtl/f_{tag}.txt\", \"w\"); @(negedge clk); @(negedge clk) rst = 0; end",
        "  always @(negedge clk) if (!rst) begin",
        "    ncyc = ncyc + 1;",
        "    if (ev_done) $fwrite(fh, \"E%0d %0d %0d\\n\", phase, ep_o, hits_o);",
        "    if (done && phase == 1) begin",
        f"      $fwrite(fh, \"P1\"); for (q = 0; q < {TOT}; q = q + 1) $fwrite(fh, \" %0d\", dl[8*q +: 8]); $fwrite(fh, \"\\n\");",
        f"      phase = 2; rst = 1; keep = 1; ph2 = 1; fsel = {fsel}; @(negedge clk); @(negedge clk); rst = 0;",
        "    end else if (done && phase == 2) begin",
        f"      $fwrite(fh, \"P2\"); for (q = 0; q < {TOT}; q = q + 1) $fwrite(fh, \" %0d\", dl[8*q +: 8]); $fwrite(fh, \"\\nEND %0d\\n\", ncyc); $fclose(fh); $finish;",
        "    end",
        f"    if (ncyc > {maxcyc}) begin $fwrite(fh, \"TIMEOUT\\n\"); $fclose(fh); $finish; end",
        "  end", "endmodule"])

def faults(net, kind, s):
    rs = np.random.default_rng(777 + s)
    out = set(int(o) - net.n_src for o in net.out_nodes)
    if kind == 'dead':
        hid = [c for c in range(net.n_cells) if c not in out]
        return dict(dead=sorted(int(c) for c in rs.choice(hid, max(1, round(0.1 * len(hid))), replace=False)), stk={})
    E = [(c, e) for c in range(net.n_cells) for e in range(len(net.src[c]))]
    sel = rs.choice(len(E), round(0.1 * len(E)), replace=False)
    return dict(dead=[], stk={E[k]: int(rs.integers(2, 201)) for k in sel})

def flat_set(net, final, stk):
    f = final.copy(); off = 0
    for c in range(net.n_cells):
        for e in range(len(net.src[c])):
            if (c, e) in stk: f[off + e] = stk[(c, e)]
        off += len(net.src[c])
    return f

def check(s, kind, E1=400, E2=100, F=None, tagx=''):
    X, Y = p.task(s); tag = f'f{kind}{s}{tagx}'
    net = GoldenNet(4, 2, [24, 24], fan_in=6, theta_choices=(1, 2, 3), seed=s, **p.NETKW)
    net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
    F = dict(faults(net, kind, s) if F is None else F); F['E2'] = E2
    top, TOT = gen_p2.build_top_f(copy.deepcopy(net), X, Y, E1, tag, F)
    open(f'rtl/race_top_{tag}.v', 'w').write(top); open(f'rtl/tbf_{tag}.v', 'w').write(tb(tag, TOT, 1 if kind == 'dead' else 2, 20_000_000))
    r = subprocess.run(['iverilog', '-g2012', '-o', f'rtl/simf_{tag}', 'rtl/race_cell2f.v', f'rtl/race_top_{tag}.v', f'rtl/tbf_{tag}.v'], capture_output=True, text=True)
    if r.returncode: print(r.stderr[:2000]); sys.exit(1)
    subprocess.run(['vvp', f'rtl/simf_{tag}'], check=True, capture_output=True)
    L = open(f'rtl/f_{tag}.txt').read().split('\n')
    P1 = np.array(list(map(int, next(l for l in L if l.startswith('P1')).split()[1:])))
    P2 = np.array(list(map(int, next(l for l in L if l.startswith('P2')).split()[1:])))
    E1l = [tuple(map(int, l.split()[1:])) for l in L if l.startswith('E1')][-1]
    E2l = [tuple(map(int, l.split()[1:])) for l in L if l.startswith('E2')][-1]
    # simulator
    a = train_fast(copy.deepcopy(net), X, Y, E1)
    nc = net.n_cells; Fm = max(len(x) for x in net.src)
    frz = np.zeros((nc, Fm), np.int64); dead = np.zeros(nc, np.int64)
    for c in F['dead']: dead[c] = 1
    for (c, e) in F['stk']: frz[c, e] = 1
    b = train_fast(copy.deepcopy(net), X, Y, E2, frz=frz, dly0=flat_set(net, a['final'], F['stk']), dead=dead)
    # RTL keeps the pre-fault register value on stuck edges; compare with that substituted back
    stuck_idx = []; off = 0
    for c in range(nc):
        for e in range(len(net.src[c])):
            if (c, e) in F['stk']: stuck_idx.append(off + e)
        off += len(net.src[c])
    bf = b['final'].copy(); bf[stuck_idx] = a['final'][stuck_idx]
    return dict(dead_tok=int(b['tok_frames']) >> 32, tag=tag, n_dead=len(F['dead']), n_stuck=len(F['stk']), TOT=TOT,
                p1_match=int((P1 == a['final']).sum()), p1_ep_hits=(E1l, (a['epochs'] - 1, a['hits'])),
                p2_match=int((P2 == bf).sum()), p2_ep_hits=(E2l, (b['epochs'] - 1, b['hits'])),
                p2_changed=int((bf != a['final']).sum()), N=len(X))

if __name__ == '__main__':
    for s in (0, 1):
        for k in ('dead', 'stuck'):
            print(json.dumps(check(s, k), default=str), flush=True)
