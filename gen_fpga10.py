"""Board fault-recovery run (Q section, protocol B) on the digits net d1s1 ([96,60], graded g=4, seed 1).
Pre-registered before any board result: dead set = 10% of hidden cells, stuck set = 10% of edges,
both drawn with numpy default_rng(20261130); E1 = 1000 clean epochs, E2 = 200 warm-restart epochs.
One bitstream; ISSP source bits: [15] reset, [14] scan shift, [13:12] fsel, [11] ph2, [10] keep."""
import copy, json, os, shutil, numpy as np, gen_p2, d1rtl, dgray as d
from gen_fpga6 import SDC
from fasthw_f import train_fast, predict_f
tag = 'd1f1'; E1 = 1000; E2 = 200

def wrapper(tag, HB=11):
    return f"""module de10_top (input wire FPGA_CLK1_50, input wire [1:0] KEY, input wire [3:0] SW, output wire [7:0] LED);
  reg clk25 = 1'b0; always @(posedge FPGA_CLK1_50) clk25 <= ~clk25;
  wire clk = clk25; wire [15:0] src;
  reg [3:0] por = 4'd0; reg [1:0] k0s = 2'b11;
  always @(posedge clk) begin k0s <= {{k0s[0], KEY[0]}}; if (!k0s[1] || src[15]) por <= 4'd0; else if (por != 4'hf) por <= por + 4'd1; end
  wire rst = (por != 4'hf);
  wire done, tf_done, ev_done; wire [12:0] ep, ep_o; wire [{HB-1}:0] hits_o; wire [7:0] so;
  reg s14d = 1'b0; always @(posedge clk) s14d <= src[14];
  wire sh = done & src[14] & ~s14d;
  race_top_{tag} u (.clk(clk), .rst(rst), .fsel(src[13:12]), .keep(src[10]), .ph2(src[11]), .done(done), .tf_done(tf_done), .ev_done(ev_done),
                    .ep(ep), .ep_o(ep_o), .hits_o(hits_o), .sh(sh), .so(so));
  reg [31:0] ncyc; always @(posedge clk) if (rst) ncyc <= 32'd0; else if (!done) ncyc <= ncyc + 32'd1;
  wire [71:0] probe = {{{9-HB+8}'d0, ncyc, done, ep_o, hits_o, so}};
  altsource_probe #(.sld_auto_instance_index("YES"), .sld_instance_index(0), .instance_id("RACE"),
    .probe_width(72), .source_width(16), .source_initial_value("0"), .enable_metastability("YES"))
    issp (.probe(probe), .source(src), .source_clk(clk), .source_ena(1'b1));
  reg [24:0] hb = 0; always @(posedge clk) hb <= hb + 1'b1;
  assign LED = {{done, hb[24], 6'd0}};
endmodule
"""

def fault_sets(net):
    rs = np.random.default_rng(20261130)
    out = set(int(o) - net.n_src for o in net.out_nodes)
    hid = [c for c in range(net.n_cells) if c not in out]
    dead = sorted(int(c) for c in rs.choice(hid, round(0.1 * len(hid)), replace=False))
    E = [(c, e) for c in range(net.n_cells) for e in range(len(net.src[c]))]
    stk = {E[k]: int(rs.integers(2, 201)) for k in rs.choice(len(E), round(0.1 * len(E)), replace=False)}
    return dead, stk

if __name__ == '__main__':
    X, Y = d1rtl.data(); net = d1rtl.make_net()
    dead, stk = fault_sets(net)
    top, TOT = gen_p2.build_top_f(copy.deepcopy(net), X, Y, E1, tag, dict(dead=dead, stk=stk, E2=E2), scan=True)
    dd = os.path.join('fpga_runs', tag); os.makedirs(dd, exist_ok=True)
    for fn, txt in gen_p2.build_top.hex.items(): open(f'{dd}/{fn}', 'w').write(txt)
    open(f'{dd}/race_top_{tag}.v', 'w').write(top); open(f'{dd}/de10_top.v', 'w').write(wrapper(tag))
    shutil.copy('rtl/race_cell2f.v', dd); shutil.copy('fpga_runs/xor0/race_fpga.qpf', dd)
    open(f'{dd}/race_fpga.sdc', 'w').write(SDC)
    open(f'{dd}/race_fpga.qsf', 'w').write(open('fpga_runs/xor0/race_fpga.qsf').read()
                                         .replace('race_top_xor0.v', f'race_top_{tag}.v').replace('race_cell2.v', 'race_cell2f.v'))
    open(f'{dd}/tot.txt', 'w').write(str(TOT))
    # expected (simulator)
    nc = net.n_cells; F = max(len(s) for s in net.src); Xv = d.Xg(4)[d.va]; yv = d.y[d.va]
    a = train_fast(copy.deepcopy(net), X, Y, E1)
    idx = []; off = 0; vals = []
    for c in range(nc):
        for e in range(len(net.src[c])):
            if (c, e) in stk: idx.append(off + e); vals.append(stk[(c, e)])
        off += len(net.src[c])
    def acc(f, dv=None): p, _ = predict_f(net, f, Xv, None, dv); return float((p == yv).mean())
    res = dict(tag=tag, TOT=TOT, scan_order='reversed', E1=E1, E2=E2, dead=dead,
               stuck=[[int(c), int(e), int(v)] for (c, e), v in stk.items()],
               clean=dict(stop_ep=int(a['epochs'] - 1), hits=int(a['hits']), final=[int(v) for v in a['final']], val=acc(a['final'])))
    dv = np.zeros(nc, np.int64); dv[dead] = 1
    b = train_fast(copy.deepcopy(net), X, Y, E2, dly0=a['final'], dead=dv)
    res['dead_phase'] = dict(fsel=1, stop_ep=int(b['epochs'] - 1), hits=int(b['hits']), final=[int(v) for v in b['final']],
                             val_A=acc(a['final'], dv), val_B=acc(b['final'], dv))
    frz = np.zeros((nc, F), np.int64)
    for (c, e) in stk: frz[c, e] = 1
    fA = a['final'].copy(); fA[idx] = vals
    s_ = train_fast(copy.deepcopy(net), X, Y, E2, frz=frz, dly0=fA)
    reg = s_['final'].copy(); reg[idx] = a['final'][idx]      # RTL register view of stuck edges
    fB = s_['final']
    res['stuck_phase'] = dict(fsel=2, stop_ep=int(s_['epochs'] - 1), hits=int(s_['hits']), final=[int(v) for v in reg],
                              val_A=acc(fA), val_B=acc(fB))
    json.dump(res, open(f'{dd}/expected.json', 'w'))
    print(tag, TOT, 'dead', len(dead), 'stuck', len(stk), {k: {q: res[k][q] for q in res[k] if q != 'final'} for k in ('clean', 'dead_phase', 'stuck_phase')})
