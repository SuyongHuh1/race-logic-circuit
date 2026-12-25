"""P2: generate the self-training top (cells + token trees + controller +
pattern ROM), simulate a full training run in Icarus, and compare every
training frame's delays and every evaluation with golden.train_hw."""
import os as _os
EVM = int(_os.environ.get("EVM", "0"))   # v2 eval margin (cycles)
V3CELL = _os.environ.get("V3CELL") == "1"   # v3: race_cell3 with GMAX/NMAX/SHARED from env, ORDER env -> sequential pattern order
V3_G, V3_N, V3_SH, V3_ORD = int(_os.environ.get("GMAX", "7")), int(_os.environ.get("NMAX", "200")), int(_os.environ.get("RSHARED", "0")), int(_os.environ.get("ORDER", "0"))
V15_NMIN, V15_NW, V15_CW, V15_AW = int(_os.environ.get("NMIN", "2")), int(_os.environ.get("NW", "8")), int(_os.environ.get("CW", "8")), int(_os.environ.get("AW", "10"))   # v1.5 widths
NE_T = int(_os.environ.get('NE_T', '1024'))   # V10 raw-input no-event time
V3S = _os.environ.get('V3SLEEP') == '1'; V3_WK, V3_SK, V3_SLE = int(_os.environ.get('WAKEK', 1)), int(_os.environ.get('SLEEPK', 5)), int(_os.environ.get('SLEND', 50))
V15_TL, V15_MG, V15_KSUB, V15_KCAP = int(_os.environ.get("TLATE", "40")), int(_os.environ.get("MARGIN", "6")), int(_os.environ.get("KSUB", "0")), int(_os.environ.get("KCAP", "99"))
import numpy as np, subprocess, sys, os, copy, json
from golden import GoldenNet, train_hw, k_table, GSEED


def build_top(net, X, Y, epochs, tag, eval_every=5, cut=None, klink=0, scan=False, ovr=0):
    """ovr=P: Y is a vector of class labels (0..9); the target bit of all P outputs is (label == ksel), ksel a top input."""
    raw = int(np.max(X)) >= 300000   # V10 (12-06): raw two-rail event times (N-MNIST E1), 6 bits per rail, 63 = no event -> fires at NE_T
    graded = (not raw) and int(np.max(X)) >= 100000
    if graded:
        G = (int(np.max(X)) - 100000) // 100
        assert all((int(v) - 100000) // 100 == G for v in np.ravel(X))
    nin, nout, nsrc, ncell = net.n_bits_in, net.n_bits_out, net.n_src, net.n_cells
    N = len(X); m = max(1, int(np.log2(N)))
    HB = max(8, m + 1); YB = max(8, nout); MEM = N > int(_os.environ.get('MEMTH', '256'))   # v3.1: MEMTH=0 forces the block-RAM ROM path (diagnostic)
    build_top.hex = {}
    layer_of = {}
    for L, nodes in enumerate(net.layer_nodes, start=1):
        for nd in nodes:
            layer_of[nd - nsrc] = L
    LMAX = len(net.layer_nodes)
    fans = [len(s) for s in net.src]
    off = np.concatenate([[0], np.cumsum(fans)]).astype(int)
    TOT = int(off[-1])
    out_cell = [nd - nsrc for nd in net.out_nodes]
    V = []
    V.append(f"module race_top_{tag} (input wire clk, input wire rst, output reg done,")
    V.append(f"  output reg tf_done, output reg ev_done, output reg [12:0] ep, output reg [12:0] ep_o, output reg [{HB-1}:0] hits_o,")
    V.append((f"  input wire [3:0] ksel," if ovr else "") + (f"  input wire sh, output wire [7:0] so);" if scan else f"  output wire [{8*TOT-1}:0] dl);"))
    V.append(f"  localparam N = {N}, E = {epochs}, LMAX = {LMAX};")
    V.append("  localparam S_INIT=0,S_EPOCH=1,S_FRST=2,S_FWD=3,S_DEC=4,S_BWD=5,S_EFRST=6,S_EFWD=7,S_ECHK=8,S_DONE=9;")
    V.append(f"  reg [3:0] state; reg [11:0] cyc; reg [4:0] mask;")
    XW = 12 * nin if raw else (4 * nin if graded else 8)
    if MEM:
        V.append(f"  wire [{XW-1}:0] xbits; wire [{YB-1}:0] ybits;")
    else:
        V.append(f"  reg [{XW-1}:0] xbits; reg [{YB-1}:0] ybits;")
    V.append(f"  reg [{m}:0] j, e, st, sd; reg [3:0] lcnt; reg [7:0] dwell; reg [2:0] evc; reg [{HB-1}:0] hits; reg [31:0] gx;")
    V.append("  wire frame_rst = (state == S_FRST) || (state == S_EFRST);")
    V.append("  wire dstep = (state == S_DEC); wire bphase = (state == S_BWD);")
    V.append("  always @(posedge clk) if (rst || frame_rst) cyc <= 12'd0; else if (cyc != 12'hfff) cyc <= cyc + 12'd1;")
    # xorshift for the global order
    V.append("  wire [31:0] g1 = gx ^ (gx << 13); wire [31:0] g2 = g1 ^ (g1 >> 17); wire [31:0] gnx = g2 ^ (g2 << 5);")
    V.append(f"  reg sl; reg [{m}:0] sptr; reg [{m+1}:0] etok, petok, nsf;")
    _ix = "j" if (V3CELL and V3_ORD == 1) else "((st + sd * j) & (N - 1))"
    V.append(f"  wire [{m}:0] idx = sl ? sptr : {_ix};" if V3S else f"  wire [{m}:0] idx = {_ix};")
    # pattern ROM
    def xval(x):
        if raw:
            v = 0
            for q, b in enumerate(x):
                tA, tB = (int(b) - 300000) // 256, (int(b) - 300000) % 256
                assert (tA == 255 or tA <= 62) and (tB == 255 or tB <= 62)
                v |= ((63 if tA == 255 else tA) << (12 * q)) | ((63 if tB == 255 else tB) << (12 * q + 6))
            return v
        return sum(((int(b) - 100000) % 100) << (4 * q) for q, b in enumerate(x)) if graded else sum(int(b) << q for q, b in enumerate(x))
    def yval(y): return int(y) if ovr else sum(int(b) << q for q, b in enumerate(y))
    if MEM:   # block-RAM ROMs, registered read; address = e in eval states, idx otherwise
        build_top.hex = {f'x_{tag}.hex': "\n".join(f"{xval(x):0{(XW+3)//4}x}" for x in X) + "\n",
                         f'y_{tag}.hex': "\n".join(f"{yval(y):0{((4 if ovr else YB)+3)//4}x}" for y in Y) + "\n"}
        YM = 4 if ovr else YB
        V.append(f"  reg [{XW-1}:0] xmem [0:N-1]; reg [{YM-1}:0] ymem [0:N-1]; reg [{XW-1}:0] xq; reg [{YM-1}:0] yq;")
        V.append(f'  initial begin $readmemh("x_{tag}.hex", xmem); $readmemh("y_{tag}.hex", ymem); end')
        V.append(f"  wire evst = (state == S_EFRST) || (state == S_EFWD) || (state == S_ECHK);")
        V.append(f"  wire [{m-1}:0] raddr = evst ? e[{m-1}:0] : idx[{m-1}:0];")
        V.append("  always @(posedge clk) begin xq <= xmem[raddr]; yq <= ymem[raddr]; end")
        rep = f"{{{nout}{{(yq == ksel)}}}}"
        V.append("  assign xbits = xq;" + ((f" assign ybits = {{{{{YB - nout}{{1'b0}}}}, {rep}}};" if YB > nout else f" assign ybits = {rep};") if ovr else " assign ybits = yq;"))
    else:
        V.append(f"  function [{XW-1}:0] xrom; input [7:0] i; begin case (i)")
        for i, x in enumerate(X):
            V.append(f"    {i}: xrom = {XW}'h{xval(x):x};")   # v3.1: hex literal (a decimal literal wider than 64 bits is not read correctly by every tool)
        V.append(f"    default: xrom = {XW}'d0; endcase end endfunction")
        V.append(f"  function [{YB-1}:0] yrom; input [7:0] i; begin case (i)")
        for i, y in enumerate(Y):
            V.append(f"    {i}: yrom = {YB}'d{yval(y)};")
        V.append(f"    default: yrom = {YB}'d0; endcase end endfunction")
        if ovr:   # v3.1 fix: one-vs-rest target bits in the case-ROM path too (as the block-RAM path's rep)
            V.append(f"  function [{YB-1}:0] yrom_ovr; input [7:0] i; begin yrom_ovr = {{{{{YB - nout}{{1'b0}}}}, {{{nout}{{(yrom(i) == ksel)}}}}}}; end endfunction" if YB > nout
                     else f"  function [{YB-1}:0] yrom_ovr; input [7:0] i; begin yrom_ovr = {{{nout}{{(yrom(i) == ksel)}}}}; end endfunction")
    # k schedule table as transitions
    ks = [V3_WK] * epochs if V3S else [min(max(k - V15_KSUB, 0), V15_KCAP) for k in k_table(epochs)]
    V.append("  function [4:0] kmask; input [12:0] t; begin")
    V.append(f"    kmask = 5'd{(1 << ks[0]) - 1};")
    for ep in range(1, epochs):
        if ks[ep] != ks[ep - 1]:
            V.append(f"    if (t >= {ep}) kmask = 5'd{(1 << ks[ep]) - 1};")
    V.append("  end endfunction")
    # fire levels
    V.append(f"  wire [{nsrc + ncell - 1}:0] fl;")
    for i in range(nin):
        if raw:      # rail time = 6-bit code, 63 = no event -> NE_T
            for r_ in (0, 1):
                lo_ = 12 * i + 6 * r_
                V.append(f"  assign fl[{2*i+r_}] = (cyc >= ((xbits[{lo_+5}:{lo_}] == 6'd63) ? 12'd{NE_T} : {{6'd0, xbits[{lo_+5}:{lo_}]}}));")
        elif graded:   # bright rail at G*(15-L), dark rail at G*L
            V.append(f"  assign fl[{2*i}]   = (cyc >= {G} * (12'd15 - {{8'd0, xbits[{4*i+3}:{4*i}]}}));")
            V.append(f"  assign fl[{2*i+1}] = (cyc >= {G} * {{8'd0, xbits[{4*i+3}:{4*i}]}});")
        else:
            V.append(f"  assign fl[{2*i}]   = (cyc >= (xbits[{i}] ? 12'd0 : 12'd{V15_TL}));")
            V.append(f"  assign fl[{2*i+1}] = (cyc >= (xbits[{i}] ? 12'd{V15_TL} : 12'd0));")
    V.append(f"  assign fl[{2*nin}] = 1'b1;")
    if scan:
        V.append("  wire [7:0] " + ", ".join(f"sc{c}" for c in range(ncell)) + ";")
        V.append(f"  assign so = sc{ncell-1};")
    V.append(f"  wire [{ncell-1}:0] fd; wire [{12*ncell-1}:0] tf; wire [{4*ncell-1}:0] cs; wire [{4*ncell-1}:0] to;")
    # decision tokens
    dec = {c: [] for c in out_cell}
    for b in range(nout):
        c1, c0 = out_cell[2 * b], out_cell[2 * b + 1]
        V.append(f"  wire [11:0] tr{b} = ybits[{b}] ? tf[{12*c1+11}:{12*c1}] : tf[{12*c0+11}:{12*c0}];")
        V.append(f"  wire [11:0] tw{b} = ybits[{b}] ? tf[{12*c0+11}:{12*c0}] : tf[{12*c1+11}:{12*c1}];")
        V.append(f"  wire viol{b} = ($signed({{1'b0, tw{b}}}) - $signed({{1'b0, tr{b}}})) < 13'sd{V15_MG};")
        V.append(f"  wire ok{b} = (tr{b} < tw{b});" if EVM == 0 else f"  wire ok{b} = (($signed({{1'b0, tw{b}}}) - $signed({{1'b0, tr{b}}})) >= 13'sd{EVM});")
        dec[c1].append(f"(viol{b} ? (ybits[{b}] ? 2'sd1 : -2'sd1) : 2'sd0)")
        dec[c0].append(f"(viol{b} ? (ybits[{b}] ? -2'sd1 : 2'sd1) : 2'sd0)")
    V.append("  wire allok = " + " & ".join(f"ok{b}" for b in range(nout)) + ";")
    V.append("  wire anyviol = " + " | ".join(f"viol{b}" for b in range(nout)) + ";")
    # children -> parent token sums
    crossing = set()
    kids = {c: [] for c in range(ncell)}
    for c in range(ncell):
        for e_, s in enumerate(net.src[c]):
            s = int(s)
            if s >= nsrc:
                kids[s - nsrc].append((c, e_))
    for c in range(ncell):
        th = net.theta[c]; fan = fans[c]
        dinit = 0
        for q in range(fan):
            dinit |= int(net.dly[c][q]) << (8 * q)
        def fsig(s):
            s = int(s)
            if cut is not None and klink > 0 and (s < nsrc or layer_of[s - nsrc] <= cut) and layer_of[c] > cut:
                crossing.add(s); return f"lk{s}[{klink-1}]"
            return f"fl[{s}]"
        srcbus = "{" + ", ".join(fsig(s) for s in reversed(net.src[c])) + "}"
        terms = [f"((cs[{4*k+3}:{4*k}] == 4'd{q}) ? {{{{6{{to[{4*k+3}]}}}}, to[{4*k+3}:{4*k}]}} : 10'sd0)" for k, q in kids[c]]
        tin = " + ".join(terms) if terms else "10'sd0"
        dt = dec[c][0] if c in dec else "2'sd0"
        if cut is not None and klink > 0 and layer_of[c] == cut and terms:
            V.append(f"  wire signed [9:0] tinu{c} = {tin};")
            V.append(f"  reg signed [9:0] tlk{c} [0:{klink-1}]; integer qq{c};")
            V.append(f"  always @(posedge clk) begin tlk{c}[0] <= (rst || frame_rst) ? 10'sd0 : tinu{c}; "
                     f"for (qq{c} = 1; qq{c} < {klink}; qq{c} = qq{c} + 1) tlk{c}[qq{c}] <= (rst || frame_rst) ? 10'sd0 : tlk{c}[qq{c}-1]; end")
            V.append(f"  wire signed [9:0] tin{c} = tlk{c}[{klink-1}];")
        else:
            V.append(f"  wire signed [9:0] tin{c} = {tin};")
        V.append(f"  {'race_cell3' if V3CELL else 'race_cell2'} #({(f'.GMAX({V3_G}), .NMAX({V3_N}), .SHARED({V3_SH}), ' + (f'.NMIN({V15_NMIN}), .NW({V15_NW}), .CW({V15_CW}), .AW({V15_AW}), ' if (V15_NMIN, V15_NW, V15_CW, V15_AW) != (2, 8, 8, 10) else '')) if V3CELL else ''}.FANIN({fan}), .THETA({th}), .SEED(32'h{net.xs_seed[c]:08x}), .SEED2(32'h{net.xs2_seed[c]:08x}), .DINIT({8*fan}'h{dinit:0{2*fan}x})) u{c} ("
                 f".clk(clk), .rst(rst), .frame_rst(frame_rst), .cyc(cyc), .mask(mask), .src_fire({srcbus}), "
                 f".dstep(dstep), .dec_tok({dt}), .bstep(bphase && dwell == 0 && lcnt == 4'd{layer_of[c]}), .tok_in(tin{c}), "
                 f".fire(fl[{nsrc+c}]), .cause(cs[{4*c+3}:{4*c}]), .tfire(tf[{12*c+11}:{12*c}]), .fired(fd[{c}]), "
                 f".tok_out(to[{4*c+3}:{4*c}]), " + (f".delays(), .sh(sh), .sin({'8\'d0' if c == 0 else f'sc{c-1}'}), .sout(sc{c}));" if scan else f".delays(dl[{8*int(off[c+1])-1}:{8*int(off[c])}]), .sh(1'b0), .sin(8'd0), .sout());"))
    for s_ in sorted(crossing):
        V.append(f"  reg [{klink-1}:0] lk{s_}; always @(posedge clk) lk{s_} <= (rst || frame_rst) ? {klink}'d0 : "
                 + (f"{{lk{s_}[{klink-2}:0], fl[{s_}]}};" if klink > 1 else f"fl[{s_}];"))
    # controller
    V += [
        "  always @(posedge clk) begin",
        "    tf_done <= 1'b0; ev_done <= 1'b0;",
        "    if (rst) begin state <= S_INIT; done <= 1'b0; ep <= 0; evc <= 0; gx <= 32'h%08x; sl <= 0; sptr <= 0; etok <= 0; petok <= 0; nsf <= 0; end" % GSEED,
        "    else case (state)",
        "      S_INIT: state <= S_EPOCH;",
        f"      S_EPOCH: begin gx <= gnx; st <= gnx[{m}:0] & (N - 1); sd <= (N > 1) ? ((((gnx >> 8) & (N/2 - 1)) << 1) | 1) : 1; j <= 0; state <= S_FRST;" + (" sl <= 0; etok <= 0; nsf <= (ep < E - %d) ? petok : 0;" % V3_SLE if V3S else "") + " end",
        ("      S_FRST: begin mask <= kmask(ep); state <= S_FWD; end" if MEM else ("      S_FRST: begin xbits <= xrom(idx); ybits <= %s(idx); mask <= kmask(ep); state <= S_FWD; end" % ("yrom_ovr" if ovr else "yrom"))).replace("mask <= kmask(ep);", ("mask <= sl ? 5'd%d : kmask(ep);" % ((1 << V3_SK) - 1)) if V3S else "mask <= kmask(ep);"),
        "      S_FWD: if (&fd) state <= S_DEC;",
        "      S_DEC: begin lcnt <= LMAX; dwell <= 0; state <= S_BWD;" + (" if (!sl && anyviol) etok <= etok + 1;" if V3S else "") + " end",
        "      S_BWD: if (dwell != 0) dwell <= dwell - 1; else if (lcnt == 4'd1) begin",
        "          tf_done <= 1'b1;",
    ] + ([
        "          if (sl) begin sptr <= (sptr == N - 1) ? 0 : sptr + 1;",
        "            if (j == nsf - 1) begin sl <= 0; if (evc == 0 || ep == E - 1) begin e <= 0; hits <= 0; state <= S_EFRST; end else begin ep <= ep + 1; evc <= (evc == 4) ? 0 : evc + 1; state <= S_EPOCH; end end else begin j <= j + 1; state <= S_FRST; end end",
        "          else if (j == N - 1) begin petok <= etok;",
        "            if (nsf != 0) begin sl <= 1; j <= 0; state <= S_FRST; end else begin if (evc == 0 || ep == E - 1) begin e <= 0; hits <= 0; state <= S_EFRST; end else begin ep <= ep + 1; evc <= (evc == 4) ? 0 : evc + 1; state <= S_EPOCH; end end end",
        "          else begin j <= j + 1; state <= S_FRST; end",
    ] if V3S else [
        "          if (j == N - 1) begin",
        "            if (evc == 0 || ep == E - 1) begin e <= 0; hits <= 0; state <= S_EFRST; end",
        "            else begin ep <= ep + 1; evc <= (evc == 4) ? 0 : evc + 1; state <= S_EPOCH; end",
        "          end else begin j <= j + 1; state <= S_FRST; end",
    ]) + [
        "        end else begin lcnt <= lcnt - 4'd1; dwell <= (lcnt == 4'd%d) ? %d : 0; end" % ((cut + 1) if cut is not None else 0, klink),
        ("      S_EFRST: begin mask <= 5'd0; state <= S_EFWD; end" if MEM else ("      S_EFRST: begin xbits <= xrom(e); ybits <= %s(e); mask <= 5'd0; state <= S_EFWD; end" % ("yrom_ovr" if ovr else "yrom"))),
        "      S_EFWD: if (&fd) state <= S_ECHK;",
        "      S_ECHK: begin",
        "          if (e == N - 1) begin",
        "            ev_done <= 1'b1; hits_o <= hits + allok; ep_o <= ep;",
        "            if (hits + allok == N || ep == E - 1) begin state <= S_DONE; done <= 1'b1; end",
        "            else begin ep <= ep + 1; evc <= (evc == 4) ? 0 : evc + 1; state <= S_EPOCH; end",
        "          end else begin hits <= hits + allok; e <= e + 1; state <= S_EFRST; end",
        "        end",
        "      S_DONE: done <= 1'b1;",
        "    endcase",
        "  end",
        "endmodule"]
    return "\n".join(V), TOT


def tb(tag, TOT, maxcyc, HB=8):
    return "\n".join([
        "`timescale 1ns/1ps", f"module tbp2_{tag};",
        "  reg clk = 0, rst = 1; wire done, tf_done, ev_done; wire [12:0] ep, ep_o; wire [%d:0] hits_o;" % (HB - 1),
        f"  wire [{8*TOT-1}:0] dl; integer fh, q; integer ncyc = 0;",
        f"  race_top_{tag} dut(.clk(clk), .rst(rst), .done(done), .tf_done(tf_done), .ev_done(ev_done), .ep(ep), .ep_o(ep_o), .hits_o(hits_o), .dl(dl));",
        "  always #5 clk = ~clk;",
        f"  initial begin fh = $fopen(\"rtl/p2_{tag}.txt\", \"w\"); @(negedge clk); @(negedge clk) rst = 0; end",
        "  always @(negedge clk) if (!rst) begin",
        "    ncyc = ncyc + 1;",
        f"    if (tf_done) begin $fwrite(fh, \"D\"); for (q = 0; q < {TOT}; q = q + 1) $fwrite(fh, \" %0d\", dl[8*q +: 8]); $fwrite(fh, \"\\n\"); end",
        "    if (ev_done) $fwrite(fh, \"E %0d %0d\\n\", ep_o, hits_o);",
        f"    if (done || ncyc > {maxcyc}) begin $fwrite(fh, \"END %0d %0d\\n\", done, ncyc); $fclose(fh); $finish; end",
        "  end", "endmodule"])


def run(task_name, layers, th, seed, epochs, tag, mutate=None, cell='rtl/race_cell2.v', maxcyc=3_000_000, n_init=(20, 60), netkw=None, cut=None, klink=0, XY=None):
    from racesim import task
    X, Y = task(task_name) if XY is None else XY
    netkw = dict(netkw or {}); fi = netkw.pop('fan_in', 6)
    net = GoldenNet(len(X[0]), len(Y[0]), layers, fan_in=fi, theta_choices=th, seed=seed, n_init=n_init, **netkw)
    net.xs_seed = list(net.xs); net.xs2_seed = list(net.xs2)
    rtl_net = copy.deepcopy(net)
    top, TOT = build_top(rtl_net, X, Y, epochs, tag, cut=cut, klink=klink)
    for _fn, _txt in build_top.hex.items(): open(_fn, 'w').write(_txt)
    if mutate:
        top = mutate(top)
    open(f'rtl/race_top_{tag}.v', 'w').write(top)
    open(f'rtl/tbp2_{tag}.v', 'w').write(tb(tag, TOT, maxcyc, HB=max(8, max(1, int(np.log2(len(X)))) + 1)))   # 12-06: testbench now reads hits_o at the design width (was 8 bits; wrapped for N > 256)
    r = subprocess.run(['iverilog', '-g2012', '-o', f'rtl/simp2_{tag}', cell,
                        f'rtl/race_top_{tag}.v', f'rtl/tbp2_{tag}.v'], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[:3000]); sys.exit(1)
    subprocess.run(['vvp', f'rtl/simp2_{tag}'], check=True, capture_output=True)
    lines = open(f'rtl/p2_{tag}.txt').read().strip().splitlines()
    D = [np.array(list(map(int, l.split()[1:]))) for l in lines if l.startswith('D')]
    Ev = [tuple(map(int, l.split()[1:])) for l in lines if l.startswith('E ')]
    endl = [l for l in lines if l.startswith('END')]
    g = train_hw(copy.deepcopy(net), X, Y, epochs=epochs, log_delays=True)
    nf = min(len(D), len(g['dlog']))
    bad_frames = sum(int(not np.array_equal(D[i], g['dlog'][i])) for i in range(nf))
    first_bad = next((i for i in range(nf) if not np.array_equal(D[i], g['dlog'][i])), None)
    return dict(task=task_name, seed=seed, rtl_train_frames=len(D), golden_train_frames=len(g['dlog']),
                frames_with_any_delay_mismatch=bad_frames, first_bad_frame=first_bad,
                rtl_evals=Ev, golden_evals=g['alog'], evals_equal=(Ev == [tuple(a) for a in g['alog']]),
                golden_final_acc=g['acc'], rtl_end=endl)


if __name__ == '__main__':
    for s in [2, 1]:
        print(json.dumps(run('xor', [32, 32], (1, 2, 3), s, 1500, f'xor{s}')), flush=True)


def build_top_f(net, X, Y, epochs, tag, fault, **kw):
    """build_top + fault injection. fault = dict(dead=[cells], stk={(c, e): value}, E2=epochs of the warm-restart phase).
    New top inputs: fsel (0 none, 1 dead set, 2 stuck set), keep (warm restart keeps delays), ph2 (use E2 and its mask schedule)."""
    import re
    top, TOT = build_top(net, X, Y, epochs, tag, **kw)
    E2 = fault['E2']; dead = set(fault.get('dead', [])); stk = fault.get('stk', {})
    top = top.replace(f"module race_top_{tag} (input wire clk, input wire rst,",
                      f"module race_top_{tag} (input wire clk, input wire rst, input wire [1:0] fsel, input wire keep, input wire ph2,", 1)
    lp = f"  localparam N = {len(X)}, E = {epochs},"
    assert top.count(lp) == 1
    top = top.replace(lp, f"  localparam E2 = {E2};\n  wire [12:0] EL = ph2 ? 13'd{E2} : 13'd{epochs};\n" + lp, 1)
    assert top.count("ep == E - 1") == (3 if V3S else 2)
    top = top.replace("ep == E - 1", "ep == EL - 1")
    if V3S:   # v3: constant wake mask, sleep window relative to the phase length
        assert top.count("ep < E - %d" % V3_SLE) == 1
        top = top.replace("ep < E - %d" % V3_SLE, "ep < EL - %d" % V3_SLE)
    else:
        ks = k_table(E2)
        kf = ["  function [4:0] kmask2; input [12:0] t; begin", f"    kmask2 = 5'd{(1 << ks[0]) - 1};"]
        for ep in range(1, E2):
            if ks[ep] != ks[ep - 1]:
                kf.append(f"    if (t >= {ep}) kmask2 = 5'd{(1 << ks[ep]) - 1};")
        kf.append("  end endfunction")
        top = top.replace("  function [4:0] kmask;", "\n".join(kf) + "\n  function [4:0] kmask;", 1)
        assert top.count("mask <= kmask(ep);") == 1
        top = top.replace("mask <= kmask(ep);", "mask <= ph2 ? kmask2(ep) : kmask(ep);")
    cn = 'race_cell3' if V3CELL else 'race_cell2'
    pat = re.compile(cn + r" #\((.*?)\) u(\d+) \(\.clk\(clk\), \.rst\(rst\),")
    def sub(m):
        c = int(m.group(2)); fan = len(net.src[c])
        sv = 0; sm = 0
        for (cc, e), v in stk.items():
            if cc == c:
                sv |= int(v) << (8 * e); sm |= 1 << e
        dsig = "(fsel == 2'd1)" if c in dead else "1'b0"
        ssig = f"((fsel == 2'd2) ? {fan}'d{sm} : {fan}'d0)" if sm else f"{fan}'d0"
        return (f"{cn}f #({m.group(1)}, .SVAL({8*fan}'h{sv:0{2*fan}x})) u{c} (.clk(clk), .rst(rst), "
                f".keep(keep), .dead({dsig}), .stk({ssig}),")
    top, nsub = pat.subn(sub, top)
    assert nsub == net.n_cells, (nsub, net.n_cells)
    return top, TOT
