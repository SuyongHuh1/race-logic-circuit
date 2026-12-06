"""Generate the network netlist + a testbench from a GoldenNet, run Icarus,
and compare every cell's fire cycle and cause against the golden model."""
import numpy as np, subprocess, sys, os
from golden import GoldenNet

FRAME = 1024


def netlist(net, tag):
    L = []
    nin, nsrc, ncell = net.n_bits_in, net.n_src, net.n_cells
    L.append(f"module race_net_{tag} (input wire clk, input wire rst, input wire frame_rst,")
    L.append(f"  input wire [4:0] mask, input wire [{nin-1}:0] xbits,")
    L.append(f"  output wire [{10*ncell-1}:0] tf, output wire [{3*ncell-1}:0] cs, output wire [{ncell-1}:0] fd,")
    L.append(f"  output wire [{60*ncell-1}:0] ta);")
    L.append("  reg [9:0] cyc;")
    L.append("  always @(posedge clk) if (rst || frame_rst) cyc <= 10'd0; else if (cyc != 10'h3ff) cyc <= cyc + 10'd1;")
    L.append(f"  wire [{nsrc + ncell - 1}:0] fl;  // fire levels of every node")
    for i in range(nin):
        L.append(f"  assign fl[{2*i}]   = (cyc >= (xbits[{i}] ? 10'd0 : 10'd40));")
        L.append(f"  assign fl[{2*i+1}] = (cyc >= (xbits[{i}] ? 10'd40 : 10'd0));")
    L.append(f"  assign fl[{2*nin}] = 1'b1;")
    for c in range(ncell):
        srcs = net.src[c]
        fan = len(srcs)
        dinit = 0
        for e in range(fan):
            dinit |= int(net.dly[c][e]) << (8 * e)
        seed = net.xs_seed[c]
        srcbus = "{" + ", ".join(f"fl[{int(s)}]" for s in reversed(srcs)) + "}"
        L.append(f"  race_cell #(.FANIN({fan}), .THETA({net.theta[c]}), .SEED(32'h{seed:08x}), "
                 f".DINIT({8*fan}'h{dinit:0{2*fan}x})) u{c} (.clk(clk), .rst(rst), .frame_rst(frame_rst), "
                 f".cyc(cyc), .mask(mask), .src_fire({srcbus}), .dwe(1'b0), .dsel(3'd0), .dval(8'd0), "
                 f".fire(fl[{nsrc + c}]), .cause(cs[{3*c+2}:{3*c}]), .tfire(tf[{10*c+9}:{10*c}]), .fired(fd[{c}]), .delays(), .tarr(ta[{60*c+10*fan-1}:{60*c}]));")
    L.append("endmodule")
    return "\n".join(L)


def testbench(net, tag, frames):
    nin, ncell = net.n_bits_in, net.n_cells
    L = ["`timescale 1ns/1ps", f"module tb_{tag};",
         "  reg clk = 0, rst = 1, frame_rst = 0; reg [4:0] mask = 0;",
         f"  reg [{nin-1}:0] xbits = 0;",
         f"  wire [{10*ncell-1}:0] tf; wire [{3*ncell-1}:0] cs; wire [{ncell-1}:0] fd; wire [{60*ncell-1}:0] ta;",
         f"  race_net_{tag} dut(.clk(clk), .rst(rst), .frame_rst(frame_rst), .mask(mask), .xbits(xbits), .tf(tf), .cs(cs), .fd(fd), .ta(ta));",
         "  always #5 clk = ~clk;", "  integer f, c, fh;",
         "  task run_frame(input [31:0] xb, input [4:0] mk); begin",
         "    xbits = xb; mask = mk; @(negedge clk) frame_rst = 1; @(negedge clk) frame_rst = 0;",
         f"    repeat ({FRAME - 1}) @(negedge clk);",
         f"    for (c = 0; c < {ncell}; c = c + 1) $fwrite(fh, \"%0d %0d %0d \", fd[c], tf[10*c +: 10], cs[3*c +: 3]);",
         f"    $fwrite(fh, \"| \");",
         f"    for (c = 0; c < {6*ncell}; c = c + 1) $fwrite(fh, \"%0d \", ta[10*c +: 10]);",
         "    $fwrite(fh, \"\\n\"); end endtask",
         "  initial begin", f"    fh = $fopen(\"rtl/out_{tag}.txt\", \"w\");",
         "    @(negedge clk); @(negedge clk) rst = 0;"]
    for xb, k in frames:
        xv = sum(int(b) << i for i, b in enumerate(xb))
        L.append(f"    run_frame({xv}, 5'd{(1 << k) - 1});")
    L += ["    $fclose(fh); $finish; end", "endmodule"]
    return "\n".join(L)


def check(n_in, n_out, layers, th, seed, nframes=150, tag='t'):
    net = GoldenNet(n_in, n_out, layers, fan_in=6, theta_choices=th, seed=seed)
    net.xs_seed = list(net.xs)
    rng = np.random.default_rng(seed)
    frames = [(list(rng.integers(0, 2, n_in)), int(rng.integers(0, 6))) for _ in range(nframes)]
    os.makedirs('rtl', exist_ok=True)
    open(f'rtl/race_net_{tag}.v', 'w').write(netlist(net, tag))
    open(f'rtl/tb_{tag}.v', 'w').write(testbench(net, tag, frames))
    r = subprocess.run(['iverilog', '-g2012', '-DVERIF', '-o', f'rtl/sim_{tag}', 'rtl/race_cell.v',
                        f'rtl/race_net_{tag}.v', f'rtl/tb_{tag}.v'], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr); sys.exit(1)
    subprocess.run(['vvp', f'rtl/sim_{tag}'], capture_output=True, text=True, check=True)
    rows = open(f'rtl/out_{tag}.txt').read().strip().splitlines()
    mism_t = mism_c = notfired = total = 0
    first_bad = None
    for fi, ((xb, k), row) in enumerate(zip(frames, rows)):
        vals = list(map(int, row.split()))
        t, cause, _ = net.forward(xb, k)
        for c in range(net.n_cells):
            fdv, tfv, csv = vals[3 * c: 3 * c + 3]
            total += 1
            if not fdv:
                notfired += 1
            if tfv != t[net.n_src + c]:
                mism_t += 1; first_bad = first_bad or (fi, c, tfv, t[net.n_src + c])
            if csv != cause[c]:
                mism_c += 1
    return dict(frames=len(rows), cells=net.n_cells, compared=total, time_mismatch=mism_t,
                cause_mismatch=mism_c, not_fired=notfired, first_bad=first_bad)


if __name__ == '__main__':
    print('XOR net   ', check(2, 1, [32, 32], (1, 2, 3), seed=1, tag='xor'))
    print('parity3   ', check(3, 1, [32, 32], (1, 2, 3), seed=2, tag='p3'))
    print('adder2 3L ', check(4, 3, [64, 64, 64], (1, 2, 3, 4), seed=3, nframes=60, tag='a2'))
