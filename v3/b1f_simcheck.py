"""B1-F SIM check: Icarus (SIM delays) vs phys_ref, two runs in one TB: S (fsel 0, from d0) then B (fault fsel, noinit, stuck taps written over S's final state)."""
import sys, os, json, subprocess; sys.path.insert(0, '.')
for k, v in dict(PHYS_V3='1', PHYS_L='12,12,12', PHYS_V15='1', PHYS_SLEEP='1', PHYS_KS='4', PHYS_SLEND='50', PHYS_KM='6', PHYS_KE='1').items(): os.environ[k] = v
import phys_ref as P
F = json.load(open('v3/b1f_fset.json')); m = json.load(open('fpga_runs/pzf1/meta.json')); E = m['E']
fs = int(sys.argv[1]); idx = int(sys.argv[2]); sd = 0 if idx == 0 else (idx * 0x9E3779B9) & 0xffffffff
st = [] if fs == 1 else (F['s1'] if fs == 2 else F['s2']); dd = F['dead'] if fs == 1 else []
writes = "".join(f"    rsel = {k}; wd = {F['tap'][str(k)]}; #100 wr = 1; @(posedge clk); @(posedge clk); wr = 0; @(posedge clk);\n" for k in st)
tb = f"""`timescale 1ps/1fs
module tb;
  reg clk = 0; always #10000 clk = ~clk;
  reg start = 0, noinit = 0; reg [1:0] fsel = 0; reg [8:0] rsel = 0; reg wr = 0; reg [5:0] wd = 0; wire done; wire [12:0] ep; wire [7:0] hits; wire [5:0] d_o; wire [31:0] cyc;
  phys_top dut (.clk(clk), .start(start), .frz(1'b0), .noinit(noinit), .wr(wr), .wdata(wd), .seed_in(32'd{sd}), .rsel(rsel), .done(done), .ep_o(ep), .hits_o(hits), .d_o(d_o), .cyc(cyc), .allfire(), .h0(), .ntok(), .nev(), .nfs(), .nfm(), .fsel(fsel));
  integer k;
  initial begin
    @(posedge clk); start = 1; @(posedge clk); @(posedge clk); start = 0;
    wait (done); #1000; $display("EP1 %0d HITS %0d", ep, hits);
    for (k = 0; k < {E}; k = k + 1) begin rsel = k; #100; $display("D1 %0d %0d", k, d_o); end
{writes}    fsel = {fs}; noinit = 1; @(posedge clk); start = 1; @(posedge clk); @(posedge clk); start = 0; @(posedge clk); @(posedge clk);
    wait (done); #1000; $display("EP2 %0d HITS %0d", ep, hits);
    for (k = 0; k < {E}; k = k + 1) begin rsel = k; #100; $display("D2 %0d %0d", k, d_o); end
    $finish;
  end
endmodule
"""
open('/tmp/tbf.v', 'w').write(tb)
subprocess.run(['iverilog', '-g2012', '-DSIM', '-o', '/tmp/pzf.vvp', 'fpga_runs/pzf1/phys_top.v', 'fpga_runs/pzf1/phys_cell.v', '/tmp/tbf.v'], check=True)
out = subprocess.run(['vvp', '-n', '/tmp/pzf.vvp'], capture_output=True, text=True).stdout
R = {}; D1 = {}; D2 = {}
for l in out.split('\n'):
    p = l.split()
    if p[:1] in (['EP1'], ['EP2']): R[p[0]] = (int(p[1]), int(p[3]))
    if p[:1] == ['D1']: D1[int(p[1])] = int(p[2])
    if p[:1] == ['D2']: D2[int(p[1])] = int(p[2])
S = P.run('parity3', 0, 0, 0, 3000, m, sd)
dA = list(S['d'])
for k in st: dA[k] = F['tap'][str(k)]
B = P.run('parity3', 0, 0, 0, 3000, m, sd, d_init=dA, dead=dd, stuck=st)
print(json.dumps(dict(fsel=fs, idx=idx, rtl_S=R.get('EP1'), ref_S=(S['ep'], S['hits']), S_match=sum(D1[k] == S['d'][k] for k in range(E)),
                      rtl_B=R.get('EP2'), ref_B=(B['ep'], B['hits']), B_match=sum(D2[k] == B['d'][k] for k in range(E)), E=E)))
