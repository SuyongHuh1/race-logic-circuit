"""v1.5 physical boards (stage 4): XOR [12,12] / parity3 [12,12,12], v1.5 spec (PHYS_V15, KM 3, KE 1), net seed 0, cap 3000, eval tap 2; fitter SEED 1, 2.
Run with PHYS_V3=1 PHYS_V15=1 PHYS_KM=3 PHYS_KE=1 SIG0=2 SIG1=0.5 and PHYS_L/TASK/TG env (one task per process)."""
import os, shutil, json
from gen_phys import gen
W = """// v2 physical board wrapper. ISSP src[31:0]: [31] start, [30] freeze, [29] no-init, [28] write strobe, [27:22] write data,
// [13:9] jitter-seed index, [8:0] edge address. probe[143:0] = {nev, nfs, nfm, 11'd0, done, allfire, ep, hits, h0, ntok, d, cyc}
// nev = evaluated pattern-frames, nfs = strict failures (wrong rail first), nfm = margin failures (inside the eval margin) in this run.
module de10_top (input wire FPGA_CLK1_50, input wire [1:0] KEY, input wire [3:0] SW, output wire [7:0] LED);
  wire clk = FPGA_CLK1_50; wire [31:0] src;
  reg [2:0] sr = 0, sw = 0; always @(posedge clk) begin sr <= {sr[1:0], src[31]}; sw <= {sw[1:0], src[28]}; end
  wire start = sr[1] & ~sr[2]; wire wr = sw[1] & ~sw[2];
  wire [31:0] seed_in = (src[13:9] == 0) ? 32'd0 : ({27'd0, src[13:9]} * 32'h9E3779B9);
  wire done, allfire; wire [12:0] ep; wire [7:0] hits, h0; wire [15:0] ntok, nev, nfs, nfm; wire [5:0] d_o; wire [31:0] cyc;
  phys_top u (.clk(clk), .start(start), .frz(src[30]), .noinit(src[29]), .wr(wr), .wdata(src[27:22]), .seed_in(seed_in), .rsel(src[8:0]),
              .done(done), .ep_o(ep), .hits_o(hits), .d_o(d_o), .cyc(cyc), .allfire(allfire), .h0(h0), .ntok(ntok), .nev(nev), .nfs(nfs), .nfm(nfm));
  wire [143:0] probe = {nev, nfs, nfm, 11'd0, done, allfire, ep, hits, h0, ntok, d_o, cyc};
  altsource_probe #(.sld_auto_instance_index("YES"), .sld_instance_index(0), .instance_id("PV2"),
    .probe_width(144), .source_width(32), .source_initial_value("0"), .enable_metastability("YES"))
    issp (.probe(probe), .source(src), .source_clk(clk), .source_ena(1'b1));
  assign LED = {done, allfire, hits[5:0]};
endmodule
"""
task, tg = os.environ['TASK'], os.environ['TG']
top, meta = gen(task, 0, 0, int(os.environ.get('NETSEED', 0)), 3000)
meta['layers_v15'] = os.environ['PHYS_L']
for P in tuple(int(v) for v in os.environ.get('PLACE', '1,2').split(',')):
    d = f'fpga_runs/{tg}{P}'; os.makedirs(d, exist_ok=True)
    open(f'{d}/phys_top.v', 'w').write(top); shutil.copy('rtl_phys/phys_cell.v', d); json.dump(meta, open(f'{d}/meta.json', 'w'))
    open(f'{d}/de10_top.v', 'w').write(W)
    for f in ['race_fpga.qpf', 'race_fpga.sdc']: shutil.copy(f'fpga_runs/tx1/{f}', d)
    q = open('fpga_runs/tx1/race_fpga.qsf').read().replace('set_global_assignment -name SEED 1', f'set_global_assignment -name SEED {P}')
    open(f'{d}/race_fpga.qsf', 'w').write(q)
print(tg, meta['E'], meta['nc'])
