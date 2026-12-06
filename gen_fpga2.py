"""P3 batch: per-config Quartus projects with JTAG (ISSP) readout of every delay."""
import numpy as np, copy, json, os, shutil
from racesim import task
from golden import GoldenNet, train_hw
import gen_p2
ROOT = 'fpga_runs'
CFGS = [('xor', [32, 32], s) for s in range(5)] + [('parity3', [32, 32, 32, 32], s) for s in (0, 1)]
QSF_PINS = open('fpga/race_fpga.qsf').read().split('set_location_assignment', 1)[1]

def wrapper(tag, TOT):
    return f"""module de10_top (input wire FPGA_CLK1_50, input wire [1:0] KEY, input wire [3:0] SW, output wire [7:0] LED);
  wire clk = FPGA_CLK1_50; wire [15:0] src;
  reg [3:0] por = 4'd0; reg [1:0] k0s = 2'b11;
  always @(posedge clk) begin k0s <= {{k0s[0], KEY[0]}}; if (!k0s[1] || src[15]) por <= 4'd0; else if (por != 4'hf) por <= por + 4'd1; end
  wire rst = (por != 4'hf);
  wire done, tf_done, ev_done; wire [12:0] ep, ep_o; wire [7:0] hits_o; wire [{8*TOT-1}:0] dl;
  race_top_{tag} u (.clk(clk), .rst(rst), .done(done), .tf_done(tf_done), .ev_done(ev_done),
                    .ep(ep), .ep_o(ep_o), .hits_o(hits_o), .dl(dl));
  reg [31:0] ncyc; always @(posedge clk) if (rst) ncyc <= 32'd0; else if (!done) ncyc <= ncyc + 32'd1;
  reg [7:0] dsel; always @(posedge clk) dsel <= (src[11:0] < {TOT}) ? dl[src[11:0]*8 +: 8] : 8'hEE;
  wire [63:0] probe = {{ncyc, done, 2'b00, ep_o, hits_o, dsel}};
  altsource_probe #(.sld_auto_instance_index("YES"), .sld_instance_index(0), .instance_id("RACE"),
    .probe_width(64), .source_width(16), .source_initial_value("0"), .enable_metastability("YES"))
    issp (.probe(probe), .source(src), .source_clk(clk), .source_ena(1'b1));
  reg [24:0] hb = 0; always @(posedge clk) hb <= hb + 1'b1;
  assign LED = {{done, hb[24], 3'b000, hits_o[2:0]}};
endmodule
"""

def make(tk, layers, seed, epochs=1500):
    tag = f'{tk}{seed}'
    X, Y = task(tk)
    net = GoldenNet(len(X[0]), len(Y[0]), layers, fan_in=6, theta_choices=(1, 2, 3), seed=seed)
    net.xs_seed = list(net.xs)
    top, TOT = gen_p2.build_top(copy.deepcopy(net), X, Y, epochs, tag)
    g = train_hw(copy.deepcopy(net), X, Y, epochs=epochs, log_delays=True)
    d = os.path.join(ROOT, tag); os.makedirs(d, exist_ok=True)
    open(f'{d}/race_top_{tag}.v', 'w').write(top)
    open(f'{d}/de10_top.v', 'w').write(wrapper(tag, TOT))
    shutil.copy('rtl/race_cell2.v', d)
    open(f'{d}/race_fpga.qpf', 'w').write('QUARTUS_VERSION = "20.1"\nPROJECT_REVISION = "race_fpga"\n')
    open(f'{d}/race_fpga.qsf', 'w').write(
        'set_global_assignment -name FAMILY "Cyclone V"\nset_global_assignment -name DEVICE 5CSEBA6U23I7\n'
        'set_global_assignment -name TOP_LEVEL_ENTITY de10_top\n'
        f'set_global_assignment -name VERILOG_FILE race_cell2.v\nset_global_assignment -name VERILOG_FILE race_top_{tag}.v\n'
        'set_global_assignment -name VERILOG_FILE de10_top.v\nset_global_assignment -name SDC_FILE race_fpga.sdc\n'
        'set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files\nset_location_assignment' + QSF_PINS)
    shutil.copy('fpga/race_fpga.sdc', d)
    open(f'{d}/tot.txt', 'w').write(str(TOT))
    exp = dict(tag=tag, TOT=TOT, stop_ep=int(g['alog'][-1][0]), hits=int(g['alog'][-1][1]), N=len(X),
               acc=g['acc'], frames=len(g['dlog']), final=[int(v) for v in g['dlog'][-1]])
    json.dump(exp, open(f'{d}/expected.json', 'w'))
    return tag, TOT, exp['stop_ep'], exp['hits'], exp['frames']

if __name__ == '__main__':
    shutil.rmtree(ROOT, ignore_errors=True)
    tags = []
    for tk, L, s in CFGS:
        r = make(tk, L, s); tags.append(r[0]); print(r, flush=True)
    open(f'{ROOT}/tags.txt', 'w').write(' '.join(tags))
