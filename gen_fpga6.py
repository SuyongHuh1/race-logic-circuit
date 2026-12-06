"""d1s1b: same net as d1s1 + (A) scan-chain readout + (B) 25 MHz core clock."""
import copy, json, os, shutil, numpy as np, gen_p2, d1rtl
from fasthw import train_fast
from digits import predict
import dgray as d
tag = 'd1s1b'
def wrapper(tag, HB=11):
    return f"""module de10_top (input wire FPGA_CLK1_50, input wire [1:0] KEY, input wire [3:0] SW, output wire [7:0] LED);
  reg clk25 = 1'b0; always @(posedge FPGA_CLK1_50) clk25 <= ~clk25;
  wire clk = clk25; wire [15:0] src;
  reg [3:0] por = 4'd0; reg [1:0] k0s = 2'b11;
  always @(posedge clk) begin k0s <= {{k0s[0], KEY[0]}}; if (!k0s[1] || src[15]) por <= 4'd0; else if (por != 4'hf) por <= por + 4'd1; end
  wire rst = (por != 4'hf);
  wire done, tf_done, ev_done; wire [12:0] ep, ep_o; wire [{HB-1}:0] hits_o; wire [7:0] so;
  reg s14d = 1'b0; always @(posedge clk) s14d <= src[14];
  wire sh = done & src[14] & ~s14d;              // one shift per rising edge of source bit 14
  race_top_{tag} u (.clk(clk), .rst(rst), .done(done), .tf_done(tf_done), .ev_done(ev_done),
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
SDC = """create_clock -name clk50 -period 20.000 [get_ports FPGA_CLK1_50]
create_generated_clock -name clk25 -source [get_ports FPGA_CLK1_50] -divide_by 2 [get_registers {clk25}]
derive_clock_uncertainty
set_false_path -from [get_ports {KEY[*] SW[*]}]
set_false_path -to [get_ports {LED[*]}]
"""
if __name__ == '__main__':
    X, Y = d1rtl.data(); net = d1rtl.make_net()
    top, TOT = gen_p2.build_top(copy.deepcopy(net), X, Y, d1rtl.EP, tag, scan=True)
    dd = os.path.join('fpga_runs', tag); os.makedirs(dd, exist_ok=True)
    for fn, txt in gen_p2.build_top.hex.items(): open(f'{dd}/{fn}', 'w').write(txt)
    open(f'{dd}/race_top_{tag}.v', 'w').write(top); open(f'{dd}/de10_top.v', 'w').write(wrapper(tag))
    shutil.copy('rtl/race_cell2.v', dd); shutil.copy('fpga_runs/xor0/race_fpga.qpf', dd)
    open(f'{dd}/race_fpga.sdc', 'w').write(SDC)
    open(f'{dd}/race_fpga.qsf', 'w').write(open('fpga_runs/xor0/race_fpga.qsf').read().replace('race_top_xor0.v', f'race_top_{tag}.v'))
    open(f'{dd}/tot.txt', 'w').write(str(TOT))
    f = train_fast(copy.deepcopy(net), X, Y, d1rtl.EP)
    pv, _ = predict(net, f['final'], d.Xg(4)[d.va])
    json.dump(dict(tag=tag, TOT=TOT, stop_ep=int(f['epochs'] - 1), hits=int(f['hits']), N=int(f['N']),
                   final=[int(v) for v in f['final']], scan_order='reversed', val_acc=float((pv == d.y[d.va]).mean())),
              open(f'{dd}/expected.json', 'w'))
    print(tag, 'TOT', TOT, 'expected hits', f['hits'], 'val', float((pv == d.y[d.va]).mean()))
