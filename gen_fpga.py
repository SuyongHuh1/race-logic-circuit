"""P3: DE10-Nano project for the self-training XOR substrate (seed 2)."""
import numpy as np, copy, json, subprocess
from racesim import task
from golden import GoldenNet, train_hw
import gen_p2

def make(task_name='xor', layers=[32,32], th=(1,2,3), seed=2, epochs=1500, tag='xor2'):
    X, Y = task(task_name)
    net = GoldenNet(len(X[0]), len(Y[0]), layers, fan_in=6, theta_choices=th, seed=seed)
    net.xs_seed = list(net.xs)
    top, TOT = gen_p2.build_top(copy.deepcopy(net), X, Y, epochs, tag)
    g = train_hw(copy.deepcopy(net), X, Y, epochs=epochs, log_delays=True)
    fin = g['dlog'][-1].astype(int)
    xs, ad = 0, 0
    for v in fin: xs ^= int(v); ad = (ad + int(v)) & 255
    exp = dict(stop_ep=g['alog'][-1][0], hits=g['alog'][-1][1], xor=xs, sum=ad, frames=len(g['dlog']), TOT=TOT)
    open(f'fpga/race_top_{tag}.v', 'w').write(top)
    wrap = f"""// DE10-Nano wrapper. KEY0 = restart training. SW[1:0] selects LED view:
// 00: LED7=done LED6=heartbeat LED[2:0]=hits   01: stop epoch [7:0]
// 10: XOR of all final delays                 11: sum of all final delays mod 256
module de10_top (input wire FPGA_CLK1_50, input wire [1:0] KEY, input wire [3:0] SW, output wire [7:0] LED);
  reg [3:0] por = 4'd0; reg [1:0] k0s = 2'b11;
  always @(posedge FPGA_CLK1_50) begin k0s <= {{k0s[0], KEY[0]}}; if (!k0s[1]) por <= 4'd0; else if (por != 4'hf) por <= por + 4'd1; end
  wire rst = (por != 4'hf);
  wire done, tf_done, ev_done; wire [10:0] ep, ep_o; wire [7:0] hits_o; wire [{8*TOT-1}:0] dl;
  race_top_{tag} u (.clk(FPGA_CLK1_50), .rst(rst), .done(done), .tf_done(tf_done), .ev_done(ev_done),
                    .ep(ep), .ep_o(ep_o), .hits_o(hits_o), .dl(dl));
  reg [7:0] xs, ad; integer q;
  always @* begin xs = 8'd0; ad = 8'd0; for (q = 0; q < {TOT}; q = q + 1) begin xs = xs ^ dl[8*q +: 8]; ad = ad + dl[8*q +: 8]; end end
  reg [7:0] xs_r, ad_r; always @(posedge FPGA_CLK1_50) begin xs_r <= xs; ad_r <= ad; end
  reg [24:0] hb = 0; always @(posedge FPGA_CLK1_50) hb <= hb + 1'b1;
  assign LED = (SW[1:0] == 2'd0) ? {{done, hb[24], 3'b000, hits_o[2:0]}} :
               (SW[1:0] == 2'd1) ? ep_o[7:0] : (SW[1:0] == 2'd2) ? xs_r : ad_r;
endmodule
"""
    open('fpga/de10_top.v', 'w').write(wrap)
    json.dump(exp, open('fpga/expected.json', 'w'), indent=1)
    return exp

exp = make()
print(exp)
