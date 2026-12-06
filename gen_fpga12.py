"""R4 power-measurement bitstream d1p1: the d1s1b core unchanged + wrapper with
src[8] stop (freezes the 25 MHz clock), src[9] loop (on done: auto-restart the same training run), loop counter in probe.
ISSP is clocked from the 50 MHz board clock so it keeps working while the core clock is stopped."""
import os, shutil
src_tag, tag = 'd1s1b', 'd1p1'
W = f"""module de10_top (input wire FPGA_CLK1_50, input wire [1:0] KEY, input wire [3:0] SW, output wire [7:0] LED);
  wire [15:0] src;
  reg [1:0] stp = 2'b00; always @(posedge FPGA_CLK1_50) stp <= {{stp[0], src[8]}};
  reg clk25 = 1'b0; always @(posedge FPGA_CLK1_50) if (!stp[1]) clk25 <= ~clk25;
  wire clk = clk25;
  reg [3:0] por = 4'd0; reg [1:0] k0s = 2'b11; reg [1:0] r15 = 2'b00, lp = 2'b00;
  wire done, tf_done, ev_done; wire [12:0] ep, ep_o; wire [10:0] hits_o; wire [7:0] so;
  wire rst = (por != 4'hf);
  reg [6:0] nloop = 7'd0;
  always @(posedge clk) begin
    k0s <= {{k0s[0], KEY[0]}}; r15 <= {{r15[0], src[15]}}; lp <= {{lp[0], src[9]}};
    if (!k0s[1] || r15[1]) begin por <= 4'd0; if (r15[1]) nloop <= 7'd0; end
    else if (done && lp[1] && !rst) begin por <= 4'd0; nloop <= nloop + 7'd1; end
    else if (por != 4'hf) por <= por + 4'd1;
  end
  reg [1:0] s14 = 2'b00; always @(posedge clk) s14 <= {{s14[0], src[14]}};
  reg s14d = 1'b0; always @(posedge clk) s14d <= s14[1];
  wire sh = done & s14[1] & ~s14d;
  race_top_{src_tag} u (.clk(clk), .rst(rst), .done(done), .tf_done(tf_done), .ev_done(ev_done),
                    .ep(ep), .ep_o(ep_o), .hits_o(hits_o), .sh(sh), .so(so));
  reg [31:0] ncyc; always @(posedge clk) if (rst) ncyc <= 32'd0; else if (!done) ncyc <= ncyc + 32'd1;
  wire [71:0] probe = {{nloop, ncyc, done, ep_o, hits_o, so}};
  altsource_probe #(.sld_auto_instance_index("YES"), .sld_instance_index(0), .instance_id("RACE"),
    .probe_width(72), .source_width(16), .source_initial_value("0"), .enable_metastability("YES"))
    issp (.probe(probe), .source(src), .source_clk(FPGA_CLK1_50), .source_ena(1'b1));
  assign LED = {{done, stp[1], lp[1], 5'd0}};
endmodule
"""
SDC = """create_clock -name clk50 -period 20.000 [get_ports FPGA_CLK1_50]
create_generated_clock -name clk25 -source [get_ports FPGA_CLK1_50] -divide_by 2 [get_registers {clk25}]
derive_clock_uncertainty
set_false_path -from [get_ports {KEY[*] SW[*]}]
set_false_path -to [get_ports {LED[*]}]
set_false_path -from [get_clocks clk50] -to [get_registers {stp[*] r15[*] lp[*] s14[*]}]
"""
d = f'fpga_runs/{tag}'; os.makedirs(d, exist_ok=True)
for f in os.listdir(f'fpga_runs/{src_tag}'):
    if f not in ('de10_top.v', 'race_fpga.sdc'): shutil.copy(f'fpga_runs/{src_tag}/{f}', d)
open(f'{d}/de10_top.v', 'w').write(W); open(f'{d}/race_fpga.sdc', 'w').write(SDC); print(os.listdir(d))
