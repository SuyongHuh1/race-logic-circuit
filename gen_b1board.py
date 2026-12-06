import sys, shutil, os
tag = sys.argv[1]; d = f'fpga_runs/{tag}'
open(f'{d}/de10_top.v', 'w').write("""// B1 board wrapper. ISSP src: [15] start, [14:9] jitter-seed index, [8:0] edge readout select.
// probe[63:0] = {4'd0, done, ep[12:0], hits[7:0], d[5:0], cyc[31:0]}
module de10_top (input wire FPGA_CLK1_50, input wire [1:0] KEY, input wire [3:0] SW, output wire [7:0] LED);
  wire clk = FPGA_CLK1_50; wire [15:0] src;
  reg [2:0] sr = 0; always @(posedge clk) sr <= {sr[1:0], src[15]};
  wire start = sr[1] & ~sr[2];
  wire [31:0] seed_in = (src[14:9] == 0) ? 32'd0 : ({26'd0, src[14:9]} * 32'h9E3779B9);
  wire done; wire [12:0] ep; wire [7:0] hits; wire [5:0] d_o; wire [31:0] cyc;
  phys_top u (.clk(clk), .start(start), .seed_in(seed_in), .rsel(src[8:0]), .done(done), .ep_o(ep), .hits_o(hits), .d_o(d_o), .cyc(cyc));
  wire [63:0] probe = {4'd0, done, ep, hits, d_o, cyc};
  altsource_probe #(.sld_auto_instance_index("YES"), .sld_instance_index(0), .instance_id("B1"),
    .probe_width(64), .source_width(16), .source_initial_value("0"), .enable_metastability("YES"))
    issp (.probe(probe), .source(src), .source_clk(clk), .source_ena(1'b1));
  assign LED = {done, hits[6:0]};
endmodule
""")
q = open('fpga_runs/b0/race_fpga.qsf').read().replace('set_global_assignment -name VERILOG_FILE de10_top.v',
    'set_global_assignment -name VERILOG_FILE de10_top.v\nset_global_assignment -name VERILOG_FILE phys_top.v\nset_global_assignment -name VERILOG_FILE phys_cell.v')
open(f'{d}/race_fpga.qsf', 'w').write(q)
shutil.copy('fpga_runs/b0/race_fpga.qpf', d)
open(f'{d}/race_fpga.sdc', 'w').write("create_clock -name clk50 -period 20.000 [get_ports FPGA_CLK1_50]\nderive_clock_uncertainty\nset_false_path -from [get_ports {KEY[*] SW[*]}]\nset_false_path -to [get_ports {LED[*]}]\n")
