module de10_top (input wire FPGA_CLK1_50, input wire [1:0] KEY, input wire [3:0] SW, output wire [7:0] LED);
  reg clk25 = 1'b0; always @(posedge FPGA_CLK1_50) clk25 <= ~clk25;
  wire clk = clk25; wire [15:0] src;
  reg [3:0] por = 4'd0; reg [1:0] k0s = 2'b11;
  always @(posedge clk) begin k0s <= {k0s[0], KEY[0]}; if (!k0s[1] || src[15]) por <= 4'd0; else if (por != 4'hf) por <= por + 4'd1; end
  wire rst = (por != 4'hf);
  wire done, tf_done, ev_done; wire [12:0] ep, ep_o; wire [10:0] hits_o; wire [7:0] so;
  reg s14d = 1'b0; always @(posedge clk) s14d <= src[14];
  wire sh = done & src[14] & ~s14d;              // one shift per rising edge of source bit 14
  race_top_dv3s4 u (.clk(clk), .rst(rst), .done(done), .tf_done(tf_done), .ev_done(ev_done),
                    .ep(ep), .ep_o(ep_o), .hits_o(hits_o), .sh(sh), .so(so));
  reg [31:0] ncyc; always @(posedge clk) if (rst) ncyc <= 32'd0; else if (!done) ncyc <= ncyc + 32'd1;
  wire [71:0] probe = {6'd0, ncyc, done, ep_o, hits_o, so};
  altsource_probe #(.sld_auto_instance_index("YES"), .sld_instance_index(0), .instance_id("RACE"),
    .probe_width(72), .source_width(16), .source_initial_value("0"), .enable_metastability("YES"))
    issp (.probe(probe), .source(src), .source_clk(clk), .source_ena(1'b1));
  reg [24:0] hb = 0; always @(posedge clk) hb <= hb + 1'b1;
  assign LED = {done, hb[24], 6'd0};
endmodule
