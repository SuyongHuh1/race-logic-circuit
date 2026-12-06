// B1-T board wrapper. ISSP src[31:0]: [31] start, [30] freeze, [29] no-init (keep loaded delays), [28] write strobe,
// [27:22] write data, [13:9] jitter-seed index, [8:0] edge address (write / readout).
// probe[95:0] = {11'd0, done, allfire, ep[12:0], hits[7:0], h0[7:0], ntok[15:0], d[5:0], cyc[31:0]}
module de10_top (input wire FPGA_CLK1_50, input wire [1:0] KEY, input wire [3:0] SW, output wire [7:0] LED);
  wire clk = FPGA_CLK1_50; wire [31:0] src;
  reg [2:0] sr = 0, sw = 0; always @(posedge clk) begin sr <= {sr[1:0], src[31]}; sw <= {sw[1:0], src[28]}; end
  wire start = sr[1] & ~sr[2]; wire wr = sw[1] & ~sw[2];
  wire [31:0] seed_in = (src[13:9] == 0) ? 32'd0 : ({27'd0, src[13:9]} * 32'h9E3779B9);
  wire done, allfire; wire [12:0] ep; wire [7:0] hits, h0; wire [15:0] ntok; wire [5:0] d_o; wire [31:0] cyc;
  phys_top u (.clk(clk), .start(start), .frz(src[30]), .noinit(src[29]), .wr(wr), .wdata(src[27:22]), .seed_in(seed_in), .rsel(src[8:0]),
              .done(done), .ep_o(ep), .hits_o(hits), .d_o(d_o), .cyc(cyc), .allfire(allfire), .h0(h0), .ntok(ntok));
  wire [95:0] probe = {11'd0, done, allfire, ep, hits, h0, ntok, d_o, cyc};
  altsource_probe #(.sld_auto_instance_index("YES"), .sld_instance_index(0), .instance_id("BT"),
    .probe_width(96), .source_width(32), .source_initial_value("0"), .enable_metastability("YES"))
    issp (.probe(probe), .source(src), .source_clk(clk), .source_ena(1'b1));
  assign LED = {done, allfire, hits[5:0]};
endmodule
