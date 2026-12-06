// v2 physical board wrapper. ISSP src[31:0]: [31] start, [30] freeze, [29] no-init, [28] write strobe, [27:22] write data,
// [16] heater enable, [17] probe shows reference-oscillator count in the cyc field, [18] start a reference measurement (B1-H), [13:9] jitter-seed index, [8:0] edge address. probe[143:0] = {nev, nfs, nfm, 11'd0, done, allfire, ep, hits, h0, ntok, d, cyc}
// nev = evaluated pattern-frames, nfs = strict failures (wrong rail first), nfm = margin failures (inside the eval margin) in this run.
module de10_top (input wire FPGA_CLK1_50, input wire [1:0] KEY, input wire [3:0] SW, output wire [7:0] LED);
  wire clk = FPGA_CLK1_50; wire [31:0] src;
  reg [2:0] sr = 0, sw = 0; always @(posedge clk) begin sr <= {sr[1:0], src[31]}; sw <= {sw[1:0], src[28]}; end
  wire start = sr[1] & ~sr[2]; wire wr = sw[1] & ~sw[2];
  wire [31:0] seed_in = (src[13:9] == 0) ? 32'd0 : ({27'd0, src[13:9]} * 32'h9E3779B9);
  wire done, allfire; wire [12:0] ep; wire [7:0] hits, h0; wire [15:0] ntok, nev, nfs, nfm; wire [5:0] d_o; wire [31:0] cyc;
  phys_top u (.clk(clk), .start(start), .frz(src[30]), .noinit(src[29]), .wr(wr), .wdata(src[27:22]), .seed_in(seed_in), .rsel(src[8:0]),
              .done(done), .ep_o(ep), .hits_o(hits), .d_o(d_o), .cyc(cyc), .allfire(allfire), .h0(h0), .ntok(ntok), .nev(nev), .nfs(nfs), .nfm(nfm));
  wire hx; heater #(.NR(1000)) ht (.en(src[16]), .hx(hx));
  reg [2:0] sm = 0; always @(posedge clk) sm <= {sm[1:0], src[18]};
  wire [31:0] rcA, rcB; wire rbA, rbB; refosc ro (.clk(clk), .start(sm[1] & ~sm[2]), .count(rcA), .busy(rbA)); refosc rb (.clk(clk), .start(sm[1] & ~sm[2]), .count(rcB), .busy(rbB));
  wire [31:0] rcount = src[19] ? rcB : rcA; wire rbusy = rbA | rbB;
  wire [143:0] probe = {nev, nfs, nfm, 9'd0, hx, rbusy, done, allfire, ep, hits, h0, ntok, d_o, src[17] ? rcount : cyc};
  altsource_probe #(.sld_auto_instance_index("YES"), .sld_instance_index(0), .instance_id("PV2"),
    .probe_width(144), .source_width(32), .source_initial_value("0"), .enable_metastability("YES"))
    issp (.probe(probe), .source(src), .source_clk(clk), .source_ena(1'b1));
  assign LED = {done, allfire, hits[5:0]};
endmodule
