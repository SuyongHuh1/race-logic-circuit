// B0: cause-latch window. Two tapped LUT delay lines A, B.
// mode 0 (ring): selected line is closed into a ring oscillator through a NAND; edges counted in a 2^20-cycle window -> tap delay.
// mode 1 (race): one launch flop drives both lines; their outputs race into a theta=2 cause latch:
//   thA = B was already high when A rose (A is the 2nd arrival), thB likewise. Neither set = inside the window.
// ISSP src: [15] clear, [14] start, [13] mode, [12] ring line, [11:6] tap B, [5:0] tap A.
// probe: {done, thB, thA, cnt[31:0]}
module de10_top (input wire FPGA_CLK1_50, input wire [1:0] KEY, input wire [3:0] SW, output wire [7:0] LED);
  localparam NT = 64, NF = 8;
  wire clk = FPGA_CLK1_50; wire [15:0] src;
  reg [1:0] st = 0, cl = 0; reg st_d = 0; reg [20:0] w = 0; reg en = 0, done = 0, launch = 0;
  wire mode = src[13];
  always @(posedge clk) begin
    st <= {st[0], src[14]}; cl <= {cl[0], src[15]}; st_d <= st[1];
    if (cl[1]) begin en <= 0; done <= 0; launch <= 0; end
    else if (st[1] & ~st_d) begin
      if (mode) launch <= 1; else begin w <= 0; en <= 1; done <= 0; end
    end else if (en) begin w <= w + 1; if (w == 21'h0fffff) begin en <= 0; done <= 1; end end
  end
  wire [1:0] out; wire [5:0] tap [0:1];
  assign tap[0] = src[5:0]; assign tap[1] = src[11:6];
  genvar L, T;
  generate for (L = 0; L < 2; L = L + 1) begin : g
    wire en_l = en & ~mode & (src[12] == L);
    wire [NF+NT:0] c; wire tap_out;
    (* keep *) wire n0 = mode ? launch : ~(en_l & tap_out);
    assign c[0] = n0;
    for (T = 0; T < NF + NT; T = T + 1) begin : d
      lcell u (.in(c[T]), .out(c[T+1]));
    end
    wire [NT-1:0] taps = c[NF+NT:NF+1];
    assign tap_out = taps[tap[L]];
    assign out[L] = tap_out;
  end endgenerate
  // cause latch (theta = 2 of 2): each input's own rising edge records whether the other was already high
  reg thA = 0, thB = 0;
  always @(posedge out[0] or posedge cl[1]) if (cl[1]) thA <= 0; else thA <= out[1];
  always @(posedge out[1] or posedge cl[1]) if (cl[1]) thB <= 0; else thB <= out[0];
  // ring edge counter
  wire rclk = out[src[12]];
  reg [31:0] cnt = 0;
  always @(posedge rclk or posedge cl[1]) if (cl[1]) cnt <= 0; else if (~mode) cnt <= cnt + 1;
  wire [71:0] probe = {37'd0, done, thB, thA, cnt};
  altsource_probe #(.sld_auto_instance_index("YES"), .sld_instance_index(0), .instance_id("B0"),
    .probe_width(72), .source_width(16), .source_initial_value("0"), .enable_metastability("YES"))
    issp (.probe(probe), .source(src), .source_clk(clk), .source_ena(1'b1));
  assign LED = {done, en, launch, thB, thA, 3'd0};
endmodule
