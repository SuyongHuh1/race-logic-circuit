// Phase A of the physical-delay demo: characterise tapped LUT delay lines.
// NL lines, each = NAND(en, tap_out) -> 8 fixed LCELLs -> NT-tap LCELL chain -> tap mux (sel) -> back to NAND = ring oscillator.
// Ring edges are counted during a 2^20-cycle (50 MHz) window; loop delay = window / (2 * count).
// ISSP source: [15] clear counter, [14] start window, [12:10] line, [5:0] tap. probe: {done, count[31:0]}.
module de10_top (input wire FPGA_CLK1_50, input wire [1:0] KEY, input wire [3:0] SW, output wire [7:0] LED);
  localparam NL = 8, NT = 64, NF = 8;
  wire clk = FPGA_CLK1_50; wire [15:0] src;
  reg [1:0] st = 0, cl = 0; reg [20:0] w = 0; reg en = 0, done = 0, st_d = 0;
  always @(posedge clk) begin
    st <= {st[0], src[14]}; cl <= {cl[0], src[15]}; st_d <= st[1];
    if (st[1] & ~st_d) begin w <= 0; en <= 1; done <= 0; end
    else if (en) begin w <= w + 1; if (w == 21'h0fffff) en <= 0; end
    else if (~en & ~done & (w == 21'h0fffff)) done <= 1;
  end
  wire [2:0] lsel = src[12:10]; wire [5:0] tsel = src[5:0];
  wire [NL-1:0] ring;
  genvar L, T;
  generate for (L = 0; L < NL; L = L + 1) begin : g
    wire en_l = en & (lsel == L);
    wire [NF+NT:0] c;
    wire tap_out;
    (* keep *) wire n0 = ~(en_l & tap_out);
    assign c[0] = n0;
    for (T = 0; T < NF + NT; T = T + 1) begin : d
      lcell u (.in(c[T]), .out(c[T+1]));
    end
    wire [NT-1:0] taps = c[NF+NT:NF+1];
    assign tap_out = taps[tsel];
    assign ring[L] = c[NF];
  end endgenerate
  wire rclk = ring[lsel];
  reg [31:0] cnt = 0;
  always @(posedge rclk or posedge cl[1]) if (cl[1]) cnt <= 0; else cnt <= cnt + 1;
  wire [71:0] probe = {39'd0, done, cnt};
  altsource_probe #(.sld_auto_instance_index("YES"), .sld_instance_index(0), .instance_id("DLY"),
    .probe_width(72), .source_width(16), .source_initial_value("0"), .enable_metastability("YES"))
    issp (.probe(probe), .source(src), .source_clk(clk), .source_ena(1'b1));
  assign LED = {done, en, 6'd0};
endmodule
