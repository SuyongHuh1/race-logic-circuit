// B1-H: on-chip heater = NR gated ring oscillators (4 LCELLs each: NAND-enable + 3 buffers), and a reference
// ring oscillator (NAND + 63 LCELL buffers) whose frequency is counted over 2^20 clk cycles as a delay proxy.
module heater #(parameter NR = 1000) (input wire en, output wire hx);
  // each ring toggles its own flip-flop; the XOR of all flip-flops reaches the probe so synthesis cannot prune the rings (phh1 lost them: +76 ALM only)
  genvar r, k;
  wire [NR-1:0] tq;
  generate for (r = 0; r < NR; r = r + 1) begin : ro
    wire [3:0] c /* synthesis keep */;
    lcell u0 (.in(~(c[3] & en)), .out(c[0]));
    for (k = 1; k < 4; k = k + 1) begin : s lcell u (.in(c[k-1]), .out(c[k])); end
    reg q = 1'b0;
    always @(posedge c[3]) q <= ~q;
    assign tq[r] = q;
  end endgenerate
  assign hx = ^tq;
endmodule
module refosc (input wire clk, input wire start, output reg [31:0] count, output reg busy);
  wire [63:0] c;
  reg run = 1'b0;
  lcell u0 (.in(~(c[63] & run)), .out(c[0]));
  genvar k; generate for (k = 1; k < 64; k = k + 1) begin : s lcell u (.in(c[k-1]), .out(c[k])); end endgenerate
  reg [20:0] t = 0; reg gate = 1'b0, clrq = 1'b0;
  always @(posedge clk) begin
    if (start) begin run <= 1'b1; clrq <= 1'b1; gate <= 1'b0; t <= 0; busy <= 1'b1; end
    else if (busy) begin
      t <= t + 1'b1;
      if (t == 21'd16) begin clrq <= 1'b0; gate <= 1'b1; end            // clear the ring-domain counter, then open the window
      if (t == 21'd16 + 21'd1048576) gate <= 1'b0;                     // 2^20 clk cycles = 20.97 ms
      if (t == 21'd16 + 21'd1048576 + 21'd64) begin count <= cnt_s; busy <= 1'b0; run <= 1'b0; end
    end
  end
  // ring-clock domain counter (gate and clear synchronised into the ring domain)
  reg [1:0] gs = 0, cs = 0; reg [31:0] cnt = 0;
  always @(posedge c[63]) begin gs <= {gs[0], gate}; cs <= {cs[0], clrq}; if (cs[1]) cnt <= 0; else if (gs[1]) cnt <= cnt + 1'b1; end
  wire [31:0] cnt_s = cnt;   // stable: the window closed >= 64 clk cycles earlier
endmodule
