`timescale 1ps/1fs
// Physical race cell (phase B). Inputs are rising edges coming out of physical delay lines.
// fire  = (number of inputs high) >= THETA   -- monotone, one 6-input LUT, rises once per frame.
// cause latch: input e's own rising edge clocks a 1-bit flop that records whether exactly THETA-1 OTHER inputs
// were already high, i.e. whether e is the THETA-th arrival. Near-ties can set several flops; lowest index wins.
module phys_cell #(parameter F = 6, parameter THETA = 2) (
    input  wire         clr,
    input  wire [F-1:0] in,
    output wire         fire,
    output reg  [3:0]   cause);
  function [4:0] popc; input [F-1:0] v; integer k; begin popc = 0; for (k = 0; k < F; k = k + 1) popc = popc + v[k]; end endfunction
  assign fire = (popc(in) >= THETA);
  wire [F-1:0] th;
  genvar e;
  generate for (e = 0; e < F; e = e + 1) begin : g
    wire [F-1:0] others = in & ~(1 << e);
    reg q;
    always @(posedge in[e] or posedge clr)
      if (clr) q <= 1'b0; else q <= (popc(others) == THETA - 1);
    assign th[e] = q;
  end endgenerate
  integer k;
  always @* begin cause = 4'd0; for (k = F - 1; k >= 0; k = k - 1) if (th[k]) cause = k; end
endmodule
