`timescale 1ps/1ps
module tb;
  reg clr = 1; reg [5:0] in = 0; reg go = 0; wire fire; wire [3:0] cause; integer s, ok = 0, n = 0, j, exp_; integer t [0:5];
  phys_cell #(.F(6), .THETA(3)) dut(.clr(clr), .in(in), .fire(fire), .cause(cause));
  genvar q;
  generate for (q = 0; q < 6; q = q + 1) begin : drv
    always @(posedge go) begin #(t[q]); in[q] = 1'b1; end
  end endgenerate
  initial begin
    for (s = 0; s < 500; s = s + 1) begin
      go = 0; clr = 1; in = 0; #1000; clr = 0;
      for (j = 0; j < 6; j = j + 1) t[j] = 1000 + ($urandom % 20000);
      begin : find integer used, k, bv, be; used = 0;
        for (k = 0; k < 3; k = k + 1) begin bv = 1 << 30; be = -1;
          for (j = 0; j < 6; j = j + 1) if (!used[j] && t[j] < bv) begin bv = t[j]; be = j; end
          used = used | (1 << be); exp_ = be; end
      end
      go = 1; #30000;
      n = n + 1; if (cause == exp_) ok = ok + 1; else $display("seed %0d exp %0d got %0d", s, exp_, cause);
    end
    $display("cause correct %0d / %0d", ok, n); $finish;
  end
endmodule
