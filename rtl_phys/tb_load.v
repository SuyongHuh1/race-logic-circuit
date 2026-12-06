`timescale 1ps/1fs
module tb;
  reg clk = 0; always #10000 clk = ~clk;
  reg start = 0, wr = 0; reg [5:0] wd = 0; reg [8:0] rsel = 0; wire done; wire [12:0] ep; wire [7:0] hits, h0; wire [5:0] d_o; wire [31:0] cyc;
  phys_top dut (.clk(clk), .start(start), .frz(1'b1), .noinit(1'b1), .wr(wr), .wdata(wd), .seed_in(0), .rsel(rsel), .done(done), .ep_o(ep), .hits_o(hits), .d_o(d_o), .cyc(cyc), .allfire(), .h0(h0), .ntok());
  reg [5:0] D [0:511]; integer k;
  initial begin
    $readmemh(`DFILE, D);
    for (k = 0; k < `NE; k = k + 1) begin @(negedge clk); rsel = k; wd = D[k]; wr = 1; @(negedge clk); wr = 0; end
    @(negedge clk); start = 1; @(negedge clk); start = 0;
    wait (dut.s == 6 && dut.ev); wait (dut.s == 8); @(posedge clk); @(posedge clk);
    wait (dut.s == 1 || done); #1000;
    $display("H0 %0d ALLF %0d D0 %0d", h0, dut.allfire, dut.d[0]); $finish;
  end
endmodule
