`timescale 1ps/1fs
module tb;
  reg clk = 0; always #10000 clk = ~clk;
  reg start = 0; reg [8:0] rsel = 0; reg wr = 0; reg [5:0] wd = 0; wire done; wire [12:0] ep; wire [7:0] hits; wire [5:0] d_o; wire [31:0] cyc;
  phys_top dut (.clk(clk), .start(start), .frz(`FRZ), .noinit(`NOINIT), .wr(wr), .wdata(wd), .seed_in(`SEED), .rsel(rsel), .done(done), .ep_o(ep), .hits_o(hits), .d_o(d_o), .cyc(cyc), .allfire(), .h0(), .ntok(), .nev(), .nfs(), .nfm());
  integer k;
  initial begin
    @(posedge clk); start = 1; @(posedge clk); @(posedge clk); start = 0;
    wait (done); #1000;
    $display("EP %0d HITS %0d CYC %0d", ep, hits, cyc);
    for (k = 0; k < `NE; k = k + 1) begin rsel = k; #100; $display("D %0d %0d", k, d_o); end
    $finish;
  end
endmodule
