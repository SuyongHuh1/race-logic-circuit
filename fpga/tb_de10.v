`timescale 1ns/1ps
module tb_de10; reg clk=0; reg [1:0] KEY=2'b11; reg [3:0] SW=0; wire [7:0] LED; integer n=0;
de10_top d(.FPGA_CLK1_50(clk), .KEY(KEY), .SW(SW), .LED(LED));
always #10 clk=~clk;
always @(posedge clk) begin n=n+1;
  if (d.done) begin #1; SW=0; #1 $display("cycles=%0d status=%b",n,LED); SW=1; #1 $display("ep=%0d",LED); SW=2; #1 $display("xor=%0d",LED); SW=3; #1 $display("sum=%0d",LED); $finish; end
  if (n>3000000) begin $display("timeout"); $finish; end end
endmodule
