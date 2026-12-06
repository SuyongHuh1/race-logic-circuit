// R3: pair-vote score (on each class board) and judge (on the judge board).
// pair_score: score = number of output pairs whose "yes" rail fired strictly before its "no" rail.
module pair_score #(parameter P = 8, parameter TB = 12, parameter SB = 4) (
    input  wire [P*TB-1:0] ty, input wire [P*TB-1:0] tn, output reg [SB-1:0] score);
  integer i;
  always @* begin
    score = {SB{1'b0}};
    for (i = 0; i < P; i = i + 1) if (ty[i*TB +: TB] < tn[i*TB +: TB]) score = score + 1'b1;
  end
endmodule
// judge: argmax over NC scores, ties -> lowest class index (strict > when scanning upward).
module judge #(parameter NC = 10, parameter SB = 4) (
    input  wire [NC*SB-1:0] score, output reg [3:0] cls);
  integer k; reg [SB-1:0] best;
  always @* begin
    best = score[SB-1:0]; cls = 4'd0;
    for (k = 1; k < NC; k = k + 1) if (score[k*SB +: SB] > best) begin best = score[k*SB +: SB]; cls = k; end
  end
endmodule
