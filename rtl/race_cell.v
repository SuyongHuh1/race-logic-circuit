// Race cell: FANIN input edges with programmable delays, theta-th arrival
// firing, priority-encoded cause latch, per-cell xorshift32 randomness.
// Cycle convention (see golden.py):
//   frame_rst high for one cycle before cycle 0 of a frame (steps xorshift,
//   clears edges); cyc counts 0,1,2,... inside the frame.
//   An edge that sees its source fire level at cycle s raises A at s + D,
//   D = n + (slice & mask). The cell fires combinationally when popcount(A)
//   reaches THETA. cause = THETA-th arrival ordered by (cycle, slot).
module race_cell #(
    parameter integer FANIN = 6,
    parameter integer THETA = 1,
    parameter [31:0]  SEED  = 32'h1,
    parameter [8*FANIN-1:0] DINIT = 0
)(
    input  wire                 clk,
    input  wire                 rst,        // global reset: load DINIT, SEED
    input  wire                 frame_rst,  // one cycle before frame cycle 0
    input  wire [9:0]           cyc,
    input  wire [4:0]           mask,
    input  wire [FANIN-1:0]     src_fire,   // fire LEVELS of the sources
    // delay write port (used by the learning path in P2)
    input  wire                 dwe,
    input  wire [2:0]           dsel,
    input  wire [7:0]           dval,
    output wire                 fire,
    output reg  [2:0]           cause,
    output reg  [9:0]           tfire,
    output reg                  fired,
    output wire [8*FANIN-1:0]   delays
`ifdef VERIF
   ,output wire [10*FANIN-1:0]  tarr        // per-edge arrival cycle (verification only)
`endif
);
    reg  [31:0] xs;
    reg  [7:0]  n    [0:FANIN-1];
    reg  [7:0]  cnt  [0:FANIN-1];
    reg  [FANIN-1:0] started, A, A_prev;

`ifdef VERIF
    reg [9:0] ta [0:FANIN-1];
    genvar gv;
    generate for (gv = 0; gv < FANIN; gv = gv + 1) begin : g_ta
        assign tarr[10*gv +: 10] = ta[gv];
    end endgenerate
`endif
    genvar gi;
    generate for (gi = 0; gi < FANIN; gi = gi + 1) begin : g_out
        assign delays[8*gi +: 8] = n[gi];
    end endgenerate

    // xorshift32 next state
    wire [31:0] x1 = xs ^ (xs << 13);
    wire [31:0] x2 = x1 ^ (x1 >> 17);
    wire [31:0] xs_next = x2 ^ (x2 << 5);

    // edges
    integer e;
    always @(posedge clk) begin
        if (rst) begin
            xs <= SEED;
            for (e = 0; e < FANIN; e = e + 1) n[e] <= DINIT[8*e +: 8];
            started <= 0; A <= 0;
        end else if (frame_rst) begin
            xs <= xs_next;
            started <= 0; A <= 0;
        end else begin
            for (e = 0; e < FANIN; e = e + 1) begin
                if (!started[e] && src_fire[e]) begin
                    started[e] <= 1'b1;
                    cnt[e] <= n[e] + ({3'b000, xs[5*e +: 5]} & {3'b000, mask}) - 8'd1;
                end else if (started[e] && !A[e]) begin
                    if (cnt[e] == 8'd1) begin
                        A[e] <= 1'b1;
`ifdef VERIF
                        ta[e] <= cyc + 10'd1;
`endif
                    end else cnt[e] <= cnt[e] - 8'd1;
                end
            end
        end
        if (!rst && dwe) n[dsel] <= dval;
    end

    // theta-th arrival
    function [3:0] popc; input [FANIN-1:0] v; integer i; begin
        popc = 0; for (i = 0; i < FANIN; i = i + 1) popc = popc + v[i]; end endfunction
    assign fire = (popc(A) >= THETA);

    // priority selection of the cause among arrivals of this cycle
    reg [2:0] sel; reg [3:0] need, seen; integer i;
    always @* begin
        need = THETA - popc(A_prev);
        seen = 0; sel = 0;
        for (i = 0; i < FANIN; i = i + 1)
            if (A[i] && !A_prev[i]) begin
                seen = seen + 1;
                if (seen == need) sel = i;
            end
    end

    always @(posedge clk) begin
        if (rst || frame_rst) begin
            A_prev <= 0; fired <= 0; cause <= 0; tfire <= 0;
        end else begin
            A_prev <= A;
            if (fire && !fired) begin
                fired <= 1'b1; tfire <= cyc; cause <= sel;
            end
        end
    end
endmodule
