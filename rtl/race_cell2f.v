// race_cell2 + fault injection (dead / stuck edges) and warm restart (keep). Fault-free and keep=0: identical to race_cell2.
// Race cell with the learning path (P2). Fan-in up to 12 (slots 6..11 draw jitter from xs2).
// Forward: identical to race_cell.v (bit-exact with golden.py).
// Backward (after the forward phase of a training frame):
//   acc (10-bit signed) accumulates dec_tok (output cells, decision cycle)
//   and tok_in (sum of tokens from children that latched this cell).
//   In this cell's layer step (bstep): gc = sat7(acc); latched slot delay
//   n[cause] <- clip(n[cause] - gc, 2, 200); tok_out = gc for one cycle.
module race_cell2f #(
    parameter integer FANIN = 6,
    parameter integer THETA = 1,
    parameter [31:0]  SEED  = 32'h1,
    parameter [31:0]  SEED2 = 32'h1,
    parameter [8*FANIN-1:0] DINIT = 0,
    parameter [8*FANIN-1:0] SVAL  = 0   // stuck values of the stuck-edge fault set
)(
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 keep,   // warm restart: rst keeps the learned delays
    input  wire                 dead,   // fault: stuck-late cell (fires at cyc 1023, no update, no token)
    input  wire [FANIN-1:0]     stk,    // fault: stuck edge (uses SVAL, no update; token still passes)
    input  wire                 frame_rst,
    input  wire [11:0]          cyc,
    input  wire [4:0]           mask,
    input  wire [FANIN-1:0]     src_fire,
    input  wire                 dstep,
    input  wire signed [1:0]    dec_tok,
    input  wire                 bstep,
    input  wire signed [9:0]    tok_in,
    output wire                 fire,
    output reg  [3:0]           cause,
    output reg  [11:0]          tfire,
    output reg                  fired,
    output wire signed [3:0]    tok_out,
    output wire [8*FANIN-1:0]   delays,
    // scan readout (after training): n[0] <= sin, n[e] <= n[e-1], sout = n[FANIN-1]
    input  wire                 sh,
    input  wire [7:0]           sin,
    output wire [7:0]           sout
`ifdef VERIF
   ,output wire [12*FANIN-1:0]  tarr
`endif
);
    reg  [31:0] xs, xs2;
    reg  [7:0]  n    [0:FANIN-1];
    reg  [7:0]  cnt  [0:FANIN-1];
    reg  [FANIN-1:0] started, A, A_prev;
    reg  signed [9:0] acc;

`ifdef VERIF
    reg [11:0] ta [0:FANIN-1];
    genvar gv;
    generate for (gv = 0; gv < FANIN; gv = gv + 1) begin : g_ta
        assign tarr[12*gv +: 12] = ta[gv];
    end endgenerate
`endif
    assign sout = n[FANIN-1];
    genvar gi;
    generate for (gi = 0; gi < FANIN; gi = gi + 1) begin : g_out
        assign delays[8*gi +: 8] = n[gi];
    end endgenerate

    wire [31:0] x1 = xs ^ (xs << 13);
    wire [31:0] x2 = x1 ^ (x1 >> 17);
    wire [31:0] xs_next = x2 ^ (x2 << 5);
    wire [31:0] y1 = xs2 ^ (xs2 << 13);
    wire [31:0] y2 = y1 ^ (y1 >> 17);
    wire [31:0] xs2_next = y2 ^ (y2 << 5);
    // per-slot 5-bit random: slots 0..5 from xs, 6..11 from xs2
    wire [4:0] rs [0:FANIN-1];
    genvar gr;
    generate for (gr = 0; gr < FANIN; gr = gr + 1) begin : g_rs
        if (gr < 6) begin : lo assign rs[gr] = xs[5*gr +: 5]; end
        else begin : hi assign rs[gr] = xs2[5*(gr-6) +: 5]; end
    end endgenerate

    // saturated token and clipped delay update
    wire signed [3:0] gc = (acc > 10'sd7) ? 4'sd7 : (acc < -10'sd7) ? -4'sd7 : acc[3:0];
    assign tok_out = (bstep && !dead) ? gc : 4'sd0;
    wire signed [10:0] nnew = $signed({3'b000, n[cause]}) - gc;
    wire [7:0] nclip = (nnew < 11'sd2) ? 8'd2 : (nnew > 11'sd200) ? 8'd200 : nnew[7:0];

    integer e;
    always @(posedge clk) begin
        if (rst) begin
            xs <= SEED; xs2 <= SEED2;
            if (!keep) for (e = 0; e < FANIN; e = e + 1) n[e] <= DINIT[8*e +: 8];
            started <= 0; A <= 0;
        end else if (sh) begin
            n[0] <= sin;
            for (e = 1; e < FANIN; e = e + 1) n[e] <= n[e-1];
        end else if (frame_rst) begin
            xs <= xs_next; xs2 <= xs2_next;
            started <= 0; A <= 0;
        end else begin
            for (e = 0; e < FANIN; e = e + 1) begin
                if (!started[e] && src_fire[e]) begin
                    started[e] <= 1'b1;
                    cnt[e] <= (stk[e] ? SVAL[8*e +: 8] : n[e]) + ({3'b000, rs[e]} & {3'b000, mask}) - 8'd1;
                end else if (started[e] && !A[e]) begin
                    if (cnt[e] == 8'd1) begin
                        A[e] <= 1'b1;
`ifdef VERIF
                        ta[e] <= cyc + 12'd1;
`endif
                    end else cnt[e] <= cnt[e] - 8'd1;
                end
            end
            if (bstep && gc != 4'sd0 && !dead && !stk[cause]) n[cause] <= nclip;
        end
    end

    function [3:0] popc; input [FANIN-1:0] v; integer i; begin
        popc = 0; for (i = 0; i < FANIN; i = i + 1) popc = popc + v[i]; end endfunction
    assign fire = dead ? (cyc >= 12'd1023) : (popc(A) >= THETA);

    reg [3:0] sel; reg [3:0] need, seen; integer i;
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
            A_prev <= 0; fired <= 0; cause <= 0; tfire <= 0; acc <= 0;
        end else begin
            A_prev <= A;
            if (fire && !fired) begin
                fired <= 1'b1; tfire <= cyc; cause <= sel;
            end
            acc <= acc + tok_in + (dstep ? {{8{dec_tok[1]}}, dec_tok} : 10'sd0);
        end
    end
endmodule
