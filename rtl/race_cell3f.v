// v3 fault build (race_cell3f): + keep (warm restart), dead (all inputs +1023: output fire delayed 1023 cycles, learning/tokens unchanged = fasthw_q15 xl), stk (stuck edge: SVAL timing, no update).
// v3: race_cell2 + parameters GMAX (update clip), NMAX (delay upper bound), SHARED (one 5-bit jitter slice for all slots).
// Race cell with the learning path (P2). Fan-in up to 12 (slots 6..11 draw jitter from xs2).
// Forward: identical to race_cell.v (bit-exact with golden.py).
// Backward (after the forward phase of a training frame):
//   acc (10-bit signed) accumulates dec_tok (output cells, decision cycle)
//   and tok_in (sum of tokens from children that latched this cell).
//   In this cell's layer step (bstep): gc = sat7(acc); latched slot delay
//   n[cause] <- clip(n[cause] - gc, 2, 200); tok_out = gc for one cycle.
module race_cell3f #(
    parameter integer GMAX = 7,
    parameter integer NMAX = 200,
    parameter integer SHARED = 0,
    parameter integer NMIN = 2,      // v1.5: lower delay clip (1 in 2-tick units)
    parameter integer NW = 8,        // v1.5: delay register width
    parameter integer CW = 8,        // v1.5: countdown width (must hold NMAX + max jitter)
    parameter integer AW = 10,       // v1.5: token accumulator width (saturating when < 10)
    parameter integer FANIN = 6,
    parameter integer THETA = 1,
    parameter [31:0]  SEED  = 32'h1,
    parameter [31:0]  SEED2 = 32'h1,
    parameter [8*FANIN-1:0] DINIT = 0,
    parameter [8*FANIN-1:0] SVAL  = 0
)(
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 keep,
    input  wire                 dead,
    input  wire [FANIN-1:0]     stk,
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
    reg  [NW-1:0] n  [0:FANIN-1];
    reg  [CW-1:0] cnt [0:FANIN-1];
    reg  [FANIN-1:0] started, A, A_prev;
    reg  signed [AW-1:0] acc;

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
        if (SHARED != 0) begin : sh assign rs[gr] = xs[4:0]; end
        else if (gr < 6) begin : lo assign rs[gr] = xs[5*gr +: 5]; end
        else begin : hi assign rs[gr] = xs2[5*(gr-6) +: 5]; end
    end endgenerate

    // saturated token and clipped delay update
    wire signed [3:0] gc = (acc > GMAX) ? GMAX : (acc < -GMAX) ? -GMAX : acc;
    assign tok_out = bstep ? gc : 4'sd0;
    wire signed [10:0] nnew = $signed({1'b0, n[cause]}) - gc;
    wire [NW-1:0] nclip = (nnew < NMIN) ? NMIN : (nnew > NMAX) ? NMAX : nnew[NW-1:0];

    integer e;
    always @(posedge clk) begin
        if (rst) begin
            xs <= SEED; xs2 <= SEED2;
            if (!keep) for (e = 0; e < FANIN; e = e + 1) n[e] <= DINIT[8*e +: NW];
            started <= 0; A <= 0;
        end else if (sh) begin
            n[0] <= sin[NW-1:0];
            for (e = 1; e < FANIN; e = e + 1) n[e] <= n[e-1];
        end else if (frame_rst) begin
            xs <= xs_next; xs2 <= xs2_next;
            started <= 0; A <= 0;
        end else begin
            for (e = 0; e < FANIN; e = e + 1) begin
                if (!started[e] && src_fire[e]) begin
                    started[e] <= 1'b1;
                    if ((stk[e] ? SVAL[8*e +: NW] : n[e]) + (rs[e] & mask) == 1) begin   // total delay 1 (NMIN=1, zero jitter): arrive next cycle
                        A[e] <= 1'b1;
`ifdef VERIF
                        ta[e] <= cyc + 12'd1;
`endif
                    end else cnt[e] <= (stk[e] ? SVAL[8*e +: NW] : n[e]) + (rs[e] & mask) - 1'b1;
                end else if (started[e] && !A[e]) begin
                    if (cnt[e] == 1) begin
                        A[e] <= 1'b1;
`ifdef VERIF
                        ta[e] <= cyc + 12'd1;
`endif
                    end else cnt[e] <= cnt[e] - 1'b1;
                end
            end
            if (bstep && gc != 4'sd0 && !stk[cause]) n[cause] <= nclip;
        end
    end

    function [3:0] popc; input [FANIN-1:0] v; integer i; begin
        popc = 0; for (i = 0; i < FANIN; i = i + 1) popc = popc + v[i]; end endfunction
    wire fire0 = (popc(A) >= THETA);
    assign fire = dead ? (fired && (cyc >= tfire + 12'd1023)) : fire0;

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

    wire signed [11:0] asum = $signed(acc) + $signed(tok_in) + (dstep ? $signed({{10{dec_tok[1]}}, dec_tok}) : 12'sd0);
    localparam integer AHI = (1 << (AW - 1)) - 1, ALO = -(1 << (AW - 1));
    wire signed [AW-1:0] asat = (asum > AHI) ? AHI : (asum < ALO) ? ALO : asum[AW-1:0];
    always @(posedge clk) begin
        if (rst || frame_rst) begin
            A_prev <= 0; fired <= 0; cause <= 0; tfire <= 0; acc <= 0;
        end else begin
            A_prev <= A;
            if (fire0 && !fired) begin
                fired <= 1'b1; tfire <= cyc; cause <= sel;
            end
            acc <= (AW >= 10) ? acc + tok_in + (dstep ? {{8{dec_tok[1]}}, dec_tok} : 10'sd0) : asat;
        end
    end
endmodule
