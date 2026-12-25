// Back end of a layer: the pointwise convolution. 8 inputs x 16 outputs x 2 pixels = 256 products per clock in 128 DSP slices.
//
// The front end delivers pairs of pixels, one word per group of eight inputs, into a ring of 64 words. Every pair is read once per group of sixteen
// outputs. The sixteen chains of eight slices work like a systolic column: slice i needs its input and its weight i clocks after slice 0. No register
// delays them; the memories are read i clocks later instead, so only addresses travel.
//
// Results leave as two words per group of outputs (pool = 0), or the sums keep growing over the whole map and end as one number per class (pool = 1).
module cam_back #(parameter WA = 11) (
    input  wire          clk, rst, go,
    // the layer
    input  wire          pool, w4, half,
    input  wire [4:0]    gi,                      // groups of eight inputs, minus one
    input  wire [3:0]    gn,                      // groups of sixteen outputs, minus one
    input  wire [15:0]   pairs, offset,           // pairs of pixels; number of the first class
    input  wire [WA-1:0] wb, ws,                  // first row of the weights, rows per group of outputs
    input  wire [8:0]    cb,                      // first row of the constants
    // table load
    input  wire [63:0]   ld,
    input  wire          ldw, ldc,
    input  wire [10:0]   ldr,
    input  wire [3:0]    ldb,
    // from the front end
    input  wire          xwe, xlast,
    input  wire [5:0]    xwa,
    input  wire [127:0]  xwd,
    output reg           free,
    // results, one word per clock
    output reg           owe, olast,
    output reg  [127:0]  od,
    // sums of the classes, two per word
    output reg           evalid,
    output reg  [63:0]   edata,
    input  wire          eready,
    output reg           edone,
    output reg  [15:0]   best
);
    // ------------------------------------------------------------------ loops: pair, group of outputs, group of inputs
    reg          act, head;                       // head: this is the first pair of the layer
    reg [6:0]    ready;                           // pairs in the ring
    reg [15:0]   left;
    reg [3:0]    o;
    reg [4:0]    g;
    reg [5:0]    rb;                              // first word of the pair
    reg [WA-1:0] wr;
    wire         one  = gi == 0;                  // a single group: every second clock rests, because a result takes two clocks to leave
    wire         endg = one ? g[0] : g == gi;
    wire         endo = endg && o == gn;
    wire         more = ready > 7'd1;
    wire         in   = xwe && xlast;
    always @(posedge clk) begin
        free <= 1'b0;
        if (act) begin
            g <= endg ? 5'd0 : g + 5'd1;
            if (endg) begin
                o  <= endo ? 4'd0 : o + 4'd1;
                wr <= endo ? wb : wr + ws;
            end
            if (endo) begin
                free <= 1'b1;
                rb   <= rb + gi + 6'd1;
                left <= left - 16'd1;
                head <= 1'b0;
                act  <= more;
            end
        end else act <= ready != 0;
        ready <= ready + {6'd0, in} - {6'd0, act && endo};
        if (go) begin
            act <= 1'b0;   head <= 1'b1;   ready <= 7'd0;   left <= pairs;
            o   <= 4'd0;   g    <= 5'd0;   rb    <= 6'd0;   wr   <= wb;
        end
        if (rst) begin
            act   <= 1'b0;
            ready <= 7'd0;
        end
    end

    // ------------------------------------------------------------------ addresses, one clock later for every slice
    reg [WA-1:0] aw [0:7];
    reg [7:0]    sel;
    reg [5:0]    ax [0:7];
    wire         last_pair = left == 16'd1;
    // valid result, first group, last group, last group of outputs, last of the layer
    reg [4:0]    c [1:16];
    integer j;
    always @(posedge clk) begin
        aw[0]  <= wr + (w4 ? {1'b0, g[4:1]} : g);
        sel[0] <= g[0];
        ax[0]  <= rb + g;
        for (j = 1; j < 8; j = j + 1) begin
            aw[j]  <= aw[j-1];
            sel[j] <= sel[j-1];
            ax[j]  <= ax[j-1];
        end
        c[1] <= {act && !(one && g[0]), g == 0 && (!pool || head), g == gi && (!pool || last_pair), o == gn, last_pair};
        for (j = 2; j <= 16; j = j + 1) c[j] <= c[j-1];
        if (rst) for (j = 1; j <= 16; j = j + 1) c[j][4] <= 1'b0;
    end

    // ------------------------------------------------------------------ inputs: eight lanes of 64 x 16 bits
    wire [127:0] x;                               // lane i: pixel 0 in bits 7:0, pixel 1 in bits 15:8
    genvar i, k, m;
    generate
        for (i = 0; i < 8; i = i + 1) begin : lane
            reg [15:0] ring [0:63];
            reg [15:0] r1, r2;
            always @(posedge clk) begin
                if (xwe) ring[xwa] <= {xwd[64 + 8*i +: 8], xwd[8*i +: 8]};
                r1 <= ring[ax[i]];
                r2 <= r1;
            end
            assign x[16*i +: 16] = r2;
        end
    endgenerate

    // ------------------------------------------------------------------ weights: eight bits, or one of two halves
    wire [1023:0]   wq;
    wire [8*WA-1:0] ra = {aw[7], aw[6], aw[5], aw[4], aw[3], aw[2], aw[1], aw[0]};
    cam_weights #(WA) u_weights (.clk(clk), .we(ldw), .wa(ldr[WA-1:0]), .beat(ldb), .wd(ld), .ra(ra), .q(wq));
    reg  [1023:0] w;
    reg  [7:0]    sel1;
    always @(posedge clk) sel1 <= sel;
    generate
        for (i = 0; i < 8; i = i + 1) begin : expand
            for (k = 0; k < 16; k = k + 1) begin : out
                wire [7:0] b = wq[(16*i + k)*8 +: 8];
                wire [3:0] h = sel1[i] ? b[7:4] : b[3:0];
                always @(posedge clk) w[(16*i + k)*8 +: 8] <= w4 ? {{4{h[3]}}, h} : b;
            end
        end
    endgenerate

    // ------------------------------------------------------------------ sixteen chains, two sums each
    wire [16*32-1:0] a0, a1;
    generate
        for (k = 0; k < 16; k = k + 1) begin : chain
            wire [63:0] wk, x0, x1;
            for (i = 0; i < 8; i = i + 1) begin : pick
                assign wk[8*i +: 8] = w[(16*i + k)*8 +: 8];
                assign x0[8*i +: 8] = x[16*i +: 8];
                assign x1[8*i +: 8] = x[16*i + 8 +: 8];
            end
            wire signed [18:0] s0, s1;
            cam_chain #(8) u_sum (.clk(clk), .w(wk), .x0(x0), .x1(x1), .s0(s0), .s1(s1));
            (* keep *) reg load, add;             // a copy for every chain, close to its adders
            reg signed [31:0] t0, t1;
            always @(posedge clk) begin
                load <= c[14][3];
                add  <= c[14][4];
                if (add) begin
                    t0 <= s0 + (load ? 32'sd0 : t0);
                    t1 <= s1 + (load ? 32'sd0 : t1);
                end
            end
            assign a0[32*k +: 32] = t0;
            assign a1[32*k +: 32] = t1;
        end
    endgenerate

    // ------------------------------------------------------------------ constants: one row per eight outputs, in order
    reg  [8:0]   ca;
    reg  [3:0]   eo;
    wire [383:0] q;
    wire         res  = c[15][4] && c[15][2] && !pool;                        // the sums of a group are complete one clock later
    wire         res2 = c[16][4] && c[16][2] && !pool && !(half && c[16][1]);
    wire         endc = (res && half && c[15][1]) || (res2 && c[16][1]);
    cam_table #(9, 6) u_constants (.clk(clk), .we(ldc), .wa(ldr[8:0]), .beat(ldb), .wd(ld), .ra(ca), .q(q));
    always @(posedge clk) begin
        if (pool) ca <= cb + {8'd0, eo[3] || (eo[2:0] == 3'd7 && es > 3'd2)};          // one class early, the memory is far away
        else if (res || res2) ca <= endc ? cb : ca + 9'd1;
        if (go) ca <= cb;
    end

    // ------------------------------------------------------------------ sixteen lanes: outputs 0 to 7, then 8 to 15, two pixels each
    reg          r16, r17, last;
    reg  [16*25-1:0] later;                       // the second half waits here for one clock
    wire [127:0] y;
    generate
        for (k = 0; k < 8; k = k + 1) begin : lane_out
            for (m = 0; m < 2; m = m + 1) begin : pixel
                wire [511:0] a = m ? a1 : a0;
                always @(posedge clk) later[25*(8*m + k) +: 25] <= a[32*(k + 8) +: 25];
                cam_lane u_lane (.clk(clk), .a(r16 ? a[32*k +: 25] : later[25*(8*m + k) +: 25]), .b(q[48*k +: 25]), .m(q[48*k + 25 +: 17]), .s(q[48*k + 42 +: 4]),
                                 .y(y[64*m + 8*k +: 8]));
            end
        end
    endgenerate
    reg [7:0] va, vb, la, lb;                     // first and second word of a result, last word of the layer
    always @(posedge clk) begin
        r16 <= res;
        r17 <= res2;
        va  <= {va[6:0], r16};
        vb  <= {vb[6:0], r17};
        la  <= {la[6:0], c[16][0] && c[16][1] && half};
        lb  <= {lb[6:0], last};
        last <= c[16][0] && c[16][1];
        owe   <= va[6] || vb[6];
        olast <= (va[6] && la[6]) || (vb[6] && lb[6]);
        od    <= y;
        if (rst) begin
            {r16, r17, owe, olast} <= 4'd0;
            va <= 8'd0;
            vb <= 8'd0;
        end
    end

    // ------------------------------------------------------------------ classes: sum of both pixels plus offset, one class per five clocks
    reg         ew, fresh;
    reg  [2:0]  es;
    reg  signed [31:0] e0, e1, eb, ev, top;
    reg  [63:0] eh;                               // offsets of two classes: a stop on the way from the memory
    wire        fin = c[16][4] && c[16][2] && pool;
    always @(posedge clk) begin
        edone <= 1'b0;
        if (evalid && eready) evalid <= 1'b0;
        if (ew) begin
            es <= es + 3'd1;
            case (es)
                3'd0: begin
                    e0 <= a0[32*eo +: 32];
                    e1 <= a1[32*eo +: 32];
                end
                3'd1: begin
                    ev <= e0 + e1;
                    eh <= {q[48*{eo[2:1], 1'b1} +: 32], q[48*{eo[2:1], 1'b0} +: 32]};
                end
                3'd2: eb <= eo[0] ? eh[63:32] : eh[31:0];
                3'd3: ev <= ev + eb;
                default:
                    if (evalid && !eready) es <= es;          // the stream is blocked
                    else begin
                        if (fresh || ev > top) begin
                            top  <= ev;
                            best <= offset + eo;
                        end
                        fresh <= 1'b0;
                        edata <= {ev, edata[63:32]};
                        if (eo[0]) evalid <= 1'b1;
                        es <= 3'd0;
                        eo <= eo + 4'd1;
                        if (eo == 4'd15) begin
                            ew    <= 1'b0;
                            edone <= 1'b1;
                        end
                    end
            endcase
        end
        if (fin) ew <= 1'b1;
        if (go) begin
            eo <= 4'd0;
            es <= 3'd0;
            if (offset == 0) fresh <= 1'b1;       // the search for the largest sum starts with class 0 and continues over the layers
        end
        if (rst) begin
            ew     <= 1'b0;
            evalid <= 1'b0;
            best   <= 16'd0;
        end
    end
endmodule
