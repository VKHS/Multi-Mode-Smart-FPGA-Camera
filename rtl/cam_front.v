// Front end of a layer: reads the input map, forms the windows, computes the depthwise convolution and stores its results for the back end.
//
// There is no line buffer. The map is on the chip, so the three rows of a window are read one after the other, and one clock handles one kernel row of
// two neighbouring windows: 8 channels x 3 columns x 2 pixels = 48 products in 24 DSP slices. The window moves by one pair of pixels per step. What the
// next step needs again, three pixels of every group and row, waits in a small memory of look-up tables.
//
//     stride 1: step n reads pair n and completes the windows of pair n - 1        one result per step, one step more than pairs in a row
//     stride 2: step n reads pair n; the odd steps complete a pair of windows      one result per two steps
//     no depthwise step: the pairs go to the back end as they are                  one result per step, one clock per group
module cam_front #(parameter FA = 13) (
    input  wire          clk, rst, go,
    // the layer
    input  wire          dw, s2, bcast, odd, dwonly,
    input  wire [4:0]    gi,                     // groups of eight channels, minus one
    input  wire [7:0]    steps, ho,              // steps per row and output rows, minus one
    input  wire [7:0]    wp, hi,                 // pairs per input row, input rows
    input  wire [FA-1:0] inb, stride,            // address of the map, words per row
    input  wire [9:0]    dwb,                    // first rows of the weights and of the constants
    input  wire [8:0]    dpb,
    // feature memory: address, data one clock later
    output reg  [FA-1:0] ra,
    input  wire [127:0]  fq,
    // table load
    input  wire [63:0]   ld,
    input  wire          ldw, ldp,
    input  wire [9:0]    ldr,
    input  wire [3:0]    ldb,
    // results: one word per group, two pixels x eight channels
    input  wire          free,                   // the back end has read a pair for the last time
    output reg           xwe, xlast,
    output reg  [5:0]    xwa,
    output reg  [127:0]  xwd
);
    // ------------------------------------------------------------------ loops: row, step, group, kernel row
    reg          run, top, below;
    reg [7:0]    y, st;
    reg [8:0]    yc;                              // input row under the centre of the window
    reg [4:0]    g;
    reg [1:0]    r;
    reg [FA-1:0] b0, b1, b2, xo;                  // addresses of the three rows, offset of the pair
    reg [9:0]    wn;
    reg [6:0]    used, limit;                     // groups in the memory between the two ends
    wire [1:0]   r0    = dw ? 2'd0 : 2'd1;
    wire         start = g == 0 && r == r0;
    wire         make  = !dw || (s2 ? st[0] : st != 0);
    wire         iss   = run && (!start || !make || dwonly || used <= limit);
    wire         endr  = !dw || r == 2;
    wire         endg  = endr && g == gi;
    wire         ends  = endg && st == steps;
    wire [FA-1:0] gstep = bcast ? {{(FA-1){1'b0}}, 1'b1} : {{(FA-5){1'b0}}, gi} + 1'b1;
    wire [6:0]   n     = {2'b0, gi} + 7'd1;
    wire         take  = iss && start && make && !dwonly;
    always @(posedge clk) begin
        if (iss) begin
            r <= endr ? r0 : r + 2'd1;
            if (endr) g <= endg ? 5'd0 : g + 5'd1;
            wn <= endg ? dwb : wn + 10'd1;
            if (endg) begin
                st <= ends ? 8'd0 : st + 8'd1;
                xo <= ends ? {FA{1'b0}} : xo + gstep;
            end
            if (ends) begin
                y     <= y + 8'd1;
                yc    <= yc + (dw && s2 ? 9'd2 : 9'd1);
                top   <= 1'b0;
                below <= yc + (dw && s2 ? 9'd3 : 9'd2) >= {1'b0, hi};
                b0    <= dw && s2 ? b2 : b1;
                b1    <= dw && s2 ? b2 + stride : b2;
                b2    <= b2 + (dw && s2 ? {stride[FA-2:0], 1'b0} : stride);
                if (y == ho) run <= 1'b0;
            end
        end
        used <= used + (take ? n : 7'd0) - (free ? n : 7'd0);
        if (go) begin
            run <= 1'b1;   y <= 8'd0;   st <= 8'd0;   g <= 5'd0;   r <= r0;   yc <= 9'd0;
            top <= 1'b1;   below <= hi <= 8'd1;
            b0  <= inb;    b1 <= inb;   b2 <= inb + stride;   xo <= {FA{1'b0}};
            wn  <= dwb;    used <= 7'd0;   limit <= 7'd64 - n;
        end
        if (rst) run <= 1'b0;
    end

    // ------------------------------------------------------------------ clocks 1 to 4: address, word, masks
    // valid, makes a result, first and last kernel row, last group, second step, group, kernel row
    reg  [13:0] c1, c2, c3, c4;
    reg         z1, z2, z3, o1, o2, o3;           // outside the map; second pixel outside the map
    reg  [9:0]  w1, w2, w3, w4;
    reg  [FA-1:0] sa, so;
    reg  [127:0]  fw;
    always @(posedge clk) begin
        c1 <= {iss && !rst, make, r == 0, endr, g == gi, st == 1, g, r, 1'b0};
        z1 <= dw && ((r == 0 && top) || (r == 2 && below) || st >= wp);
        o1 <= odd && st + 8'd1 == wp;
        w1 <= wn;
        sa <= r == 0 ? b0 : r == 1 ? b1 : b2;
        so <= xo + (bcast ? 5'd0 : g);
        c2 <= c1;   z2 <= z1;   o2 <= o1;   w2 <= w1;
        ra <= sa + so;
        c3 <= c2;   z3 <= z2;   o3 <= o2;   w3 <= w2;
        c4 <= c3;                           w4 <= w3;
        fw <= {z3 || o3 ? 64'd0 : fq[127:64], z3 ? 64'd0 : fq[63:0]};
    end

    // ------------------------------------------------------------------ the pixels that the next step needs again
    (* ram_style = "distributed" *) reg [191:0] past [0:127];
    reg [191:0] h;                                // the pair before (two pixels), and the second pixel of the one before that
    reg         keep;                             // c4 is valid, and the layer has a depthwise step
    always @(posedge clk) begin
        h    <= past[c3[7:1]];
        keep <= c3[13] && dw;
        if (keep) past[c4[7:1]] <= {h[127:64], fw};
    end
    wire [63:0] far = c4[8] ? 64'd0 : h[191:128];

    // ------------------------------------------------------------------ clock 5: two windows, one kernel row; columns 1 and 2 enter the chain later
    wire [191:0] wq;
    cam_table #(10, 3) u_weights (.clk(clk), .we(ldw), .wa(ldr), .beat(ldb), .wd(ld), .ra(w4), .q(wq));
    reg [191:0] p0, p1;
    reg [127:0] d0, d1, dk;
    reg [63:0]  e0, e1, ek;
    always @(posedge clk) begin
        p0 <= {h[127:64], h[63:0], far};
        p1 <= s2 ? {fw[127:64], fw[63:0], h[127:64]} : {fw[63:0], h[127:64], h[63:0]};
        d0 <= p0[191:64];   d1 <= p1[191:64];   dk <= wq[191:64];
        e0 <= d0[127:64];   e1 <= d1[127:64];   ek <= dk[127:64];
    end

    // ------------------------------------------------------------------ clocks 6 to 13: sums of nine products for eight channels
    reg  [3:0]  v [5:12];                         // result, first row, last row, last group
    reg  [4:0]  q [5:11];
    reg  [8:0]  pa;
    integer j;
    always @(posedge clk) begin
        v[5] <= {c4[13] && c4[12] && dw, c4[11:9]};
        q[5] <= c4[7:3];
        for (j = 6; j <= 12; j = j + 1) v[j] <= v[j-1];
        for (j = 6; j <= 11; j = j + 1) q[j] <= q[j-1];
        if (v[11][3] && v[11][1]) pa <= dpb + q[11];
    end
    wire [383:0] k;
    cam_table #(9, 6) u_constants (.clk(clk), .we(ldp), .wa(ldr[8:0]), .beat(ldb), .wd(ld), .ra(pa), .q(k));
    reg  v13, l13, v14, l14;
    wire [63:0] byte8;
    genvar i;
    generate
        for (i = 0; i < 8; i = i + 1) begin : channel
            wire signed [18:0] s0, s1;
            reg  signed [19:0] a0, a1, hold;
            cam_chain #(3) u_sum (.clk(clk), .w({ek[8*i +: 8], dk[8*i +: 8], wq[8*i +: 8]}),
                                  .x0({e0[8*i +: 8], d0[8*i +: 8], p0[8*i +: 8]}), .x1({e1[8*i +: 8], d1[8*i +: 8], p1[8*i +: 8]}), .s0(s0), .s1(s1));
            always @(posedge clk) begin
                a0 <= s0 + (v[12][2] ? 20'sd0 : a0);
                a1 <= s1 + (v[12][2] ? 20'sd0 : a1);
                hold <= a1;
            end
            wire signed [24:0] sum = v13 ? a0 : hold;           // with its sign; Icarus Verilog fills up a narrow port expression with zeros
            cam_lane u_lane (.clk(clk), .a(sum), .b(k[48*i +: 25]), .m(k[48*i + 25 +: 17]), .s(k[48*i + 42 +: 4]), .y(byte8[8*i +: 8]));
        end
    endgenerate

    // ------------------------------------------------------------------ the result: pixel 0, one clock later pixel 1
    reg [7:0]  vs, ls;
    reg [63:0] first;
    always @(posedge clk) begin
        v13 <= v[12][3] && v[12][1];
        l13 <= v[12][0];
        vs  <= {vs[6:0], v13};                    // vs[7]: pixel 1 is at the output of the lanes
        ls  <= {ls[6:0], l13};
        first <= byte8;
        xwe   <= dw ? vs[7] : c4[13];
        xlast <= dw ? ls[7] : c4[9];
        xwd   <= dw ? {byte8, first} : fw;
        if (xwe) xwa <= xwa + 6'd1;
        if (go)  xwa <= 6'd0;
        if (rst) begin
            xwe <= 1'b0;
            vs  <= 8'd0;
            v13 <= 1'b0;
        end
    end
endmodule
