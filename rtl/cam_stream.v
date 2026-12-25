// One circuit per layer: every layer of one fixed network has its own multipliers, and all layers work at the same time on different lines of the
// picture. Weights and activations have four bits, so a product is a few look-up tables and no DSP slice; the weights are constants in the logic.
//
//     pixels -> window 3 x 3 -> depthwise -> queue -> pointwise -> queue -> window 3 x 3 -> ... -> sums -> classes
//
// The modules of this file are the parts. cam_stream_net.v, written by camnet/streaming.py, sets their sizes and weights and connects them.
// Every link is a queue with "valid" and "ready"; a word is one pixel with all its channels.

// A queue in look-up tables.
module st_queue #(parameter W = 8, parameter A = 2) (
    input  wire         clk, rst,
    input  wire [W-1:0] d, input wire dv, output wire dr,
    output wire [W-1:0] q, output wire qv, input wire qr
);
    (* ram_style = "distributed" *) reg [W-1:0] mem [0:(1<<A)-1];
    reg [A-1:0] wp, rp;
    reg [A:0]   level;
    assign dr = !level[A];
    assign qv = level != 0;
    assign q  = mem[rp];
    always @(posedge clk) begin
        if (dv && dr) mem[wp] <= d;
        if (rst) begin
            wp <= 0;   rp <= 0;   level <= 0;
        end else begin
            wp    <= wp + (dv && dr);
            rp    <= rp + (qv && qr);
            level <= level + (dv && dr) - (qv && qr);
        end
    end
endmodule

// One of N words, as a balanced tree of multiplexers. With constants at its input this is a ROM in look-up tables.
module st_pick #(parameter W = 8, parameter N = 4) (input wire [W*N-1:0] all, input wire [9:0] k, output wire [W-1:0] y);
    localparam H = (N + 1) / 2;
    genvar i;
    generate
        if (N == 1) begin : leaf
            assign y = all;
        end else begin : node
            wire [W*H-1:0] half;
            for (i = 0; i < H; i = i + 1) begin : pair
                if (2*i + 1 < N) begin : two
                    assign half[W*i +: W] = k[0] ? all[W*(2*i + 1) +: W] : all[W*2*i +: W];
                end else begin : one
                    assign half[W*i +: W] = all[W*2*i +: W];
                end
            end
            st_pick #(W, H) u_next (.all(half), .k({1'b0, k[9:1]}), .y(y));
        end
    endgenerate
endmodule

// Windows of 3 x 3 pixels with a border of zeros. The module walks over (N + 1) x (N + 1) positions: in the first N rows and columns it takes a pixel,
// and from the second on it gives the window whose centre lies one row and one column back. Two lines are stored, nothing else.
// With stride 2 the windows come in bursts, every second position of every second row. A queue of 2^Q windows lets the walk go on meanwhile.
module st_window #(parameter N = 32, parameter W = 8, parameter S = 1, parameter C = 6, parameter Q = 0) (
    input  wire           clk, rst,
    input  wire [W-1:0]   d, input wire dv, output wire dr,
    output wire [9*W-1:0] q, output wire qv, input wire qr          // position k = 3 row + column in bits W k ...
);
    reg  [C-1:0]   r, c;
    (* ram_style = "distributed" *) reg [2*W-1:0] line [0:(1<<C)-1];  // the two pixels above, for every column
    reg  [6*W-1:0] old;                                             // columns c - 2 and c - 1 of three rows
    reg  [9*W-1:0] o;
    reg            ov;
    wire           or_;
    wire           room = !ov || or_;
    wire           need = r < N && c < N;
    wire           step = room && (dv || !need);
    assign dr = need && room;
    wire [W-1:0]   z    = {W{1'b0}};
    wire [W-1:0]   now  = need ? d : z;
    wire [2*W-1:0] up   = c < N ? line[c] : {2*W{1'b0}};            // {row r - 2, row r - 1}
    wire [W-1:0]   a0   = r > 1 ? up[W +: W] : z, a1 = r > 0 ? up[0 +: W] : z;
    wire           give = r != 0 && c != 0 && (S == 1 || (r[0] && c[0]));
    wire           near = c > 0, far = c > 1;
    always @(posedge clk) begin
        if (or_) ov <= 1'b0;
        if (step) begin
            if (c < N) line[c] <= {up[0 +: W], now};
            old <= {now, old[5*W +: W], a1, old[3*W +: W], a0, old[W +: W]};
            o   <= {now, near ? old[5*W +: W] : z, far ? old[4*W +: W] : z,
                    a1,  near ? old[3*W +: W] : z, far ? old[2*W +: W] : z,
                    a0,  near ? old[1*W +: W] : z, far ? old[0*W +: W] : z};
            ov  <= give;
            c   <= c == N ? 0 : c + 1'b1;
            if (c == N) r <= r == N ? 0 : r + 1'b1;
        end
        if (rst) begin
            r <= 0;   c <= 0;   ov <= 1'b0;
        end
    end
    generate
        if (Q == 0) begin : direct
            assign {q, qv, or_} = {o, ov, qr};
        end else begin : queued
            st_queue #(9*W, Q) u_queue (.clk(clk), .rst(rst), .d(o), .dv(ov), .dr(or_), .q(q), .qv(qv), .qr(qr));
        end
    endgenerate
endmodule

// The same windows, folded, for a layer that computes P of its C channels per clock. The last layers have many channels and few pixels, so their depthwise
// step takes one or two channels per clock, and a window of all channels would be thousands of registers and wires for nothing. Here only the two lines
// above have the full width; the two columns to the left lie in a small memory, one word for every part of the channels. For stride 1.
//
// Row 0 is only stored, a pixel per clock. From row 1 on a pixel takes F = C / P clocks, one per part: the three pixels at column c complete the windows
// around column c - 1. At the start of a row there is no such window; instead the last one of the row before leaves, with zeros at its right. Row N has
// no pixels, zeros take their place, and one position behind it the last window leaves: N + (N N + 1) F clocks for a picture.
module st_fold #(parameter N = 8, parameter C = 64, parameter P = 1, parameter A = 4) (
    input  wire             clk, rst,
    input  wire [C*A-1:0]   d, input wire dv, output wire dr,
    output reg  [9*P*A-1:0] q, output reg qv, input wire qr          // position k = 3 row + column in bits P A k ...
);
    localparam F = C / P, B = $clog2(N + 1), FB = $clog2(F), W = P*A;
    reg  [B-1:0]     r, c;
    reg  [FB-1:0]    f;
    (* ram_style = "distributed" *) reg [2*C*A-1:0] line [0:(1<<B)-1];   // {row r - 2, row r - 1} for every column
    (* ram_style = "distributed" *) reg [6*W-1:0]   old  [0:(1<<FB)-1];  // {column c - 1, column c - 2} for every part, each {row r, row r - 1, row r - 2}
    wire             store = r == 0, tail = c == N, need = r != N, lastf = store || f == F - 1;
    wire             give  = r > 1 || (r == 1 && c != 0);
    wire             step  = (dv || !need) && (!give || !qv || qr);
    assign dr = step && need && lastf;
    wire [2*C*A-1:0] up   = line[c];
    wire [9:0]       part = f;
    wire [W-1:0]     n0, n1, n2;                                     // one part of the new column: rows r - 2, r - 1, r
    st_pick #(W, F) u_n2 (.all(d), .k(part), .y(n2));
    st_pick #(W, F) u_n1 (.all(up[0 +: C*A]), .k(part), .y(n1));
    st_pick #(W, F) u_n0 (.all(up[C*A +: C*A]), .k(part), .y(n0));
    wire [3*W-1:0]   now  = {need ? n2 : {W{1'b0}}, n1, r > 1 ? n0 : {W{1'b0}}};
    wire [6*W-1:0]   was  = old[f];
    wire             edge_ = c == 0 || tail;                         // the window at the right border of the row before, or of the last row
    wire [3*W-1:0]   right = edge_ ? {3*W{1'b0}} : now, middle = was[3*W +: 3*W], left = c == 1 ? {3*W{1'b0}} : was[0 +: 3*W];
    always @(posedge clk) begin
        if (qr) qv <= 1'b0;
        if (step) begin
            if (lastf && need) line[c] <= {up[0 +: C*A], d};
            old[f] <= {now, middle};
            if (give) begin
                q  <= {right[2*W +: W], middle[2*W +: W], left[2*W +: W], right[W +: W], middle[W +: W], left[W +: W], right[0 +: W], middle[0 +: W], left[0 +: W]};
                qv <= 1'b1;
            end
            f <= lastf ? 0 : f + 1'b1;
            if (lastf) begin
                c <= tail || (c == N - 1 && need) ? 0 : c + 1'b1;
                if (tail) r <= 0;
                else if (c == N - 1 && need) r <= r + 1'b1;
            end
        end
        if (rst) begin
            r <= 0;   c <= 0;   f <= 0;   qv <= 1'b0;
        end
    end
endmodule

// Colour pictures arrive as bytes, red, green, blue. Three of them become one pixel.
module st_pixel (
    input  wire        clk, rst,
    input  wire [7:0]  d, input wire dv, output wire dr,
    output reg  [23:0] q, output reg qv, input wire qr
);
    reg [1:0] n;
    assign dr = !qv || qr;
    always @(posedge clk) begin
        if (qr) qv <= 1'b0;
        if (dv && dr) begin
            q  <= {d, q[23:8]};
            n  <= n == 2'd2 ? 2'd0 : n + 2'd1;
            qv <= n == 2'd2;
        end
        if (rst) begin
            n  <= 2'd0;
            qv <= 1'b0;
        end
    end
endmodule

// The channels of the first layer read the colours RGBRGBRG, group after group, as in the other designs. This is only wiring.
module st_colours #(parameter C = 24) (input wire [9*24-1:0] a, output wire [9*8*C-1:0] x);
    genvar n, c;
    generate
        for (n = 0; n < 9; n = n + 1) begin : position
            for (c = 0; c < C; c = c + 1) begin : channel
                assign x[(n*C + c)*8 +: 8] = a[(n*3 + (c % 8) % 3)*8 +: 8];
            end
        end
    endgenerate
endmodule

// Sums of products, folded: F = channels of the result / P parts, G groups of I inputs per part. In every clock P sums of I products grow.
//   pointwise: the input is one pixel of G I channels. depthwise: I = 9, G = 1, and every part sees its own P channels of the window.
// Then offset, multiplication and shift (cam_lane.v) bring every sum back to AO bits.
module st_layer #(
    parameter DEPTHWISE = 0, parameter P = 4, parameter F = 4, parameter I = 8, parameter G = 1, parameter AI = 4, parameter AO = 4, parameter WB = 4, parameter SB = 20,
    parameter SHARED = 0,                                          // depthwise: all channels read the same input (the first layer of a grey picture)
    parameter FOLDED = 0,                                          // depthwise: the windows come from st_fold, one part of the channels after the other
    parameter XW = 32,                                             // bits of the input word
    parameter QA = 4,                                              // the queue behind the lanes holds 2^QA pixels
    parameter [F*G*P*I*WB-1:0] WEIGHTS = 0, parameter [F*P*48-1:0] CONSTANTS = 0
) (
    input  wire              clk, rst,
    input  wire [XW-1:0]     x, input wire xv, output wire xr,
    output wire [P*F*AO-1:0] y, output wire yv, input wire yr
);
    localparam FB = F > 1 ? $clog2(F) : 1, GB = G > 1 ? $clog2(G) : 1;
    reg  [FB-1:0] f;
    reg  [GB-1:0] g;
    reg  [QA:0]   room;                                            // results that the queue behind the lanes can still take: more than the pipeline holds
    wire          lastg = g == G - 1, lastf = f == F - 1;
    wire          go    = xv && (f != 0 || g != 0 || room != 0);
    wire          take  = yv && yr;
    assign xr = FOLDED ? go : go && lastg && lastf;
    always @(posedge clk) begin
        if (go) begin
            g <= lastg ? 0 : g + 1'b1;
            if (lastg) f <= lastf ? 0 : f + 1'b1;
        end
        room <= room - (go && f == 0 && g == 0) + take;
        if (rst) begin
            f <= 0;   g <= 0;   room <= 1 << QA;
        end
    end
    // clock 1: operands. clock 2: products. clock 3: sum of the products. clock 4: running sum.
    // More than sixteen products are a long way for one clock: then sums of eight come first, and everything behind them one clock later
    localparam E  = I > 16 ? 1 : 0;
    localparam CW = XW / 9;                                        // depthwise: bits of one position of the window
    wire [P*I*WB-1:0] w;
    wire [P*I*AI-1:0] xs;
    wire [P*48-1:0]   k;
    reg  [P*I*WB-1:0] w1;
    reg  [P*I*AI-1:0] x1;
    reg  [P*48-1:0]   kr;
    reg  [3+E:0]      v, first, last;
    reg  [FB-1:0]     f1, f2, f3, f4;
    wire [9:0]  part_f = f, part_sum = E ? f4 : f3, group = g, row = f*G + g;    // the addresses of st_pick have ten bits
    genvar q, n;
    generate
        st_pick #(P*I*WB, F*G) u_weights (.all(WEIGHTS), .k(row), .y(w));
        st_pick #(P*48, F) u_constants (.all(CONSTANTS), .k(part_sum), .y(k));
        if (DEPTHWISE) begin : window
            for (n = 0; n < 9; n = n + 1) begin : position
                wire [P*AI-1:0] c;
                if (SHARED) assign c = {P{x[n*AI +: AI]}};
                else if (FOLDED) assign c = x[n*CW +: CW];
                else st_pick #(P*AI, F) u_channels (.all(x[n*CW +: CW]), .k(part_f), .y(c));
                for (q = 0; q < P; q = q + 1) assign xs[(q*9 + n)*AI +: AI] = c[q*AI +: AI];
            end
        end else begin : pixel
            wire [I*AI-1:0] c;
            st_pick #(I*AI, G) u_inputs (.all(x), .k(group), .y(c));
            assign xs = {P{c}};
        end
    endgenerate
    always @(posedge clk) begin
        w1    <= w;
        x1    <= xs;
        kr    <= k;
        v     <= rst ? 0 : {v[2+E:0], go};
        first <= {first[2+E:0], g == 0};
        last  <= {last[2+E:0], lastg};
        f1 <= f;   f2 <= f1;   f3 <= f2;   f4 <= f3;
    end
    wire [P*8-1:0] b;
    generate
        for (q = 0; q < P; q = q + 1) begin : part
            reg signed [AI+WB-1:0] m [0:I-1];
            reg signed [SB-1:0]    t, s;
            reg signed [SB-1:0]    c;
            if (E) begin : two_steps
                reg signed [SB-1:0] eight [0:(I + 7)/8 - 1];
                for (n = 0; n < (I + 7)/8; n = n + 1) begin : some
                    reg signed [SB-1:0] a;
                    integer j;
                    always @(*) begin
                        a = 0;
                        for (j = 8*n; j < 8*n + 8 && j < I; j = j + 1) a = a + m[j];
                    end
                    always @(posedge clk) eight[n] <= a;
                end
                integer i;
                always @(*) begin
                    c = 0;
                    for (i = 0; i < (I + 7)/8; i = i + 1) c = c + eight[i];
                end
            end else begin : one_step
                integer j;
                always @(*) begin
                    c = 0;
                    for (j = 0; j < I; j = j + 1) c = c + m[j];
                end
            end
            for (n = 0; n < I; n = n + 1) begin : product
                wire signed [WB-1:0] wn = w1[(q*I + n)*WB +: WB];
                wire signed [AI:0]   xn = {1'b0, x1[(q*I + n)*AI +: AI]};
                (* use_dsp = "no" *) wire signed [AI+WB:0] mn = wn * xn;
                always @(posedge clk) m[n] <= mn[AI+WB-1:0];
            end
            always @(posedge clk) begin
                t <= c;
                s <= t + (first[2+E] ? {SB{1'b0}} : s);
            end
            cam_lane u_lane (.clk(clk), .a({{(25-SB){s[SB-1]}}, s}), .b(kr[48*q +: 25]), .m(kr[48*q + 25 +: 17]), .s(kr[48*q + 42 +: 4]), .y(b[8*q +: 8]));
        end
    endgenerate
    // the lanes answer after seven clocks; parts are collected into a pixel
    reg  [7:0]         d;
    reg  [P*F*AO-1:0]  z;
    wire [P*AO-1:0]    now;
    reg  [FB-1:0]      e;
    reg                zv;
    integer            h;
    generate
        for (q = 0; q < P; q = q + 1) begin : limit
            assign now[q*AO +: AO] = AO < 8 && (b[8*q +: 8] >> AO) != 0 ? {AO{1'b1}} : b[8*q +: AO];
        end
    endgenerate
    always @(posedge clk) begin
        d  <= rst ? 8'd0 : {d[6:0], v[3+E] && last[3+E]};
        zv <= 1'b0;
        if (d[6]) begin
            for (h = 0; h < F; h = h + 1) if (e == h) z[h*P*AO +: P*AO] <= now;
            e  <= e == F - 1 ? 0 : e + 1'b1;
            zv <= e == F - 1;
        end
        if (rst) begin
            e  <= 0;
            zv <= 1'b0;
        end
    end
    wire never;
    st_queue #(P*F*AO, QA) u_out (.clk(clk), .rst(rst), .d(z), .dv(zv), .dr(never), .q(y), .qv(yv), .qr(yr));
endmodule

// The end: sums of every channel over all pixels, then one product per clock for the classes. The weights have eight bits here.
module st_classes #(parameter PIXELS = 64, parameter CH = 32, parameter K = 10, parameter A = 4, parameter [K*CH*8-1:0] WEIGHTS = 0, parameter [K*32-1:0] OFFSETS = 0) (
    input  wire            clk, rst,
    input  wire [CH*A-1:0] x, input wire xv, output wire xr,
    output reg  [63:0]     edata, output reg evalid, input wire eready,     // sixteen sums, two per word, as from the multi-mode engine
    output reg  [15:0]     best, output reg done
);
    localparam T = A + $clog2(PIXELS), CB = $clog2(CH);
    reg  [CH*T-1:0]             total, hold;
    reg  [$clog2(PIXELS)-1:0]   n;
    reg                         busy;
    reg  [3:0]                  k, k1, k2, k3, k4;
    reg  [CB-1:0]               c;
    wire                        endn = n == PIXELS - 1;
    assign xr = !(endn && busy);
    wire                        go   = busy && !(evalid && !eready);
    integer i;
    always @(posedge clk) begin
        if (go) hold <= {hold[0 +: T], hold[CH*T-1 : T]};             // one channel per clock; after CH clocks all are back at their places
        if (xv && xr)
            for (i = 0; i < CH; i = i + 1) begin
                total[T*i +: T] <= (n == 0 ? {T{1'b0}} : total[T*i +: T]) + x[A*i +: A];
                if (endn) hold[T*i +: T] <= total[T*i +: T] + x[A*i +: A];
            end
    end
    // channel after channel, class after class. clock 1: operands, 2: product, 3: sum, 4: plus offset, 5: out
    reg  [3:0]           v, f, l;
    reg  signed [7:0]    w;
    wire [7:0]           wk;
    wire [31:0]          ok;
    reg  signed [T:0]    a;
    reg  signed [T+8:0]  m;
    reg  signed [31:0]   s, r, top;
    wire [9:0]           at = k*CH + c, at3 = k3;
    st_pick #(8, K*CH) u_weights (.all(WEIGHTS), .k(at), .y(wk));
    st_pick #(32, K) u_offsets (.all(OFFSETS), .k(at3), .y(ok));
    always @(posedge clk) begin
        done <= 1'b0;
        if (evalid && eready) evalid <= 1'b0;
        if (go) begin
            c <= c + 1'b1;                                            // CH is a power of two
            if (&c) k <= k + 4'd1;
            if (&c && k == 4'd15) busy <= 1'b0;
        end
        if (xv && xr) begin
            n <= endn ? 0 : n + 1'b1;
            if (endn) busy <= 1'b1;
        end
        v <= {v[2:0], go};
        f <= {f[2:0], c == 0};
        l <= {l[2:0], &c};
        {k4, k3, k2, k1} <= {k3, k2, k1, k};
        w <= k < K ? wk : 8'd0;
        a <= {1'b0, hold[0 +: T]};
        m <= w * a;
        if (v[1]) s <= m + (f[1] ? 32'sd0 : s);
        r <= s + (k3 < K ? $signed(ok) : -32'sd1073741824);
        if (v[3] && l[3]) begin
            edata <= {r, edata[63:32]};
            if (k4[0]) evalid <= 1'b1;
            if (k4 == 4'd0 || r > top) begin
                top  <= r;
                best <= {12'd0, k4};
            end
            done <= k4 == 4'd15;
        end
        if (rst) begin
            n <= 0;   c <= 0;   k <= 4'd0;   busy <= 1'b0;   evalid <= 1'b0;   v <= 4'd0;   done <= 1'b0;   best <= 16'd0;
        end
    end
endmodule

// The same streams and commands as cam_core.v, so the driver does not change: pictures go into the circuit, tables and layer commands are skipped.
module cam_stream (
    input  wire        clk, rst,
    input  wire [63:0] s_tdata,
    input  wire        s_tvalid,
    output wire        s_tready,
    output reg  [63:0] m_tdata,
    output reg         m_tvalid, m_tlast,
    input  wire        m_tready,
    output reg  [15:0] o_class,
    output wire [3:0]  o_state
);
    localparam HEAD = 2'd0, SKIP = 2'd1, IMAGE = 2'd2, STOP = 2'd3;
    reg  [1:0]  state;
    reg  [23:0] count;
    reg  [63:0] word;
    reg  [3:0]  left;                             // bytes of the word that still wait
    reg  [9:0]  flight;                           // pictures between the first pixel and the last class
    reg         busy;
    reg  [31:0] clocks;
    wire        pr, evalid, done;
    wire [63:0] edata;
    wire [15:0] best;
    wire        slot = !m_tvalid || m_tready;
    wire        free = left == 4'd0 || (left == 4'd1 && pr);
    wire        beat = s_tvalid && s_tready;
    wire        picture = beat && state == HEAD && s_tdata[3:0] == 4'd2;
    assign s_tready = !rst && (state == HEAD || state == SKIP || (state == IMAGE && free));
    assign o_state  = {2'b00, flight != 0 || left != 0, state != HEAD || busy};
    cam_stream_net u_net (.clk(clk), .rst(rst), .p(word[7:0]), .pv(left != 4'd0), .pr(pr), .edata(edata), .evalid(evalid), .eready(slot), .best(best), .done(done));
    always @(posedge clk) begin
        if (m_tready) m_tvalid <= 1'b0;
        if (evalid && slot) begin
            m_tdata  <= edata;
            m_tvalid <= 1'b1;
            m_tlast  <= 1'b0;
        end
        if (beat) busy <= 1'b1;
        clocks <= busy ? clocks + 32'd1 : 32'd1;
        flight <= flight + picture - done;
        if (left != 4'd0 && pr) begin
            word <= word >> 8;
            left <= left - 4'd1;
        end
        case (state)
            HEAD: if (beat) begin
                count <= s_tdata[3:0] == 4'd1 ? s_tdata[55:32] : s_tdata[3:0] == 4'd2 ? {10'd0, s_tdata[47:34]} + (s_tdata[4] ? {9'd0, s_tdata[47:34], 1'b0} : 24'd0) : 24'd3;
                case (s_tdata[3:0])
                    4'd1, 4'd3: state <= SKIP;    // tables and layers: this circuit has its own
                    4'd2:       state <= IMAGE;   // eight bytes per word: grey pixels, or red, green and blue in turn
                    4'd5:       state <= STOP;
                    default:    state <= HEAD;
                endcase
            end
            SKIP: if (beat) begin
                count <= count - 24'd1;
                if (count == 24'd1) state <= HEAD;
            end
            IMAGE: if (beat) begin
                word  <= s_tdata;
                left  <= 4'd8;
                count <= count - 24'd1;
                if (count == 24'd1) state <= HEAD;
            end
            STOP: if (flight == 10'd0 && !evalid && slot) begin
                m_tdata  <= {16'd0, best, clocks};
                m_tvalid <= 1'b1;
                m_tlast  <= 1'b1;
                o_class  <= best;
                busy     <= 1'b0;
                state    <= HEAD;
            end
        endcase
        if (rst) begin
            state    <= HEAD;
            m_tvalid <= 1'b0;
            left     <= 4'd0;
            flight   <= 10'd0;
            busy     <= 1'b0;
            o_class  <= 16'd0;
        end
    end
endmodule
