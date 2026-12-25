// The same network on one multiplier: the loop nest of a processor, written in logic. It reads the same tables and commands as cam_core.v.
//
//     for every output pixel:    for every input channel c:  t[c] = requantise(sum over 9 positions)       9 clocks per channel
//                                for every output o:         y[o] = requantise(sum over the channels)      1 clock per channel
//
// One product starts in every clock, and the loops overlap in the pipeline, so this is as fast as one multiplier can be. It is still slower than the two
// processor cores: logic wins by doing many things at once, not by being logic. Layers are always depthwise + pointwise, or classes.
module cam_serial #(parameter FA = 13, parameter WA = 11) (
    input  wire        clk, rst,
    input  wire [63:0] s_tdata,
    input  wire        s_tvalid,
    output wire        s_tready,
    output wire [63:0] m_tdata,
    output wire        m_tvalid, m_tlast,
    input  wire        m_tready,
    output wire [15:0] o_class,
    output wire [3:0]  o_state
);
    wire          go, dw, s2, bcast, pool, w4, odd, dwonly, half, iwe, start, reading, eready;
    wire [4:0]    gi;
    wire [3:0]    gn, lwe, ldb;
    wire [7:0]    steps, ho, wp, hi;
    wire [FA-1:0] inb, outb, stride, rda;
    wire [15:0]   offset, pairs;
    wire [WA-1:0] wb, ws;
    wire [9:0]    dwb;
    wire [8:0]    cb, dcb;
    wire [63:0]   ld;
    wire [10:0]   ldr;
    wire [127:0]  iwd, fq;
    reg           done, evalid;
    reg  [63:0]   edata;
    reg  [15:0]   best;
    cam_control #(FA, WA) u_control (.clk(clk), .rst(rst), .s_tdata(s_tdata), .s_tvalid(s_tvalid), .s_tready(s_tready),
        .m_tdata(m_tdata), .m_tvalid(m_tvalid), .m_tlast(m_tlast), .m_tready(m_tready), .o_class(o_class), .o_state(o_state),
        .go(go), .dw(dw), .s2(s2), .bcast(bcast), .pool(pool), .w4(w4), .odd(odd), .dwonly(dwonly), .half(half), .gi(gi), .gn(gn), .steps(steps), .ho(ho), .wp(wp), .hi(hi),
        .inb(inb), .outb(outb), .stride(stride), .offset(offset), .pairs(pairs), .wb(wb), .ws(ws), .dwb(dwb), .cb(cb), .dcb(dcb), .done(done),
        .ld(ld), .lwe(lwe), .ldb(ldb), .ldr(ldr), .iwe(iwe), .iwd(iwd), .start(start), .reading(reading), .rda(rda), .fq(fq),
        .evalid(evalid), .edata(edata), .eready(eready), .best(best));

    // ------------------------------------------------------------------ loops
    localparam IDLE = 3'd0, DEPTH = 3'd1, DRAIN = 3'd2, POINT = 3'd3, SUMS = 3'd4, LAST = 3'd5;
    reg  [2:0]    phase;
    reg  [7:0]    y;
    reg  [8:0]    x, xc;                          // output column, input column under the centre of the window
    reg  [7:0]    c, o;                           // input channel, output channel
    reg  [1:0]    r, k;                           // kernel row and column
    reg  [4:0]    wait_;
    reg  [FA-1:0] b0, b1, b2, xo;                 // addresses of three rows, offset of the pair under the centre
    reg  [8:0]    yc;
    reg  [WA-1:0] wr;
    wire [7:0]    ci = {gi, 3'b111}, co = {gn, !half, 3'b111};                      // last channels
    wire [8:0]    cols = s2 && dw ? {1'b0, wp} - 9'd1 : {wp, 1'b0} - 9'd1 - odd;        // last output column
    wire [8:0]    wide = {wp, 1'b0} - odd;                                            // input columns
    wire [FA-1:0] gstep = bcast ? {{(FA-1){1'b0}}, 1'b1} : {{(FA-5){1'b0}}, gi} + 1'b1;
    wire          lastx = x == cols, lasty = y == ho;
    wire          endk = k == 2'd2, endr = endk && r == 2'd2, endc = c == ci;
    task next_pixel;
        begin
            x  <= lastx ? 9'd0 : x + 9'd1;
            xc <= lastx ? 9'd0 : xc + (s2 && dw ? 9'd2 : 9'd1);
            xo <= lastx ? {FA{1'b0}} : (s2 && dw) || xc[0] ? xo + gstep : xo;
            if (lastx) begin
                y  <= lasty ? 8'd0 : y + 8'd1;
                yc <= lasty ? 9'd0 : yc + (s2 && dw ? 9'd2 : 9'd1);
                b0 <= lasty ? inb : s2 && dw ? b2 : b1;
                b1 <= lasty ? inb : s2 && dw ? b2 + stride : b2;
                b2 <= lasty ? inb + stride : b2 + (s2 && dw ? {stride[FA-2:0], 1'b0} : stride);
            end
        end
    endtask
    always @(posedge clk) begin
        case (phase)
            DEPTH: begin
                k <= endk ? 2'd0 : k + 2'd1;
                if (endk) r <= endr ? 2'd0 : r + 2'd1;
                if (endr) c <= endc ? 8'd0 : c + 8'd1;
                if (endr && endc) begin
                    phase <= DRAIN;
                    wait_ <= 5'd19;               // the last of the depthwise results has to arrive in t
                end
            end
            DRAIN: begin
                wait_ <= wait_ - 5'd1;
                if (wait_ == 5'd0) phase <= POINT;
            end
            POINT: begin
                c <= endc ? 8'd0 : c + 8'd1;
                if (endc) begin
                    o <= o == co ? 8'd0 : o + 8'd1;
                    if (o == co) wr <= wb; else if (o[3:0] == 4'd15) wr <= wr + ws;
                    if (o == co) begin
                        next_pixel;
                        phase <= lastx && lasty ? LAST : DEPTH;
                        wait_ <= 5'd25;
                    end
                end
            end
            SUMS: begin                           // classes: all pixels of one class, then the next class
                c <= endc ? 8'd0 : c + 8'd1;
                if (endc) next_pixel;
                if (endc && lastx && lasty) begin
                    o     <= o + 8'd1;
                    phase <= o == 8'd15 ? LAST : SUMS;
                    wait_ <= 5'd25;
                end
            end
            LAST: begin                           // the pipeline runs empty
                wait_ <= wait_ - 5'd1;
                if (wait_ == 5'd0) phase <= IDLE;
            end
            default: ;
        endcase
        done <= phase == LAST && wait_ == 5'd0;
        if (go) begin
            phase <= pool ? SUMS : DEPTH;
            y <= 8'd0;   x <= 9'd0;   xc <= 9'd0;   yc <= 9'd0;   c <= 8'd0;   o <= 8'd0;   r <= 2'd0;   k <= 2'd0;
            b0 <= inb;   b1 <= inb;   b2 <= inb + stride;   xo <= {FA{1'b0}};   wr <= wb;
        end
        if (rst) phase <= IDLE;
    end

    // ------------------------------------------------------------------ clock 1: addresses
    // kind of the sum: 0 depthwise, 1 pointwise, 2 classes
    reg            v1, v2, v3, v4, v5, f1, f2, f3, f4, l1, l2, l3, l4, l5, z1, z2;
    reg  [1:0]     n1, n2, n3, n4, n5;
    reg  [7:0]     i1, i2, i3, i4, i5;            // number of the result
    reg  [FA-1:0]  fa;
    reg  [3:0]     fb1, fb2;                      // byte in the word
    reg  [WA+3:0]  pa;
    reg  [3:0]     pb1, pb2;                      // byte and half of the pointwise weight
    reg  [9:0]     da;
    reg  [9:0]     dr;                            // row of the depthwise weights: three per group
    reg  [4:0]     db1, db2;
    reg  [7:0]     ta;
    wire [FA-1:0]  row  = r == 2'd0 ? b0 : r == 2'd1 ? b1 : b2;
    wire [FA-1:0]  col  = k == 2'd0 && !xc[0] ? xo - gstep : k == 2'd2 && xc[0] ? xo + gstep : xo;
    wire           side = k == 2'd1 ? xc[0] : !xc[0];                                   // second pixel of the pair
    wire           out  = (r == 2'd0 && yc == 9'd0) || (r == 2'd2 && yc + 9'd1 >= {1'b0, hi}) || (k == 2'd0 && xc == 9'd0) || (k == 2'd2 && xc + 9'd1 >= wide);
    always @(posedge clk) begin
        v1 <= !rst && (phase == DEPTH || phase == POINT || phase == SUMS);
        n1 <= phase == DEPTH ? 2'd0 : phase == POINT ? 2'd1 : 2'd2;
        f1 <= phase == DEPTH ? r == 2'd0 && k == 2'd0 : phase == POINT ? c == 8'd0 : c == 8'd0 && x == 9'd0 && y == 8'd0;
        l1 <= phase == DEPTH ? endr : phase == POINT ? endc : endc && lastx && lasty;
        i1 <= phase == DEPTH ? c : o;
        z1 <= phase == DEPTH && out;
        fa <= phase == DEPTH ? row + col + (bcast ? 5'd0 : c[7:3]) : b1 + xo + c[7:3];
        fb1 <= {phase == DEPTH ? side : xc[0], c[2:0]};
        pa <= {wr + (w4 ? {1'b0, c[7:4]} : c[7:3]), c[2:0], o[3]};
        pb1 <= {c[3], o[2:0]};
        da <= dr + r;
        db1 <= {k, c[2:0]};
        ta <= c;
        if (phase == DEPTH && endr && c[2:0] == 3'd7) dr <= endc ? dwb : dr + 10'd3;
        if (go) dr <= dwb;
    end

    // ------------------------------------------------------------------ clock 2: memories
    reg  [1:0]    hwe;
    reg  [FA-1:0] hwa, wptr, pbase;
    reg  [127:0]  hwd;
    wire [63:0]   q0, q1, pq;
    wire [191:0]  dq;
    cam_bytes #(FA) u_map0 (.clk(clk), .we(hwe[0]), .wa(hwa), .wd(hwd[63:0]), .ra(reading ? rda : fa), .q(q0));
    cam_bytes #(FA) u_map1 (.clk(clk), .we(hwe[1]), .wa(hwa), .wd(hwd[127:64]), .ra(reading ? rda : fa), .q(q1));
    cam_bytes #(WA+4) u_point (.clk(clk), .we(lwe[0]), .wa({ldr[WA-1:0], ldb}), .wd(ld), .ra(pa), .q(pq));
    cam_table #(10, 3, 1) u_depth (.clk(clk), .we(lwe[1]), .wa(ldr[9:0]), .beat(ldb), .wd(ld), .ra(da), .q(dq));
    assign fq = {q1, q0};
    reg  [7:0] t [0:255];                         // the pixel between the two steps
    reg  [7:0] tq;
    reg        twe;
    reg  [7:0] twa, twd;
    always @(posedge clk) begin
        if (twe) t[twa] <= twd;
        tq <= t[ta];
        {v2, f2, l2, n2, i2, z2, fb2, pb2, db2} <= {v1 && !rst, f1, l1, n1, i1, z1, fb1, pb1, db1};
    end

    // ------------------------------------------------------------------ clocks 3 to 5: operands, product, sum
    wire [7:0] pbyte = pq[8*pb2[2:0] +: 8];
    wire [3:0] pnib  = pb2[3] ? pbyte[7:4] : pbyte[3:0];
    reg signed [8:0]  a;
    reg signed [7:0]  w;
    reg signed [16:0] m;
    reg signed [31:0] s;
    always @(posedge clk) begin
        a <= {1'b0, n2 == 2'd1 ? tq : z2 ? 8'd0 : fq[8*fb2 +: 8]};
        w <= n2 == 2'd0 ? dq[8*db2 +: 8] : w4 ? {{4{pnib[3]}}, pnib} : pbyte;
        m <= a * w;
        if (v4) s <= m + (f4 ? 32'sd0 : s);
        {v3, f3, l3, n3, i3} <= {v2 && !rst, f2, l2, n2, i2};
        {v4, f4, l4, n4, i4} <= {v3 && !rst, f3, l3, n3, i3};
        {v5, l5, n5, i5}     <= {v4 && !rst, l4, n4, i4};
    end

    // ------------------------------------------------------------------ constants and the step to eight bits. Results are at least eight clocks apart.
    wire [383:0] kd, kp;
    reg  [8:0]   ra;
    cam_table #(9, 6, 1) u_cd (.clk(clk), .we(lwe[3]), .wa(ldr[8:0]), .beat(ldb), .wd(ld), .ra(ra), .q(kd));
    cam_table #(9, 6, 1) u_cp (.clk(clk), .we(lwe[2]), .wa(ldr[8:0]), .beat(ldb), .wd(ld), .ra(ra), .q(kp));
    reg  signed [31:0] hold;
    reg  [1:0]  kind, kind2;
    reg  [7:0]  num, num2;                        // of the result in the lane; the next one may be on its way already
    reg  [12:0] run;                              // run[n]: n + 1 clocks after the sum
    reg  [47:0] kk;
    reg  signed [31:0] total, top;
    reg         fresh;
    wire [7:0]  b8;
    cam_lane u_lane (.clk(clk), .a(hold[24:0]), .b(kk[24:0]), .m(kk[41:25]), .s(kk[45:42]), .y(b8));
    always @(posedge clk) begin
        run <= {run[11:0], v5 && l5};
        if (v5 && l5) begin
            hold <= s;
            kind <= n5;
            num  <= i5;
            ra   <= (n5 == 2'd0 ? dcb : cb) + i5[7:3];
        end
        if (run[1]) kk <= kind == 2'd0 ? kd[48*num[2:0] +: 48] : kp[48*num[2:0] +: 48];
        if (run[5]) {kind2, num2} <= {kind, num};
        // depthwise: into t
        twe <= run[9] && kind2 == 2'd0;
        twa <= num2;
        twd <= b8;
        // classes
        if (evalid && eready) evalid <= 1'b0;
        if (run[2]) total <= hold + $signed(kk[31:0]);
        if (run[3] && kind == 2'd2) begin
            if (fresh || total > top) begin
                top  <= total;
                best <= offset + num[3:0];
            end
            fresh <= 1'b0;
            edata <= {total, edata[63:32]};
            if (num[0]) evalid <= 1'b1;
        end
        if (go && offset == 0) fresh <= 1'b1;
        if (rst) begin
            run    <= 13'd0;
            evalid <= 1'b0;
            best   <= 16'd0;
        end
    end

    // ------------------------------------------------------------------ pointwise results: eight bytes form one half of a memory word
    reg  [55:0] seven;
    reg  [8:0]  px;                               // column of the pixel that is being written
    reg         hs;
    wire [FA-1:0] gout = {{(FA-6){1'b0}}, gn, !half} + 1'b1;                          // words per pair of output pixels
    reg  [FA-1:0] gw;
    always @(posedge clk) begin
        hwe <= {2{iwe}};
        hwa <= wptr;
        hwd <= iwd;
        if (iwe) wptr <= wptr + 1'b1;
        if (start) wptr <= s_tdata[16 +: FA];
        if (run[9] && kind2 == 2'd1) begin
            seven <= {b8, seven[55:8]};
            if (num2[2:0] == 3'd7) begin
                hwe <= hs ? 2'b10 : 2'b01;
                hwa <= pbase + gw;
                hwd <= {2{b8, seven}};
                gw  <= num2 == co ? {FA{1'b0}} : gw + 1'b1;
                if (num2 == co) begin
                    hs <= px == cols ? 1'b0 : !hs;
                    px <= px == cols ? 9'd0 : px + 9'd1;
                    if (hs || px == cols) pbase <= pbase + gout;
                end
            end
        end
        if (go) begin
            pbase <= outb;
            gw    <= {FA{1'b0}};
            px    <= 9'd0;
            hs    <= 1'b0;
        end
        if (rst) hwe <= 2'b00;
    end
endmodule

// 2^A words of eight bytes, one port to write, one to read. Banks of 2^14 words keep every RAMB36E1 at least two bits wide: with one bit it needs further
// configuration bits (BRAM36_READ_WIDTH_B_1 and others), which nextpnr does not write. The test of the bitstream (sim/test_bitstream.py) has found it.
module cam_bytes #(parameter A = 13) (
    input  wire          clk,
    input  wire          we,
    input  wire [A-1:0]  wa,
    input  wire [63:0]   wd,
    input  wire [A-1:0]  ra,
    output wire [63:0]   q
);
    localparam B = A > 14 ? A - 14 : 0, D = A - B;
    wire [(64<<B)-1:0] all;
    genvar i;
    generate
        for (i = 0; i < (1<<B); i = i + 1) begin : bank
            (* ram_style = "block" *) reg [63:0] mem [0:(1<<D)-1];
            reg [63:0] r;
            always @(posedge clk) begin
                if (we && (wa >> D) == i) mem[wa[D-1:0]] <= wd;
                r <= mem[ra[D-1:0]];
            end
            assign all[64*i +: 64] = r;
        end
        if (B == 0) begin : single
            assign q = all;
        end else begin : choice
            reg [B-1:0] top;
            always @(posedge clk) top <= ra[A-1:D];
            assign q = all[64*top +: 64];
        end
    endgenerate
endmodule
