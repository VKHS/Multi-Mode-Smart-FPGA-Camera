// The accelerator: one stream of 64-bit words in, one out. Control, feature memory, and the two ends of the pipeline:
// depthwise convolution (cam_front.v) and pointwise convolution (cam_back.v), at work on neighbouring pixels at the same time.
module cam_core #(parameter FA = 13, parameter WA = 11) (
    input  wire        clk, rst,
    input  wire [63:0] s_tdata,
    input  wire        s_tvalid,
    output wire        s_tready,
    output wire [63:0] m_tdata,
    output wire        m_tvalid, m_tlast,
    input  wire        m_tready,
    output wire [15:0] o_class,                  // best class of the last picture
    output wire [3:0]  o_state
);
    wire          go, dw, s2, bcast, pool, w4, odd, dwonly, half, iwe, start, reading, evalid, eready;
    wire [4:0]    gi;
    wire [3:0]    gn, lwe, ldb;
    wire [7:0]    steps, ho, wp, hi;
    wire [FA-1:0] inb, outb, stride, rda, fra;
    wire [15:0]   offset, pairs, best;
    wire [WA-1:0] wb, ws;
    wire [9:0]    dwb;
    wire [8:0]    cb, dcb;
    wire [63:0]   ld, edata;
    wire [10:0]   ldr;
    wire [127:0]  iwd, fq;
    wire          xwe, xlast, free, owe, olast, edone;
    wire [5:0]    xwa;
    wire [127:0]  xwd, od;
    reg  [15:0]   todo;
    wire          dwe  = xwe && dwonly;
    wire          done = olast || edone || (dwe && xlast && todo == 16'd1);
    cam_control #(FA, WA) u_control (.clk(clk), .rst(rst), .s_tdata(s_tdata), .s_tvalid(s_tvalid), .s_tready(s_tready),
        .m_tdata(m_tdata), .m_tvalid(m_tvalid), .m_tlast(m_tlast), .m_tready(m_tready), .o_class(o_class), .o_state(o_state),
        .go(go), .dw(dw), .s2(s2), .bcast(bcast), .pool(pool), .w4(w4), .odd(odd), .dwonly(dwonly), .half(half), .gi(gi), .gn(gn), .steps(steps), .ho(ho), .wp(wp), .hi(hi),
        .inb(inb), .outb(outb), .stride(stride), .offset(offset), .pairs(pairs), .wb(wb), .ws(ws), .dwb(dwb), .cb(cb), .dcb(dcb), .done(done),
        .ld(ld), .lwe(lwe), .ldb(ldb), .ldr(ldr), .iwe(iwe), .iwd(iwd), .start(start), .reading(reading), .rda(rda), .fq(fq),
        .evalid(evalid), .edata(edata), .eready(eready), .best(best));
    cam_front #(FA) u_front (.clk(clk), .rst(rst), .go(go), .dw(dw), .s2(s2), .bcast(bcast), .odd(odd), .dwonly(dwonly), .gi(gi), .steps(steps), .ho(ho), .wp(wp), .hi(hi),
        .inb(inb), .stride(stride), .dwb(dwb), .dpb(dcb), .ra(fra), .fq(fq), .ld(ld), .ldw(lwe[1]), .ldp(lwe[3]), .ldr(ldr[9:0]), .ldb(ldb), .free(free),
        .xwe(xwe), .xlast(xlast), .xwa(xwa), .xwd(xwd));
    cam_back #(WA) u_back (.clk(clk), .rst(rst), .go(go), .pool(pool), .w4(w4), .half(half), .gi(gi), .gn(gn), .pairs(pairs), .offset(offset), .wb(wb), .ws(ws), .cb(cb),
        .ld(ld), .ldw(lwe[0]), .ldc(lwe[2]), .ldr(ldr), .ldb(ldb), .xwe(xwe && !dwonly), .xlast(xlast), .xwa(xwa), .xwd(xwd), .free(free),
        .owe(owe), .olast(olast), .od(od), .evalid(evalid), .edata(edata), .eready(eready), .edone(edone), .best(best));

    // feature memory: pictures and results are written in order
    reg           fwe;
    reg  [FA-1:0] fwa, wptr;
    reg  [127:0]  fwd;
    wire          we = iwe || owe || dwe;
    cam_feature #(FA) u_feature (.clk(clk), .we(fwe), .wa(fwa), .wd(fwd), .ra(reading ? rda : fra), .q(fq));
    always @(posedge clk) begin
        fwe <= we && !rst;
        fwa <= wptr;
        fwd <= iwe ? iwd : dwonly ? xwd : od;
        if (we) wptr <= wptr + 1'b1;
        if (start) wptr <= s_tdata[16 +: FA];
        if (go) wptr <= outb;
        if (go) todo <= pairs;
        else if (dwe && xlast) todo <= todo - 16'd1;
    end
endmodule
