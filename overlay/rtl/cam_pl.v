// Everything between the ports of the processing system: registers, DMA, accelerator. sim/board.py simulates this
// module; cam_overlay.v connects it to the PS7 block. The accelerator is chosen with a macro: the multi-mode engine, or
// SERIAL (one multiplier) or STREAM (one circuit per layer).
module cam_pl (
    input  wire        clk, rst,
    input  wire [11:0] gp_awid, input wire [31:0] gp_awaddr, input wire gp_awvalid, output wire gp_awready,
    input  wire [31:0] gp_wdata, input wire gp_wlast, input wire gp_wvalid, output wire gp_wready,
    output wire [11:0] gp_bid, output wire gp_bvalid, input wire gp_bready,
    input  wire [11:0] gp_arid, input wire [31:0] gp_araddr, input wire [3:0] gp_arlen, input wire gp_arvalid, output wire gp_arready,
    output wire [11:0] gp_rid, output wire [31:0] gp_rdata, output wire gp_rlast, output wire gp_rvalid, input wire gp_rready,
    output wire [31:0] hp_araddr, output wire [3:0] hp_arlen, output wire hp_arvalid, input wire hp_arready,
    input  wire [63:0] hp_rdata, input wire [1:0] hp_rresp, input wire hp_rvalid, output wire hp_rready,
    output wire [31:0] hp_awaddr, output wire [3:0] hp_awlen, output wire hp_awvalid, input wire hp_awready,
    output wire [63:0] hp_wdata, output wire hp_wlast, output wire hp_wvalid, input wire hp_wready,
    input  wire [1:0]  hp_bresp, input wire hp_bvalid, output wire hp_bready,
    output reg  [3:0]  led,                       // best class of the last picture, binary
    output reg  [2:0]  lamp                       // dimmed: at work, error, alive
);
    wire        we;
    wire [7:2]  wa, ra;
    wire [31:0] wd, rd;
    cam_regs u_regs (.clk(clk), .rst(rst), .awid(gp_awid), .awaddr(gp_awaddr), .awvalid(gp_awvalid), .awready(gp_awready),
        .wdata(gp_wdata), .wlast(gp_wlast), .wvalid(gp_wvalid), .wready(gp_wready), .bid(gp_bid), .bvalid(gp_bvalid), .bready(gp_bready),
        .arid(gp_arid), .araddr(gp_araddr), .arlen(gp_arlen), .arvalid(gp_arvalid), .arready(gp_arready),
        .rid(gp_rid), .rdata(gp_rdata), .rlast(gp_rlast), .rvalid(gp_rvalid), .rready(gp_rready),
        .we(we), .wa(wa), .wd(wd), .ra(ra), .rd(rd));

`ifdef SERIAL
    localparam KIND = 8'd1;
`elsif STREAM
    localparam KIND = 8'd3;
`else
    localparam KIND = 8'd2;
`endif
    wire [63:0] f_data, g_data, s_data, m_data, w_data;
    wire        f_valid, f_ready, g_valid, g_ready, s_valid, s_ready, m_last, m_valid, m_ready, w_last, w_valid, w_ready, core_rst, error;
    wire [3:0]  state;
    wire [15:0] best;
    wire [1:0]  busy;
    cam_dma #(.KIND(KIND)) u_dma (.clk(clk), .rst(rst), .set(we), .seta(wa), .setd(wd), .ra(ra), .rd(rd),
        .araddr(hp_araddr), .arlen(hp_arlen), .arvalid(hp_arvalid), .arready(hp_arready),
        .rdata(hp_rdata), .rresp(hp_rresp), .rvalid(hp_rvalid), .rready(hp_rready),
        .awaddr(hp_awaddr), .awlen(hp_awlen), .awvalid(hp_awvalid), .awready(hp_awready),
        .wdata(hp_wdata), .wlast(hp_wlast), .wvalid(hp_wvalid), .wready(hp_wready), .bresp(hp_bresp), .bvalid(hp_bvalid), .bready(hp_bready),
        .m_tdata(f_data), .m_tvalid(f_valid), .m_tready(f_ready), .s_tdata(w_data), .s_tlast(w_last), .s_tvalid(w_valid), .s_tready(w_ready),
        .core_rst(core_rst), .core_state(state), .core_class(best), .busy(busy), .error(error));

    // the accelerator sits away from the edge of the processing system: register slices on the way
    reg c_rst, d_rst;
    always @(posedge clk) begin d_rst <= rst || core_rst; c_rst <= d_rst; end
    cam_slice #(64) u_in0 (.clk(clk), .rst(d_rst), .d(f_data), .dv(f_valid), .dr(f_ready), .q(g_data), .qv(g_valid), .qr(g_ready));
    cam_slice #(64) u_in1 (.clk(clk), .rst(d_rst), .d(g_data), .dv(g_valid), .dr(g_ready), .q(s_data), .qv(s_valid), .qr(s_ready));
    cam_slice #(65) u_out (.clk(clk), .rst(d_rst), .d({m_last, m_data}), .dv(m_valid), .dr(m_ready), .q({w_last, w_data}), .qv(w_valid), .qr(w_ready));
`ifdef SERIAL
    cam_serial u_core (.clk(clk), .rst(c_rst), .s_tdata(s_data), .s_tvalid(s_valid), .s_tready(s_ready),
                       .m_tdata(m_data), .m_tvalid(m_valid), .m_tlast(m_last), .m_tready(m_ready), .o_class(best), .o_state(state));
`elsif STREAM
    cam_stream u_core (.clk(clk), .rst(c_rst), .s_tdata(s_data), .s_tvalid(s_valid), .s_tready(s_ready),
                       .m_tdata(m_data), .m_tvalid(m_valid), .m_tlast(m_last), .m_tready(m_ready), .o_class(best), .o_state(state));
`else
    cam_core u_core (.clk(clk), .rst(c_rst), .s_tdata(s_data), .s_tvalid(s_valid), .s_tready(s_ready),
                     .m_tdata(m_data), .m_tvalid(m_valid), .m_tlast(m_last), .m_tready(m_ready), .o_class(best), .o_state(state));
`endif

    // LD0 to LD3 show the class. The two coloured LEDs are bright, so they are on for one clock in sixteen:
    // LD4 green while a picture is in work, LD4 red after a failed transfer, LD5 green blinks with the clock of the logic.
    reg [26:0] beat;
    reg [20:0] glow;                              // keeps a short picture visible
    always @(posedge clk) begin
        beat <= rst ? 27'b0 : beat + 1'b1;
        glow <= rst ? 21'd0 : state != 0 || busy != 0 ? {21{1'b1}} : glow - (glow != 0);
        led  <= best[3:0];
        lamp <= {beat[26], error, glow != 0} & {3{beat[3:0] == 4'd0}};
    end
endmodule

// Register slice with one spare place: full rate, and neither handshake passes through combinationally.
module cam_slice #(parameter W = 64) (
    input  wire         clk, rst,
    input  wire [W-1:0] d, input wire dv, output wire dr,
    output reg  [W-1:0] q, output reg qv, input wire qr
);
    reg [W-1:0] spare;
    reg         full;
    assign dr = !full;
    always @(posedge clk) begin
        if (!full) spare <= d;
        if (!qv || qr) begin
            q    <= full ? spare : d;
            qv   <= full || dv;
            full <= 0;
        end else if (dv) full <= 1;
        if (rst) begin qv <= 0; full <= 0; end
    end
endmodule

// Small queue in look-up tables; the word at its head is always visible.
module cam_fifo #(parameter W = 65, A = 6) (
    input  wire         clk, rst, we, re,
    input  wire [W-1:0] wd,
    output wire [W-1:0] rd,
    output wire         valid,
    output reg  [A:0]   level
);
    (* ram_style = "distributed" *) reg [W-1:0] mem [0:(1<<A)-1];
    reg [A-1:0] wp, rp;
    always @(posedge clk) begin
        if (we) begin mem[wp] <= wd; wp <= wp + 1'b1; end
        if (re) rp <= rp + 1'b1;
        level <= level + we - re;
        if (rst) begin wp <= 0; rp <= 0; level <= 0; end
    end
    assign rd = mem[rp];
    assign valid = level != 0;
endmodule
