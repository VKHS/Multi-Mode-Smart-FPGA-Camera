// The accelerator as a block for a Vivado block design: two AXI streams, a clock, a reset.
// KIND chooses the design: 1 one multiplier, 2 the multi-mode engine, 3 one circuit per layer.
module cam_axis #(parameter KIND = 2) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK", X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axis:m_axis, ASSOCIATED_RESET aresetn" *)
    input  wire        aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST", X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire        aresetn,
    input  wire [63:0] s_axis_tdata,
    input  wire        s_axis_tvalid, s_axis_tlast,
    output wire        s_axis_tready,
    output wire [63:0] m_axis_tdata,
    output wire [7:0]  m_axis_tkeep,
    output wire        m_axis_tvalid, m_axis_tlast,
    input  wire        m_axis_tready,
    output wire [3:0]  led                          // class of the last picture
);
    reg  [1:0]  rst;
    wire [15:0] best;
    wire [3:0]  state;
    always @(posedge aclk) rst <= {rst[0], !aresetn};
    assign m_axis_tkeep = 8'hff;
    assign led = best[3:0];
    generate
        if (KIND == 1) begin : g
            cam_serial u (.clk(aclk), .rst(rst[1]), .s_tdata(s_axis_tdata), .s_tvalid(s_axis_tvalid), .s_tready(s_axis_tready),
                .m_tdata(m_axis_tdata), .m_tvalid(m_axis_tvalid), .m_tlast(m_axis_tlast), .m_tready(m_axis_tready), .o_class(best), .o_state(state));
        end else if (KIND == 3) begin : g
            cam_stream u (.clk(aclk), .rst(rst[1]), .s_tdata(s_axis_tdata), .s_tvalid(s_axis_tvalid), .s_tready(s_axis_tready),
                .m_tdata(m_axis_tdata), .m_tvalid(m_axis_tvalid), .m_tlast(m_axis_tlast), .m_tready(m_axis_tready), .o_class(best), .o_state(state));
        end else begin : g
            cam_core u (.clk(aclk), .rst(rst[1]), .s_tdata(s_axis_tdata), .s_tvalid(s_axis_tvalid), .s_tready(s_axis_tready),
                .m_tdata(m_axis_tdata), .m_tvalid(m_axis_tvalid), .m_tlast(m_axis_tlast), .m_tready(m_axis_tready), .o_class(best), .o_state(state));
        end
    endgenerate
endmodule
