// An accelerator in C++ (hls/) behind the ports of the one in Verilog, for the simulation of the whole overlay with its driver (sim/board.py). It takes a word
// in every clock. When a command END has arrived, the C++ runs and its answer leaves, a word per clock as far as the receiver is ready.
`ifndef HLS_BLOCK
`define HLS_BLOCK cam_core
`endif
module `HLS_BLOCK (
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
    import "DPI-C" function void hls_clear();
    import "DPI-C" function void hls_word(input longint unsigned word);
    import "DPI-C" function int  hls_answer(output longint unsigned word);     // 0 nothing, 1 a word, 3 the last word of an answer

    longint unsigned word;
    int              what;
    assign s_tready = !rst;
    assign o_state  = {3'd0, m_tvalid};
    always @(posedge clk) begin
        if (m_tready) m_tvalid <= 1'b0;
        if (s_tvalid && s_tready) hls_word(s_tdata);
        if (!m_tvalid || m_tready) begin
            what = hls_answer(word);
            if (what != 0) begin
                m_tdata  <= word;
                m_tvalid <= 1'b1;
                m_tlast  <= what[1];
                if (what[1]) o_class <= word[47:32];
            end
        end
        if (rst) begin
            hls_clear();
            m_tvalid <= 1'b0;
            o_class  <= 16'd0;
        end
    end
endmodule
