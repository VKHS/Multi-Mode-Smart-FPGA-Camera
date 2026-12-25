// A test bench in plain Verilog-2001 for any simulator: real pictures through one of the three accelerators, every word of the answers compared.
//
//   iverilog -g2005 -s tb_smartcam -o build/sim rtl/*.v tb/tb_smartcam.v && vvp build/sim
//   xvlog rtl/*.v tb/tb_smartcam.v && xelab tb_smartcam -s sim && xsim sim -R
//   vlog rtl/*.v tb/tb_smartcam.v && vsim -c tb_smartcam -do "run -all; quit"
//   and Verilator 5: --binary -Wno-fatal --top-module tb_smartcam rtl/*.v tb/tb_smartcam.v, then ./obj_dir/Vtb_smartcam
//
// All of them from the top folder of the repository. Which accelerator: define SERIAL or STREAM; without a definition it is the multi-mode engine.
// Which words: +in=<file> +out=<file>, by default tb/vectors/mnist. +gaps lets sender and receiver pause at random. +vcd writes the waves of the ports.
//
// tb/vectors/<name>_in.hex    first line: how many words follow; then the words for the accelerator (camnet/program.py)
// tb/vectors/<name>_out.hex   first line: how many; then 65 bits per word, the highest one marks the last word of an answer
// The files come from sim/test_plain.py, with the picture and the right answers from the NumPy reference.
`timescale 1ns / 1ps
`ifdef SERIAL
`define DESIGN cam_serial
`define NAME "mnist_serial"
`elsif STREAM
`define DESIGN cam_stream
`define NAME "mnist_stream"
`else
`define DESIGN cam_core
`define NAME "mnist"
`endif

module tb_smartcam;
    localparam MOST = 65536;
    reg         clk = 1'b0, rst = 1'b1;
    reg  [63:0] in  [0:MOST-1];
    reg  [64:0] out [0:MOST-1];
    reg  [63:0] s_tdata;
    reg         s_tvalid = 1'b0;
    wire        s_tready;
    wire [63:0] m_tdata;
    wire        m_tvalid, m_tlast;
    reg         m_tready = 1'b0;
    wire [15:0] o_class;
    wire [3:0]  o_state;
    `DESIGN dut (.clk(clk), .rst(rst), .s_tdata(s_tdata), .s_tvalid(s_tvalid), .s_tready(s_tready), .m_tdata(m_tdata), .m_tvalid(m_tvalid), .m_tlast(m_tlast),
                 .m_tready(m_tready), .o_class(o_class), .o_state(o_state));

    reg [8*256-1:0] file_in, file_out;
    integer         words_in, words_out, sent, got, wrong, answers, clocks, idle, seed;
    reg             gaps;

    always #5 clk = !clk;                                            // 100 MHz

    initial begin
        if (!$value$plusargs("in=%s", file_in))   file_in  = {"tb/vectors/", `NAME, "_in.hex"};
        if (!$value$plusargs("out=%s", file_out)) file_out = {"tb/vectors/", `NAME, "_out.hex"};
        gaps = $test$plusargs("gaps");
        if ($test$plusargs("vcd")) begin
            $dumpfile("tb_smartcam.vcd");
            $dumpvars(1, dut);
        end
        $readmemh(file_in, in);
        $readmemh(file_out, out);
        words_in  = in[0];
        words_out = out[0][31:0];
        sent = 0;   got = 0;   wrong = 0;   answers = 0;   clocks = 0;   idle = 0;   seed = 1;
        $display("%0d words in, %0d words expected", words_in, words_out);
        repeat (4) @(posedge clk);
        #1 rst = 1'b0;
    end

    // Values change shortly after the clock edge, so every simulator sees the same.
    always @(posedge clk) begin
        clocks <= clocks + 1;
        idle   <= m_tvalid ? 0 : idle + 1;
        if (!rst) begin
            if (s_tvalid && s_tready) sent = sent + 1;
            if (m_tvalid && m_tready) begin
                got = got + 1;
                // the last word of an answer: best class in bits 47:32, clocks below, which depend on the pauses
                if (m_tlast !== out[got][64] || m_tdata[63:32] !== out[got][63:32] || ((!m_tlast || !gaps) && m_tdata[31:0] !== out[got][31:0])) begin
                    wrong = wrong + 1;
                    if (wrong < 10) $display("word %0d: %b %h, expected %b %h", got, m_tlast, m_tdata, out[got][64], out[got][63:0]);
                end
                if (m_tlast) begin
                    answers = answers + 1;
                    $display("answer %0d: class %0d, %0d clocks", answers, m_tdata[47:32], m_tdata[31:0]);
                end
            end
            if (got == words_out) begin
                if (wrong == 0) $display("PASS: %0d words equal, %0d answers, %0d clocks in all", got, answers, clocks);
                else            $display("FAIL: %0d of %0d words differ", wrong, got);
                $finish;
            end
            if (idle > 40000000) begin
                $display("FAIL: nothing comes any more after %0d words", got);
                $finish;
            end
        end
        s_tvalid <= #1 !rst && sent < words_in && (!gaps || (s_tvalid && !s_tready) || $random(seed) % 3 != 0);
        s_tdata  <= #1 in[sent + 1];
        m_tready <= #1 !rst && (!gaps || $random(seed) % 4 != 0);
    end
endmodule
