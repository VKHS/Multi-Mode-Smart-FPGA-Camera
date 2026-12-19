// Reads the stream: fills the tables, unpacks pictures, starts the layers, sends the answers (the words are described in camnet/program.py).
// The same module serves the multi-mode engine (cam_core.v) and the engine with one multiplier (cam_serial.v).
//
// A profile is nothing but a list of commands. Width, input size, number of layers, bits of the weights: all of it is in the words that arrive with the
// picture, so changing the mode costs no clock at all.
module cam_control #(parameter FA = 13, parameter WA = 11) (
    input  wire          clk, rst,
    input  wire [63:0]   s_tdata,
    input  wire          s_tvalid,
    output wire          s_tready,
    output reg  [63:0]   m_tdata,
    output reg           m_tvalid, m_tlast,
    input  wire          m_tready,
    output reg  [15:0]   o_class,                // best class of the last picture
    output wire [3:0]    o_state,
    // the layer, valid from go to the next command
    output reg           go, dw, s2, bcast, pool, w4, odd, dwonly, half,
    output reg  [4:0]    gi,
    output reg  [3:0]    gn,
    output reg  [7:0]    steps, ho, wp, hi,
    output reg  [FA-1:0] inb, outb, stride,
    output reg  [15:0]   offset, pairs,
    output reg  [WA-1:0] wb, ws,
    output reg  [9:0]    dwb,
    output reg  [8:0]    cb, dcb,
    input  wire          done,                   // the last result of the layer is on its way to the memory, or the last class is found
    // tables: one word per clock. we: pointwise weights, depthwise weights, pointwise constants, depthwise constants
    output reg  [63:0]   ld,
    output reg  [3:0]    lwe, ldb,
    output reg  [10:0]   ldr,
    // pictures: memory words, written in order from the address in wptr
    output reg           iwe,
    output wire [127:0]  iwd,
    output wire          start,                  // a command begins: s_tdata[16 +: FA] is the address
    // plain reading of the feature memory
    output wire          reading,
    output reg  [FA-1:0] rda,
    input  wire [127:0]  fq,
    // sums of the classes
    input  wire          evalid,
    input  wire [63:0]   edata,
    output wire          eready,
    input  wire [15:0]   best
);
    localparam HEAD = 4'd0, LOAD = 4'd1, IMAGE = 4'd2, RUN1 = 4'd3, RUN2 = 4'd4, RUN3 = 4'd5, WORK = 4'd6, READ = 4'd7, STOP = 4'd8, SETUP = 4'd9, FLUSH = 4'd10;
    reg [3:0] state;
    assign o_state = state;
    wire beat = s_tvalid && s_tready;
    assign start   = beat && state == HEAD;
    assign reading = state == READ;

    // ------------------------------------------------------------------ tables: one word per clock, registered once on the way to the memories
    reg [1:0]  memory, format;
    reg [3:0]  step;
    reg [10:0] row;
    reg [23:0] count;
    wire [3:0] beats = memory == 0 ? 4'd15 : memory == 1 ? 4'd2 : 4'd5;

    // ------------------------------------------------------------------ pictures: 64 bits in, pairs of pixels out
    reg  [47:0]  rest;
    reg  [63:0]  word;
    reg  [1:0]   ph;
    reg  [47:0]  rgb;
    wire         need = format == 2'd1 ? ph != 2'd3 : format == 2'd0 ? ph == 2'd0 : 1'b1;
    wire         put  = state == IMAGE && (beat || !need) && !(format == 2'd2 && !ph[0]);
    reg  [1:0]   ifmt;
    reg  [15:0]  grey;
    reg  [127:0] plain;
    always @(*)
        case (ph)
            2'd0:    rgb = s_tdata[47:0];
            2'd1:    rgb = {s_tdata[31:0], rest[15:0]};
            2'd2:    rgb = {s_tdata[15:0], rest[31:0]};
            default: rgb = rest;
        endcase
    reg [47:0] pair;
    function [63:0] eight(input [23:0] p);        // red is the lowest byte: R G B R G B R G
        eight = {p[15:0], p, p};
    endfunction
    assign iwd = ifmt == 2'd1 ? {eight(pair[47:24]), eight(pair[23:0])} : ifmt == 2'd0 ? {{8{grey[15:8]}}, {8{grey[7:0]}}} : plain;

    // ------------------------------------------------------------------ commands
    reg [2:0]   rs;
    reg [127:0] rq;
    reg [31:0]  clocks;
    reg         busy;
    wire        slot = !m_tvalid || m_tready;    // the output register can take a word
    assign eready = slot && (state == WORK || state == FLUSH);
    assign s_tready = !rst && (state == HEAD || state == LOAD || state == RUN1 || state == RUN2 || state == RUN3 || (state == IMAGE && need));
    always @(posedge clk) begin
        go  <= 1'b0;
        lwe <= 4'd0;
        iwe <= put;
        ifmt  <= format;
        pair  <= rgb;
        grey  <= ph == 2'd0 ? s_tdata[15:0] : word[15:0];
        plain <= {s_tdata, word};
        if (m_tready) m_tvalid <= 1'b0;
        if (beat) busy <= 1'b1;
        clocks <= busy ? clocks + 32'd1 : 32'd1;
        ld  <= s_tdata;
        ldb <= step;
        ldr <= row;
        case (state)
            HEAD: if (beat) begin
                memory <= s_tdata[5:4];
                format <= s_tdata[5:4];
                row    <= s_tdata[26:16];
                rda    <= s_tdata[16 +: FA];
                step   <= 4'd0;
                ph     <= 2'd0;
                rs     <= 3'd0;
                count  <= s_tdata[3:0] == 4'd1 ? s_tdata[55:32] : {8'd0, s_tdata[47:32]};
                {half, dwonly, odd, w4, pool, bcast, s2, dw} <= s_tdata[11:4];
                gi     <= s_tdata[16:12];
                gn     <= s_tdata[20:17];
                steps  <= s_tdata[28:21];
                ho     <= s_tdata[36:29];
                wp     <= s_tdata[44:37];
                hi     <= s_tdata[52:45];
                case (s_tdata[3:0])
                    4'd1: state <= LOAD;
                    4'd2: state <= IMAGE;
                    4'd3: state <= RUN1;
                    4'd4: state <= READ;
                    4'd5: state <= STOP;
                    default: state <= HEAD;       // anything else is skipped
                endcase
            end
            LOAD: if (beat) begin
                lwe[memory] <= 1'b1;
                step  <= step == beats ? 4'd0 : step + 4'd1;
                if (step == beats) row <= row + 11'd1;
                count <= count - 24'd1;
                if (count == 24'd1) state <= HEAD;
            end
            IMAGE: if (beat || !need) begin
                ph <= ph + 2'd1;
                if (ph == 2'd0) word <= format == 2'd0 ? {16'd0, s_tdata[63:16]} : s_tdata;
                else            word <= format == 2'd0 ? {16'd0, word[63:16]} : s_tdata;
                rest <= ph == 2'd0 ? {32'd0, s_tdata[63:48]} : ph == 2'd1 ? {16'd0, s_tdata[63:32]} : s_tdata[63:16];
                if (put) begin
                    count <= count - 24'd1;
                    if (count == 24'd1) state <= HEAD;
                end
            end
            RUN1: if (beat) begin
                inb    <= s_tdata[0 +: FA];
                outb   <= s_tdata[16 +: FA];
                stride <= s_tdata[32 +: FA];
                offset <= s_tdata[63:48];
                state  <= RUN2;
            end
            RUN2: if (beat) begin
                wb    <= s_tdata[0 +: WA];
                ws    <= s_tdata[16 +: WA];
                dwb   <= s_tdata[41:32];
                state <= RUN3;
            end
            RUN3: if (beat) begin
                cb    <= s_tdata[8:0];
                dcb   <= s_tdata[24:16];
                pairs <= s_tdata[47:32];
                state <= SETUP;
            end
            SETUP: begin                          // the decoded fields settle
                go    <= rs == 3'd1;
                rs    <= rs + 3'd1;
                if (rs == 3'd2) state <= WORK;
            end
            WORK: begin
                if (evalid && slot) begin
                    m_tdata  <= edata;
                    m_tvalid <= 1'b1;
                    m_tlast  <= 1'b0;
                end
                if (done) state <= pool ? FLUSH : HEAD;
            end
            FLUSH: begin                          // the last sums leave
                if (evalid && slot) begin
                    m_tdata  <= edata;
                    m_tvalid <= 1'b1;
                    m_tlast  <= 1'b0;
                end
                if (!evalid) state <= HEAD;
            end
            READ: begin                           // address, two clocks of the memory, two words
                rs <= rs + 3'd1;
                case (rs)
                    3'd2: rq <= fq;
                    3'd3, 3'd4:
                        if (slot) begin
                            m_tdata  <= rs[0] ? rq[63:0] : rq[127:64];
                            m_tvalid <= 1'b1;
                            m_tlast  <= 1'b0;
                            if (!rs[0]) begin
                                rs    <= 3'd0;
                                rda   <= rda + 1'b1;
                                count <= count - 24'd1;
                                if (count == 24'd1) state <= HEAD;
                            end
                        end else rs <= rs;
                    default: ;
                endcase
            end
            STOP: if (slot) begin
                m_tdata  <= {16'd0, best, clocks};
                m_tvalid <= 1'b1;
                m_tlast  <= 1'b1;
                o_class  <= best;
                busy     <= 1'b0;
                state    <= HEAD;
            end
            default: state <= HEAD;
        endcase
        if (rst) begin
            state    <= HEAD;
            m_tvalid <= 1'b0;
            busy     <= 1'b0;
            iwe      <= 1'b0;
            o_class  <= 16'd0;
        end
    end
endmodule
