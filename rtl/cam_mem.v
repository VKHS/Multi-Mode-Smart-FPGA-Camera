// Block memories of the accelerator. One port writes, one port reads, one clock from address to data.

// Feature maps: 2^A words of 16 bytes.
module cam_feature #(parameter A = 13) (
    input  wire         clk,
    input  wire         we,
    input  wire [A-1:0] wa,
    input  wire [127:0] wd,
    input  wire [A-1:0] ra,
    output wire [127:0] q
);
    genvar i;
    generate
        for (i = 0; i < 32; i = i + 1) begin : nibble                    // RAMB36E1 as 8,192 x 4 for A = 13
            (* ram_style = "block" *) reg [3:0] mem [0:(1<<A)-1];
            reg [3:0] r;
            always @(posedge clk) begin
                if (we) mem[wa] <= wd[4*i +: 4];
                r <= mem[ra];
            end
            assign q[4*i +: 4] = r;
        end
    endgenerate
endmodule

// Tables: rows of W words of 64 bits, written word by word. Every word lies in two memories of 32 bits: 512 x 32 is a RAMB18E1, 1,024 x 32 a RAMB36E1.
// One memory of 64 bits for the small tables would take the same space, but Yosys 0.33 connects the upper four parity inputs of a 72-bit memory to the
// lower ones, so two bits of every word would be lost. The test of the bitstream (sim/test_bitstream.py) has found it.
module cam_table #(parameter A = 9, parameter W = 6, parameter LATE = 0) (
    input  wire            clk,
    input  wire            we,
    input  wire [A-1:0]    wa,
    input  wire [3:0]      beat,
    input  wire [63:0]     wd,
    input  wire [A-1:0]    ra,
    output wire [W*64-1:0] q
);
    genvar i, j;
    wire [W-1:0] en;
    wire [A-1:0] to;
    wire [63:0]  data;
    generate
        for (i = 0; i < W; i = i + 1) begin : word
            for (j = 0; j < 2; j = j + 1) begin : part
                (* ram_style = "block" *) reg [31:0] mem [0:(1<<A)-1];
                reg [31:0] r;
                always @(posedge clk) begin
                    if (en[i]) mem[to] <= data[32*j +: 32];
                    r <= mem[ra];
                end
                assign q[i*64 + 32*j +: 32] = r;
            end
        end
        if (LATE) begin : late                                          // a stop on the way to memories that lie far away
            reg [W-1:0] e;
            reg [A-1:0] t;
            reg [63:0]  d;
            integer k;
            always @(posedge clk) begin
                for (k = 0; k < W; k = k + 1) e[k] <= we && beat == k;
                t <= wa;
                d <= wd;
            end
            assign en = e, to = t, data = d;
        end else begin : direct
            for (i = 0; i < W; i = i + 1) begin : pick
                assign en[i] = we && beat == i;
            end
            assign to = wa, data = wd;
        end
    endgenerate
endmodule

// Pointwise weights: rows of 8 inputs x 16 outputs. Input i of a row is read with address i, which comes i clocks after address 0.
module cam_weights #(parameter A = 11) (
    input  wire             clk,
    input  wire             we,
    input  wire [A-1:0]     wa,
    input  wire [3:0]       beat,
    input  wire [63:0]      wd,
    input  wire [8*A-1:0]   ra,
    output wire [1023:0]    q                                            // byte 16 i + o
);
    genvar i, j;
    generate
        for (i = 0; i < 8; i = i + 1) begin : in
            for (j = 0; j < 8; j = j + 1) begin : out                    // RAMB36E1 as 2,048 x 16: the weights of two neighbouring outputs
                (* ram_style = "block" *) reg [15:0] mem [0:(1<<A)-1];
                reg [15:0] r;
                always @(posedge clk) begin
                    if (we && beat == 2*i + j/4) mem[wa] <= wd[16*(j%4) +: 16];
                    r <= mem[ra[i*A +: A]];
                end
                assign q[(16*i + 2*j)*8 +: 16] = r;
            end
        end
    endgenerate
endmodule
