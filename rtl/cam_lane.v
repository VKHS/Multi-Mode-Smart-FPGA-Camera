// One step from a sum to the next activation:  y = clamp(((a + b) * m) >> (17 + s), 0, 255).
// The offset b contains the half of the rounding, so one DSP48E1 (pre-adder and multiplier) and a shifter are all. y follows the inputs by seven clocks.
module cam_lane (
    input  wire               clk,
    input  wire signed [24:0] a, b,
    input  wire [16:0]        m,
    input  wire [3:0]         s,
    output reg  [7:0]         y
);
    reg signed [24:0] a1, b1, d;
    reg signed [17:0] m1, m2;
    reg signed [42:0] q;                         // exactly the bits of a 25 x 18 bit product
    reg signed [47:0] p;
    reg [3:0]  s1, s2, s3, s4;
    reg [24:0] u;
    reg [1:0]  s5;
    reg [7:0]  v;
    reg        n5, n6, over;
    wire [24:0] w = u >> s5;
    always @(posedge clk) begin
        a1 <= a;       b1 <= b;   m1 <= {1'b0, m};   s1 <= s;
        d  <= a1 + b1;            m2 <= m1;          s2 <= s1;
        q  <= d * m2;                                s3 <= s2;
        p  <= q;                                     s4 <= s3;
        u  <= p[41:17] >> {s4[3:2], 2'b00};          s5 <= s4[1:0];   n5 <= p[42];
        v  <= w[7:0];             over <= |w[24:8];  n6 <= n5;
        y  <= n6 ? 8'd0 : over ? 8'd255 : v;
    end
endmodule
