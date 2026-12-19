// N products for one output channel and two pixels at once, in N cascaded DSP48E1 slices.
//
// Both pixels meet the same weight, so one slice computes two products: (x1 * 2^16 + x0) * w. The running sum
//     P = S1 * 2^16 + S0,    S0 = sum of x0 w,    S1 = sum of x1 w
// travels from slice to slice without leaving the column. S0 needs up to 19 bits and runs into the field of S1, so the upper part of P is
// S1 + k with k = floor(S0 / 2^16), a number from -4 to 3. Six look-up tables per product compute S1 modulo 8 beside the column, and
//     k = (P >> 16) - S1 (modulo 8)
// gives both sums exactly. Without this step the column would have to be cut after every slice, or every pixel would need its own multipliers.
//
// Input i (w, x0, x1) enters i clocks after input 0. s0 and s1 follow input 0 by N + 4 clocks.
module cam_chain #(parameter N = 8) (
    input  wire               clk,
    input  wire [N*8-1:0]     w, x0, x1,
    output reg signed [18:0]  s0, s1
);
    wire [(N+1)*48-1:0] p;
    wire [(N+1)*3-1:0]  c;
    assign p[47:0] = 48'd0;
    assign c[2:0]  = 3'd0;
    genvar i;
    generate
        for (i = 0; i < N; i = i + 1) begin : stage
            reg signed [24:0] a;
            reg signed [7:0]  b;
            reg signed [32:0] m;                 // exactly the bits of a 25 x 8 bit product
            reg signed [47:0] s;
            wire signed [47:0] above = p[48*i +: 48];
            always @(posedge clk) begin
                a <= {1'b0, x1[8*i +: 8], 8'd0, x0[8*i +: 8]};
                b <= w[8*i +: 8];
                m <= a * b;
            end
            if (i == 0) begin : first
                always @(posedge clk) s <= m;
            end else begin : next
                always @(posedge clk) s <= m + above;
            end
            assign p[48*(i+1) +: 48] = s;
            // the product of x1 and w once more, modulo 8: three look-up tables, and three for the sum
            wire [2:0] u = x1[8*i +: 3], v = w[8*i +: 3];
            reg  [2:0] t, r;
            always @(posedge clk) begin
                t[0] <= u[0] & v[0];
                t[1] <= (u[1] & v[0]) ^ (u[0] & v[1]);
                t[2] <= (u[2] & v[0]) ^ (u[1] & v[1]) ^ (u[0] & v[2]) ^ (u[1] & v[0] & u[0] & v[1]);
                r    <= c[3*i +: 3] + t;
            end
            assign c[3*(i+1) +: 3] = r;
        end
    endgenerate
    wire [47:0] sum = p[48*N +: 48];
    reg  [2:0]         c1;
    reg  signed [2:0]  k;
    reg  [15:0]        lo;
    reg  signed [18:0] hi;
    always @(posedge clk) begin
        c1 <= c[3*N +: 3];
        k  <= sum[18:16] - c1;
        lo <= sum[15:0];
        hi <= sum[34:16];
        s0 <= {k, lo};
        s1 <= hi - k;
    end
endmodule
