// Written by camnet/streaming.py: fashion, profile w25_r32, 1089 clocks per picture. Do not edit.
module cam_stream_net (
    input  wire clk, rst,
    input  wire [7:0] p, input wire pv, output wire pr,
    output wire [63:0] edata, output wire evalid, input wire eready,
    output wire [15:0] best, output wire done
);
    // layer 1: 8 -> 8 channels, 32 x 32 -> 32 x 32, 72 + 64 multipliers
    wire [71:0] a0;  wire av0, ar0;
    st_window #(.N(32), .W(8), .S(1), .C(6), .Q(0)) u_window0 (.clk(clk), .rst(rst), .d(p), .dv(pv), .dr(pr), .q(a0), .qv(av0), .qr(ar0));
    wire [31:0] b0;  wire bv0, br0;
    st_layer #(.DEPTHWISE(1), .SHARED(1), .FOLDED(0), .P(8), .F(1), .I(9), .G(1), .AI(8), .AO(4), .WB(4), .SB(16), .XW(72),
        .WEIGHTS(288'h3f34ed73f971af235e2295e952a72f361d13dca7fd00e961954d010b9fbe0120091f9e1f),
        .CONSTANTS(384'h233a1dfff9301ed20fffff851eb4f60001c227c1640002fa1f804a00014e1a72460001901a22d40001791a0d0400029b)) u_depth0 (.clk(clk), .rst(rst), .x(a0), .xv(av0), .xr(ar0), .y(b0), .yv(bv0), .yr(br0));
    wire [31:0] c0;  wire cv0, cr0;
    st_layer #(.DEPTHWISE(0), .QA(6), .P(8), .F(1), .I(8), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(32),
        .WEIGHTS(256'hc691f70df1c5921ced40f0671d2159f2f19a3343f10c30714d4009d253efc7f0),
        .CONSTANTS(384'he2bea0000440f7fea00003a0b5201ffffdf0a87fc00001c0aad3800000d0b4a2bfffffb0a879a0000230a2129fffff8)) u_point0 (.clk(clk), .rst(rst), .x(b0), .xv(bv0), .xr(br0), .y(c0), .yv(cv0), .yr(cr0));
    // layer 2: 8 -> 8 channels, 32 x 32 -> 16 x 16, 18 + 16 multipliers
    wire [287:0] a1;  wire av1, ar1;
    st_window #(.N(32), .W(32), .S(2), .C(6), .Q(4)) u_window1 (.clk(clk), .rst(rst), .d(c0), .dv(cv0), .dr(cr0), .q(a1), .qv(av1), .qr(ar1));
    wire [31:0] b1;  wire bv1, br1;
    st_layer #(.DEPTHWISE(1), .SHARED(0), .FOLDED(0), .P(2), .F(4), .I(9), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(288),
        .WEIGHTS(288'hc31943b22a9d100474caec9bfcff17ef70d1be29e0dbf41b61941bf7cf7a03c1ebfd932b),
        .CONSTANTS(384'ha49a40000090a72c40000050e825e0000950e87a20000130ef7b20000770698b20000010f4c39fffffe0f40e000004c)) u_depth1 (.clk(clk), .rst(rst), .x(a1), .xv(av1), .xr(ar1), .y(b1), .yv(bv1), .yr(br1));
    wire [31:0] c1;  wire cv1, cr1;
    st_layer #(.DEPTHWISE(0), .QA(4), .P(2), .F(4), .I(8), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(32),
        .WEIGHTS(256'h7000006f50a74f622ee2b71ae39a00c4c7ed41c1feab7ff30615f20921912111),
        .CONSTANTS(384'haa7540000050e662c0000190ea5d600004b0eecd20000610f3d780000230a76960000190ff41dfffffc0a49a6000026)) u_point1 (.clk(clk), .rst(rst), .x(b1), .xv(bv1), .xr(br1), .y(c1), .yv(cv1), .yr(cr1));
    // layer 3: 8 -> 16 channels, 16 x 16 -> 16 x 16, 18 + 32 multipliers
    wire [71:0] a2;  wire av2, ar2;
    st_fold #(.N(16), .C(8), .P(2), .A(4)) u_window2 (.clk(clk), .rst(rst), .d(c1), .dv(cv1), .dr(cr1), .q(a2), .qv(av2), .qr(ar2));
    wire [31:0] b2;  wire bv2, br2;
    st_layer #(.DEPTHWISE(1), .SHARED(0), .FOLDED(1), .P(2), .F(4), .I(9), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(72),
        .WEIGHTS(288'h1f9edcff4f02bf7df534a576509fbcff2374f63146d9d926592259f7261521d717d54d36),
        .CONSTANTS(384'ha49080000380fe84c0000020ef9f20000070a5145ffffff0f8b5bffffef0aa1b5ffffff0ae67bffffe813966800000d)) u_depth2 (.clk(clk), .rst(rst), .x(a2), .xv(av2), .xr(ar2), .y(b2), .yv(bv2), .yr(br2));
    wire [63:0] c2;  wire cv2, cr2;
    st_layer #(.DEPTHWISE(0), .QA(6), .P(4), .F(4), .I(8), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(32),
        .WEIGHTS(512'h4394efd6ff2704e00f7e3736fc7150d9fd69fd39c7fdf40fcb9b7be79b4d221323c9f13ec5999a39179dcfd66e2765fcc12d9f320eff63703cb3203929c050fb),
        .CONSTANTS(768'hf5a23ffffde0b0867ffffe70a0749ffffaf0f8e61ffffef0edad00000690a411800002a0edf93fffff30a71b5fffffd0a59000000350f2b5e00005d0ee22c0000270a5cc9ffffdc0b3b740000110a9ed7fffffd0acea600002c0a5788000025)) u_point2 (.clk(clk), .rst(rst), .x(b2), .xv(bv2), .xr(br2), .y(c2), .yv(cv2), .yr(cr2));
    // layer 4: 16 -> 16 channels, 16 x 16 -> 8 x 8, 9 + 16 multipliers
    wire [575:0] a3;  wire av3, ar3;
    st_window #(.N(16), .W(64), .S(2), .C(5), .Q(4)) u_window3 (.clk(clk), .rst(rst), .d(c2), .dv(cv2), .dr(cr2), .q(a3), .qv(av3), .qr(ar3));
    wire [63:0] b3;  wire bv3, br3;
    st_layer #(.DEPTHWISE(1), .SHARED(0), .FOLDED(0), .P(1), .F(16), .I(9), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(576),
        .WEIGHTS(576'h132354773fdca99999eacd990dc24147647630e1ffb9cd9cdbd02265f775f35e234674672992bbcdf241475265ecec9bddd9c2b9dfcb5535731409b0badfbc111674465035e259b0),
        .CONSTANTS(768'h1377120000071302c60000b80e0ec60000a70e402dfffffc0ec1a80000800fd9f40000540f74f5fffff31378120000140e4d90000079135063fffffb0e115e0000f40e33c8000082129c33fffffd1327e400010912a3e9fffff40faeb5fffff5)) u_depth3 (.clk(clk), .rst(rst), .x(a3), .xv(av3), .xr(ar3), .y(b3), .yv(bv3), .yr(br3));
    wire [63:0] c3;  wire cv3, cr3;
    st_layer #(.DEPTHWISE(0), .QA(4), .P(1), .F(16), .I(16), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(64),
        .WEIGHTS(1024'h2fee2b21d5c7e121e0fb64fdc370f1744abb10d21e93990d91bf7d490932a6d7ebcd4c30fd6fa99efeb1e90ff5032792efd9ffb2392f2144611e2d7ee9e49a55929a5cfcaa0e29ecdf3f10dc03411f70c3a9dff193e0227d232e734e0d4c4f63d31d0011fae17002d715bed2a3671ff3e744c30bc133ba30cffad090e412003c),
        .CONSTANTS(768'hea4e200002d0e0d91ffffdf0eee0e0000c50ecf3c0000050e39f40000bd1350780000a80f627000003d0e88c20000590e189e00010c0ee80e0000000e848c00006b0f1061ffff9e0a08220000120e1737fffffd0ebaec0000230e9fce00005a)) u_point3 (.clk(clk), .rst(rst), .x(b3), .xv(bv3), .xr(br3), .y(c3), .yv(cv3), .yr(cr3));
    // layer 5: 16 -> 32 channels, 8 x 8 -> 8 x 8, 9 + 32 multipliers
    wire [35:0] a4;  wire av4, ar4;
    st_fold #(.N(8), .C(16), .P(1), .A(4)) u_window4 (.clk(clk), .rst(rst), .d(c3), .dv(cv3), .dr(cr3), .q(a4), .qv(av4), .qr(ar4));
    wire [63:0] b4;  wire bv4, br4;
    st_layer #(.DEPTHWISE(1), .SHARED(0), .FOLDED(1), .P(1), .F(16), .I(9), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(36),
        .WEIGHTS(576'hc71f74d7612dd4e07dce9149e091ff1ff750f116267027c07d072e3c946f3664c67fca0c765cfbcee6523519cb0fed6c9c900e72d3d0717010afb99f22b12e929eff3037217f5f13),
        .CONSTANTS(768'h13aab7ffff930ab2e9fffffd0e5c2800008c0a0583ffffe90e343e0000070ef6bdffffb70e2a45ffffe60a20d600000c0e21b000002c0e0e7800001c0ebf9800008a0afe95ffffee0f96740000120f845a00004f0a158c0000490f29a5ffff91)) u_depth4 (.clk(clk), .rst(rst), .x(a4), .xv(av4), .xr(ar4), .y(b4), .yv(bv4), .yr(br4));
    wire [127:0] c4;  wire cv4, cr4;
    st_layer #(.DEPTHWISE(0), .QA(4), .P(2), .F(16), .I(16), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(64),
        .WEIGHTS(2048'h44242fff1274f41d13d700c2357acdfa11b2e7df0151d7d95d9ef094d4010efcff13eef1932ffcd7a347b37ff5122114c667e76ded0af62671bf16ee1d01e10652b7d521d211494be3b17be00c41ecda35eee54437d7ff3912e0efd074b10eed9ee27dff371f22c00b4f17ec2eed302edbc60ed2e77c0ac00055deb0d24f737cdd49d54f372f74a33ad9f26f145c1dfb2cfa7d6c7e9c624c34eb92e21db1ccf303ff922d00e2b1d915f401e5e9103ffa4d4f90f00c90337de00ea1eed921d20a3cfbff7b9754032719d1a1ed52af294dd14c0ac3610673e160decfdf906fbc9a740fb50139e1eed1f307e5100e37012ed1bebff2faee51750e3e271c05111301),
        .CONSTANTS(1536'hff2e9ffff9e0a029bffffde0f351000001f0a1a2c00002b0a36d00000470eb8bdffff7b0e9ea9ffff890fc98dffffe30ec617fffff80f8d280000160a2a23ffffd10fcaac0000010ff89fffffcd0a5d37ffffdf0eee93ffffed0fb2bdffffb50edd4fffffed0a192a00000e0fae01fffffe0e3c7e0000960a36fe00004d0aff31fffff80f4907fffff50fd13a00005d0f411dffffc40f8e5e0000380a15e1ffffee0a361a0000790e7d9e00003d0b1623ffffc60f6df00000360aca3dffffc8)) u_point4 (.clk(clk), .rst(rst), .x(b4), .xv(bv4), .xr(br4), .y(c4), .yv(cv4), .yr(cr4));
    // layer 6: 32 -> 32 channels, 8 x 8 -> 8 x 8, 18 + 64 multipliers
    wire [71:0] a5;  wire av5, ar5;
    st_fold #(.N(8), .C(32), .P(2), .A(4)) u_window5 (.clk(clk), .rst(rst), .d(c4), .dv(cv4), .dr(cr4), .q(a5), .qv(av5), .qr(ar5));
    wire [127:0] b5;  wire bv5, br5;
    st_layer #(.DEPTHWISE(1), .SHARED(0), .FOLDED(1), .P(2), .F(16), .I(9), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(72),
        .WEIGHTS(1152'hb03924a30cdfcedcd90de4fa309f55263755bb9ccdd10cf542672773977c3f9637dce43335752422f4272f26374d0aca9ca535647747beac0c90910cc9acbe206513627fdb9bd99246755503262664742420ccc99abcbe777cc95474542009bfdd0eeea16247207fd9201e9b5076f270e367444052999cc9ff0eeecce9cb336231ba9999bdeeddb0400e70b62b30b0f9),
        .CONSTANTS(1536'hb2621fffffc0a1aa000003b0a192c0000410f5b6fffffb30e921c0000800a67900000000fe547ffffd50a52e3ffffe40f4b27ffffc10f9e7fffffba0ecca80000670fd135ffffd10a7f8a0000410ede100000590a467dffffd80e392800008313c7cbffff81135149ffff820e3e760000770b0717ffffff0f3e4dffffb30aca760000240f29f5ffffdf0f4bc00000520fde3fffffdf0eb9affffff10e1d2c00009d0e6a5e00006f0ad0fdffffee0ec48c0000570b79e9fffffa0f9147fffffd)) u_depth5 (.clk(clk), .rst(rst), .x(a5), .xv(av5), .xr(ar5), .y(b5), .yv(bv5), .yr(br5));
    wire [127:0] c5;  wire cv5, cr5;
    st_layer #(.DEPTHWISE(0), .QA(4), .P(2), .F(16), .I(32), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(128),
        .WEIGHTS(4096'h35d4e909a5fe2137016b53460c1d713c012311d204276e1fce0c2ee04f2d42f03d3f12e94ab7a19d3010000e403d5e3db3f1e2fb0c11242154af13d149c32ecc10f09f61311b2d02cc9d3000ddf21011fe5392240dcf45ed27c624c0d4ef92eefd0ef44ebe11cb36afe0245003bbdd71ce1d0dc4f0172070dcf13330d50ee2f4f1d30cdf06de60ed0f7dad23161c320fff012209eff44e97b7d4dec4feff611e05e3f35b35e02d2569309d7fbb2f0a07ff0d9c273f2b0f30c2045200c2e5a6f12c4d5ce00cf295b402f1d220e7fcd23f2329dd1e7eab4fb1d5fd2d722ef90a4ef5f5294be7f049db722bbe23e4e27d04d00e29b31e3ef37f6512f27ff14020e05a54ed124da0a127c422a10bae1eb30ff1f2190dd00e2fd153eefe312d037013074ee3ff15c90a61921d90e3c4e9b3e021203fd33e9b16cefb5f9c70e33b1f1ef01c3d101db992ff01d4f12dd3fed211f1210994f107f32cff40ddf703125001126597d31c9e51c3b4932fcc993991a9ccac9021dd23396e9cdc71f30c0424143b172e591b923065104cff3ecedc0d1f6232ad044eaef2e2e0d1cbed907affeeffd1ee1febfee15e35d1df0cc913f2dedc1b49e22c41ad5fd9d30ecfd05b43d53f2fcef02af4b2712eefed09af51dcf13d1df27420ed210e15224550062c9013ebe04c1d14f9a1beef94f2d410aaf6e4d4ef0264123f1b1f2d5255e200f590f7),
        .CONSTANTS(1536'he740fffffbb0eccfdffffc40a12840000310ff7da00000b0a53be0000320ef2a3fffffc0a62940000460f1f17ffffe00eb5afffffe00ffd43fffffa0f99e7ffffe30f36200000020a4e45fffffa0f55d40000340e3339fffff00fd095ffffae0a08880000390aa96fffffe70ec6780000360e43b7fffffb0fc59e00004f0a39bbffffca0eb0880000540a6cfc0000390f25d20000170f136600003d0a0d220000440f573200002b0a1ff000003c0f663bffffcf0fca8200006f0fef89ffffc0)) u_point5 (.clk(clk), .rst(rst), .x(b5), .xv(bv5), .xr(br5), .y(c5), .yv(cv5), .yr(cr5));
    st_classes #(.PIXELS(64), .CH(32), .K(10), .A(4), .WEIGHTS(2560'h13ce74da0a051be6f914e7e77ffdf9f23b02c2eff623e511030bbb06050acbe523f81567cdfa0af9dd5be3e5ce27d928a02ceb0bdf0321cbf0f626fbcb0d05effefaf72be6fc0afef7aff8f5fcf6f0273ce2f01520d9edf623fc4fe545ffd7fce01b1fd80611d043fc21fe35e5caf330c8ccf2f202090061d8cb0f401a08045ce201c1fdf7ec12e003f30eed38fe08ef3100e3f332edffefd0eeff28bcf363011b31c7f0d1dfef0e27e0deced3e24023054d0c19fc7424eece2efbf407a6efdacbef06f83b498ce2d9f62c26e2e8f5e410dd2af2ceef4dcb0049d633301b05ebfefcdfd8fa0320e018fc6b0ee6dd3eaf22320de5f0cdb8e24efc02d90a16023b00efff0ff5061b2631ffd70a075dfdfcd3e0323334f8d9e1eef3f8e1ea23ece62618f5f04bd7390becfbe610f71ad4efe5e918e9e9e30b6139e3f8d0eaf511ec),
        .OFFSETS(320'hffffdcac0000070dfffff4ebfffff20200000d0700001c96000024f000000a4dffffe07ffffffc06)) u_classes (.clk(clk), .rst(rst), .x(c5), .xv(cv5), .xr(cr5),
        .edata(edata), .evalid(evalid), .eready(eready), .best(best), .done(done));
endmodule
