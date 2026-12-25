// Written by camnet/streaming.py: mnist, profile w25_r32, 1089 clocks per picture. Do not edit.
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
        .WEIGHTS(288'hd17d2311d2bd9b3e5317643a4e96495739ec7203aa5c09cf274659b44aeffc92e95cea92),
        .CONSTANTS(384'h1f9ddbfffffe1ea20e00011c23a68dfffda11e3fc20003841fc62c00015c1e740dffff8f1fc50200029b1ef25200038f)) u_depth0 (.clk(clk), .rst(rst), .x(a0), .xv(av0), .xr(ar0), .y(b0), .yv(bv0), .yr(br0));
    wire [31:0] c0;  wire cv0, cr0;
    st_layer #(.DEPTHWISE(0), .QA(6), .P(8), .F(1), .I(8), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(32),
        .WEIGHTS(256'h455d9293c9a7abcd0f67fab03e75103391d0d4e1a7fcf6e3af004e97c03743d9),
        .CONSTANTS(384'hf4f500000280a0edc00001c0a30a40000020f7a39ffffc50a6ee200002b0ad53800000e0ffc0bfffffa0f567c000016)) u_point0 (.clk(clk), .rst(rst), .x(b0), .xv(bv0), .xr(br0), .y(c0), .yv(cv0), .yr(cr0));
    // layer 2: 8 -> 8 channels, 32 x 32 -> 16 x 16, 18 + 16 multipliers
    wire [287:0] a1;  wire av1, ar1;
    st_window #(.N(32), .W(32), .S(2), .C(6), .Q(4)) u_window1 (.clk(clk), .rst(rst), .d(c0), .dv(cv0), .dr(cr0), .q(a1), .qv(av1), .qr(ar1));
    wire [31:0] b1;  wire bv1, br1;
    st_layer #(.DEPTHWISE(1), .SHARED(0), .FOLDED(0), .P(2), .F(4), .I(9), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(288),
        .WEIGHTS(288'hf9e9f6375119563565a9e4c950b037003027575242ef031f75f42f320573264aeeccbb9e),
        .CONSTANTS(384'he6d7e00000d0e4bb60000070e6048000044137bcdffffe20e2997ffffd313cd8600002613d99e00000a133b5c00010e)) u_depth1 (.clk(clk), .rst(rst), .x(a1), .xv(av1), .xr(ar1), .y(b1), .yv(bv1), .yr(br1));
    wire [31:0] c1;  wire cv1, cr1;
    st_layer #(.DEPTHWISE(0), .QA(4), .P(2), .F(4), .I(8), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(32),
        .WEIGHTS(256'h4dc0117e0fb6c0797fc227d24700fde4d4ce64990029403d76dcfce99590a96e),
        .CONSTANTS(384'hf9c9400002d1328ac0000c10f57bdffffd60ab769fffff60e2e8c00006c0aa9940000260e47940000700eb11e000081)) u_point1 (.clk(clk), .rst(rst), .x(b1), .xv(bv1), .xr(br1), .y(c1), .yv(cv1), .yr(cr1));
    // layer 3: 8 -> 16 channels, 16 x 16 -> 16 x 16, 18 + 32 multipliers
    wire [71:0] a2;  wire av2, ar2;
    st_fold #(.N(16), .C(8), .P(2), .A(4)) u_window2 (.clk(clk), .rst(rst), .d(c1), .dv(cv1), .dr(cr1), .q(a2), .qv(av2), .qr(ar2));
    wire [31:0] b2;  wire bv2, br2;
    st_layer #(.DEPTHWISE(1), .SHARED(0), .FOLDED(1), .P(2), .F(4), .I(9), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(72),
        .WEIGHTS(288'h521e259d1545e9041009974556431f7254100556473d9ab1fe1037652525755012a27147),
        .CONSTANTS(384'hf2f9e0000260f6f9dfffffa0e6cb20000240eef25ffffbd0e9173ffffef0ea99e00003013dae9ffffce0e3c97ffffc3)) u_depth2 (.clk(clk), .rst(rst), .x(a2), .xv(av2), .xr(ar2), .y(b2), .yv(bv2), .yr(br2));
    wire [63:0] c2;  wire cv2, cr2;
    st_layer #(.DEPTHWISE(0), .QA(6), .P(4), .F(4), .I(8), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(32),
        .WEIGHTS(512'he0f1af27c1515d74f7ff0e4f9f7e229df1010e7f142b1d7eca91e4ef9c7040566771ed0e0d93aef3d69e0114f003307ef64e75e9e9cf7f3e7d071c5d0ecd9cd1),
        .CONSTANTS(768'hb167e0000110fa16e00000d0ae1000000070fd0320000300bcf9bfffff80a402c0000020a137800002b0eeef1ffffd70a64b3ffffce0aa8ca0000280adcd60000120b88effffff20a3f09ffffce0a26c80000230a60c1ffffe80a7168000045)) u_point2 (.clk(clk), .rst(rst), .x(b2), .xv(bv2), .xr(br2), .y(c2), .yv(cv2), .yr(cr2));
    // layer 4: 16 -> 16 channels, 16 x 16 -> 8 x 8, 9 + 16 multipliers
    wire [575:0] a3;  wire av3, ar3;
    st_window #(.N(16), .W(64), .S(2), .C(5), .Q(4)) u_window3 (.clk(clk), .rst(rst), .d(c2), .dv(cv2), .dr(cr2), .q(a3), .qv(av3), .qr(ar3));
    wire [63:0] b3;  wire bv3, br3;
    st_layer #(.DEPTHWISE(1), .SHARED(0), .FOLDED(0), .P(1), .F(16), .I(9), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(576),
        .WEIGHTS(576'h3656752546fbfcd9ad9cfbe0e10b9d9b090330acdb99c22f64e73e745ce211114367566199aec90eb66277132dcec9a99dfd27fe0edcf2726735325357273f167376374e99ea9fba),
        .CONSTANTS(768'h126fcc0000100e6cf20000600e7fd600007113d66e00009c12610c0000f2134f9a00000a0ae725ffffec0e54a200000613adbc00009a0e723000000b133a1400008f0f9cca0000040e0e2e000016132832000017123ffbffffc90e4fd2000097)) u_depth3 (.clk(clk), .rst(rst), .x(a3), .xv(av3), .xr(ar3), .y(b3), .yv(bv3), .yr(br3));
    wire [63:0] c3;  wire cv3, cr3;
    st_layer #(.DEPTHWISE(0), .QA(4), .P(1), .F(16), .I(16), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(64),
        .WEIGHTS(1024'h70df46f55ed0910254f09607ef13d32b61030f0d0fb2dbe99932c0e0c0b254919f2a5b3f0d1c4a4f0f13f2f30ff307f09c1c1cd52ed3e70573175919b92c01b396e05b1ced400312012eb9d19e62b939e391bad9519fbd0b5d12f9fcf2cfd050fef022f4c6bf70212193a5ffbef10b12d901c3e937d02b44aa2909e2d2f12023),
        .CONSTANTS(768'heca21ffffd80ee7c1fffffd0f3c4e00005c0e4dae0000660e435000004e0f0d63fffff40ed8dc00002a0f1e5dfffff90ebd240000200ee3120000860e2fdc0000c20f31e20000280ed5500000050e866e0000690ed06400003f0f4cec000046)) u_point3 (.clk(clk), .rst(rst), .x(b3), .xv(bv3), .xr(br3), .y(c3), .yv(cv3), .yr(cr3));
    // layer 5: 16 -> 32 channels, 8 x 8 -> 8 x 8, 9 + 32 multipliers
    wire [35:0] a4;  wire av4, ar4;
    st_fold #(.N(8), .C(16), .P(1), .A(4)) u_window4 (.clk(clk), .rst(rst), .d(c3), .dv(cv3), .dr(cr3), .q(a4), .qv(av4), .qr(ar4));
    wire [63:0] b4;  wire bv4, br4;
    st_layer #(.DEPTHWISE(1), .SHARED(0), .FOLDED(1), .P(1), .F(16), .I(9), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(36),
        .WEIGHTS(576'h31634733fc0f3215473a0ec59c2e2d0ec376ad9ce0f37be2d57e3bbff0254717426075333c0e91bb336b73c1aa9d93ec4159d0164ebb51a7f960e9eac3e152ef011072d24591f451),
        .CONSTANTS(768'hefc95ffffda0ee9b20000010f25d60000500ffccbffffff0f145000003b0fc31a0000060ee6f3ffffd713d647ffffc80ed8b80000850ebebbffffff0f206c0000360ab49800001d0e5ae200000a0a67520000180a54c3fffff10fbbd9ffffeb)) u_depth4 (.clk(clk), .rst(rst), .x(a4), .xv(av4), .xr(ar4), .y(b4), .yv(bv4), .yr(br4));
    wire [127:0] c4;  wire cv4, cr4;
    st_layer #(.DEPTHWISE(0), .QA(4), .P(2), .F(16), .I(16), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(64),
        .WEIGHTS(2048'h2dff49457f01b62ed7f65320124dd04c71100134ed01f5fd2da9f1f24c3ffccc6b300fb7aa2cfd5112339efec43f95c32743e4fac0fedc9170291e10cdee000001454510d7103d50c7c0d50e41fff02cc222dacf0fd097fcec241c3553d44d9005f50f9302fdd0eb776e531dfe614b0ded04dd917f0fc7d9fe0e02fe2110e95d3e29beb242b0e36e9a031cba54434a31763def5fb92ff7a377994539f4f1405fe2dccaf37022ef1defd0ed536b32d2f9f7bc3202329f49ddd32011cefad929dd47291f4dc3def0e794dd051d41f02333f2ef2c0b33d57de67e0020340e0fec117611dee9e40ef5f0b402a4d43e57c341e7fbd249ecf352c2d915d79cf3df49d1),
        .CONSTANTS(1536'ha4e7dffffdb0fc431ffffea0b3b37fffff30f70bc00001c0f88ba0000190f30b200001b0f73ac0000070a43f80000110a2cd9ffffcd0f4f180000030ee8e7ffffee0fecc7ffffe00b15220000040f0a9fffffc00f6869ffffda0aa9fa0000090fe45c0000040fd5a1ffffdd0f0827fffff90ea749ffffe40a77c20000000aa69bffffef0f523e0000170a09be00003f0a608e00000d0f7245ffffcf0a3de7ffffdc0ae29e00000c0f1757ffffdb0fb69dffffd60a109a00000d0a2862000030)) u_point4 (.clk(clk), .rst(rst), .x(b4), .xv(bv4), .xr(br4), .y(c4), .yv(cv4), .yr(cr4));
    // layer 6: 32 -> 32 channels, 8 x 8 -> 8 x 8, 18 + 64 multipliers
    wire [71:0] a5;  wire av5, ar5;
    st_fold #(.N(8), .C(32), .P(2), .A(4)) u_window5 (.clk(clk), .rst(rst), .d(c4), .dv(cv4), .dr(cr4), .q(a5), .qv(av5), .qr(ar5));
    wire [127:0] b5;  wire bv5, br5;
    st_layer #(.DEPTHWISE(1), .SHARED(0), .FOLDED(1), .P(2), .F(16), .I(9), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(72),
        .WEIGHTS(1152'hddacdace9ddda0caf9abcdf97763122147379ba9bcee0719eeb9e7734521443327414557915f33147335e0399974764734c53943e45d9dabecbdbcebe10bd9735425320645735626725726537323223327715734d259c920e314655cf2ca9aebcedab9c32024637fd90eded01fb22931b746747557c9b99e9adce0fefab9715505627ceeafb9dccfe0fd009de9debbdc),
        .CONSTANTS(1536'heb3860000670f74560000750f79e40000160aad57ffffc80f2eda0000590a09e00000180fd49dfffff30f7319ffffdc0eaf6fffffca0b27adffffef06be07fffff50fa097ffffe20f3bba0000570b1c340000320b1361ffffed0fce17ffffdc0e6f25ffffa90fc12bfffff40edd35ffffd30b5e7bffffff0a1203fffff70fcda60000470f94a1ffffdc0b5b240000280aca3c0000150eebbfffffd40eef3e0000550edf280000760a06dfffffea0fda6400004e0a81400000350f14fe000068)) u_depth5 (.clk(clk), .rst(rst), .x(a5), .xv(av5), .xr(ar5), .y(b5), .yv(bv5), .yr(br5));
    wire [127:0] c5;  wire cv5, cr5;
    st_layer #(.DEPTHWISE(0), .QA(4), .P(2), .F(16), .I(32), .G(1), .AI(4), .AO(4), .WB(4), .SB(16), .XW(128),
        .WEIGHTS(4096'h22d1c030fb044d90fc430e0c12ff292e01ebfdfbd10b01c60ce10e0cd5d11fd12e0ba901b2d12bf0d3111f1a101de3c0b32ae92c9f111551051befe9dd1bdd9d403f2bb2eda2eeaff4105b411f73ccbc002ec0badf0eb7edee32d37f0c244df39e1c0242f1fc02f314e13e1f2f2eaddb1010f1dc0e02cdfcf222e37f4912200e91f9426effd312af4e511f1fe0f202ee56e3aff90a405f1fca5fc20af5e03254d436af1e16e09d9c0253e00f9c9fbdbdce0bee9ad3ddc3bfd133007dff3640cf925ffd14ef45f30405fb0291111fe0ef92f9eb7ea00f3232f430ef290b0cdfda35e0befbe2efee6ce05fa57b09d25dae020cee34c995fd9501311ebe3050d2bfce412ee0ee15f000f7d912901100ce2d02f1adce0e7c0316b0c20f02c1eccd117ff0cb34cce019d04ee01fd00031e1eea31d3106fa17ed2f3f12b42179dfe2cf0715ebf3ed56011efe03d612e9fdd1ff91da43432eb12ead5f241f1f2c121cb21f14de07041fccf20f233024ca2fcf9fce1fce9dcdbf12c294101dfed2700490c022fd00bd060220d719f19a0f2febcf0a1cce05d20b4c1761b27cf5fd5bcef1f2f1fceeff7021e2f0030223db1ef022b41490d9ecc2c09c9f51f2dd97beed5d24027f21f176032dfadee590b49f0d20610f9d0fe0bdebcddb0ee03cf3b0fc5d52e02c65f29febbe69f110fe0dc0d97d5fcd643027e9c0ce7a0ed13d03a21),
        .CONSTANTS(1536'ha8f1400001b0f22a40000610f59c200005f0e3d360000780eb86e0000510f0f7600002f0efeba0000360fc2c40000110a42100000120a17800000100f6cc80000050fdb3000002f0e90bc00000d0e3f080000570e06040000210f07da00007c0fef4a00004b0a41040000390fb30200003a0e77b80000100e915200000d0a973e0000090a004a00001c0a6faa00008d0ea8d40000690fd42a0000520a1d97fffff80f22b20000700ec9100000050a43f60000700f77da0000430f165600000a)) u_point5 (.clk(clk), .rst(rst), .x(b5), .xv(bv5), .xr(br5), .y(c5), .yv(cv5), .yr(cr5));
    st_classes #(.PIXELS(64), .CH(32), .K(10), .A(4), .WEIGHTS(2560'h28eef7f001f410164ddb02ce0c0df32ee4fec9280b7e00d6f80b0de5f8bb06f34a230af4f9eaf6de104ef51bf8f7f607ea14fad6e80dd931f0d3f432f728dce5d3eaf911f5f9f2dee90000004cfbde1377cbf11514cce52640daea1135fbe430f439f40fd302fced31e3e7e6060805ec1b0df406e4f7e0b019fee105143d3462e2c9f8ebf8100b1df2db7f0bf8e5ffdcfdeeff02fbf029f2efdefd34dd210df22df608e62405d618c811efe70ce40c30f9d9551c08ce12f3dc26ee08020749d7f8ee1c320e1b082ce23bd61dde343ee7daf50d0415f8dcde1fdc01cbfe090604ebfb331af9bd38ccdbd00cc1e622f4f5f32febd9e207182ffe56fde7d3fef6e808fed6eff102fc010821f7fcf2ef00daef4f03f929060ef3d3024d032cd6cee5cd26edf12c38f01308dcda64f0e9fa09efdb0bf3f3ef263e0411ffe1ebe0e5fd),
        .OFFSETS(320'h28effffe74dfffff8c7ffffedec00000e43000009a1fffff444000025df0000057ffffff7f0)) u_classes (.clk(clk), .rst(rst), .x(c5), .xv(cv5), .xr(cr5),
        .edata(edata), .evalid(evalid), .eready(eready), .best(best), .done(done));
endmodule
