// dxc -T ps_6_0 -E fragment_main -Qstrip_debug -Qstrip_reflect -Fo early_depth.dxil early_depth.hlsl
RWByteAddressBuffer writes : register(u0);

[earlydepthstencil]
float4 fragment_main(float4 position : SV_Position) : SV_Target {
    uint x = (uint)position.x;
    writes.Store(4 * ((uint)position.y * 8 + x), 1);
    if (x < 6) {
        discard;
    }
    return float4(1, 0, 0, 1);
}
