// Rebuild the precompiled fixture with:
// dxc -T vs_6_0 -E vertex -Qstrip_debug -Qstrip_reflect -Fo primitive_index_vertex.dxil primitive_index.hlsl
// dxc -T ps_6_0 -E pixel -Qstrip_debug -Qstrip_reflect -Fo primitive_index.dxil primitive_index.hlsl

float4 vertex(uint index : SV_VertexID) : SV_Position {
    static const float2 positions[6] = {
        float2(-1.0, -1.0), float2(0.0, -1.0), float2(-1.0, 1.0),
        float2(0.0, -1.0), float2(1.0, -1.0), float2(0.0, 1.0),
    };
    return float4(positions[index], 0.0, 1.0);
}

float4 pixel(uint primitive : SV_PrimitiveID) : SV_Target {
    return primitive == 0 ? float4(1.0, 0.0, 0.0, 1.0)
         : primitive == 1 ? float4(0.0, 1.0, 0.0, 1.0)
         : float4(0.0, 0.0, 1.0, 1.0);
}
