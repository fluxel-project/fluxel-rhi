// Rebuild the precompiled fixtures with:
// dxc -T ps_6_0 -E pixel -Qstrip_debug -Qstrip_reflect -Fo dual_source_alpha.dxil dual_source_alpha.hlsl
// dxc -T vs_6_0 -E vertex -Qstrip_debug -Qstrip_reflect -Fo dual_source_alpha_vertex.dxil dual_source_alpha.hlsl

float4 vertex(uint index : SV_VertexID) : SV_Position {
    return float4(index == 1 ? 3.0 : -1.0, index == 2 ? 3.0 : -1.0, 0, 1);
}

struct Sources {
    float4 first : SV_Target0;
    float4 second : SV_Target1;
};

Sources pixel() {
    Sources output;
    output.first = float4(1, 0, 0.5, 0.5);
    output.second = float4(0.75, 0.125, 0.875, 0.25);
    return output;
}
