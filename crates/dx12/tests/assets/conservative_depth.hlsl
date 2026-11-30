// Rebuild with:
// dxc -T vs_6_0 -E vertex -Qstrip_debug -Qstrip_reflect -Fo conservative_depth_vertex.dxil conservative_depth.hlsl
// dxc -T ps_6_0 -E greater -Qstrip_debug -Qstrip_reflect -Fo conservative_depth_greater.dxil conservative_depth.hlsl
// dxc -T ps_6_0 -E less -Qstrip_debug -Qstrip_reflect -Fo conservative_depth_less.dxil conservative_depth.hlsl
// dxc -T ps_6_0 -E raster_depth -Qstrip_debug -Qstrip_reflect -Fo conservative_depth_raster.dxil conservative_depth.hlsl
// dxc -T ps_6_0 -E discard_output -Qstrip_debug -Qstrip_reflect -Fo conservative_depth_discard.dxil conservative_depth.hlsl

RWByteAddressBuffer writes : register(u0);

float4 vertex(uint vertex_id : SV_VertexID) : SV_Position {
    static const float2 positions[3] = {
        float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0),
    };
    return float4(positions[vertex_id], 0.5, 1.0);
}

struct ConservativeOutput {
    float4 color : SV_Target;
    float depth : SV_DepthGreaterEqual;
};

ConservativeOutput greater(noperspective centroid float4 position : SV_Position) {
    ConservativeOutput output;
    output.color = float4(1.0, 0.0, 0.0, 1.0);
    output.depth = position.z + 0.25;
    return output;
}

struct ConservativeLessOutput {
    float4 color : SV_Target;
    float depth : SV_DepthLessEqual;
};

ConservativeLessOutput less(noperspective centroid float4 position : SV_Position) {
    ConservativeLessOutput output;
    output.color = float4(0.0, 1.0, 0.0, 1.0);
    output.depth = position.z - 0.25;
    return output;
}

float4 raster_depth() : SV_Target {
    return float4(0.0, 0.0, 1.0, 1.0);
}

ConservativeOutput discard_output(noperspective centroid float4 position : SV_Position) {
    ConservativeOutput output;
    output.color = float4(0.0, 0.0, 1.0, 1.0);
    output.depth = position.z + 0.25;
    if (all(uint2(position.xy) == uint2(4, 4))) {
        writes.Store(0, asuint(position.z));
    }
    if (position.x < 8) {
        discard;
    }
    return output;
}
