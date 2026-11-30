// Regenerate with:
// dxc -T ms_6_5 -E main -Qstrip_debug -Qstrip_reflect -Fo mesh_incompatible_payload.dxil mesh_incompatible_payload.hlsl

struct Payload {
    uint value;
    uint incompatible_extra;
};

struct Vertex {
    float4 position : SV_Position;
};

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(
    in payload Payload payload,
    out vertices Vertex vertices[3],
    out indices uint3 triangles[1]
) {
    vertices[0].position = float4(0.0, 0.0, 0.0, 1.0);
    vertices[1].position = float4(0.0, 0.0, 0.0, 1.0);
    vertices[2].position = float4(0.0, 0.0, 0.0, 1.0);
    triangles[0] = uint3(0, 0, 0);
    SetMeshOutputCounts(0, 0);
}
