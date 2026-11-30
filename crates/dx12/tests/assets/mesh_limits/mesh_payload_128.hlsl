// Regenerate with:
// dxc -T ms_6_5 -E main -Qstrip_debug -Qstrip_reflect -Fo mesh_payload_128.dxil mesh_payload_128.hlsl

struct Payload {
    uint value;
};

struct Vertex {
    float4 position : SV_Position;
};

[outputtopology("triangle")]
[numthreads(128, 1, 1)]
void main(
    uint group_index : SV_GroupIndex,
    in payload Payload payload,
    out vertices Vertex vertices[3],
    out indices uint3 triangles[1]
) {
    SetMeshOutputCounts(3, 1);
    if (group_index == 0 && payload.value == 1) {
        vertices[0].position = float4(-1, -1, 0, 1);
        vertices[1].position = float4(0, 1, 0, 1);
        vertices[2].position = float4(1, -1, 0, 1);
        triangles[0] = uint3(0, 1, 2);
    }
}
