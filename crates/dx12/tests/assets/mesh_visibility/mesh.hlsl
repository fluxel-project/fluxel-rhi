// Regenerate with:
// dxc -T ms_6_5 -E main -Qstrip_debug -Qstrip_reflect -Fo mesh.dxil mesh.hlsl

struct Payload {
    uint value;
};

struct Vertex {
    float4 position : SV_Position;
};

ByteAddressBuffer values : register(t0);

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(
    in payload Payload payload,
    out vertices Vertex vertices[3],
    out indices uint3 triangles[1]
) {
    bool valid = values.Load(0) == 37u && payload.value == 37u;
    SetMeshOutputCounts(valid ? 3 : 0, valid ? 1 : 0);
    if (!valid) {
        return;
    }
    vertices[0].position = float4(-1.0, -1.0, 0.0, 1.0);
    vertices[1].position = float4(0.0, 1.0, 0.0, 1.0);
    vertices[2].position = float4(1.0, -1.0, 0.0, 1.0);
    triangles[0] = uint3(0, 1, 2);
}
