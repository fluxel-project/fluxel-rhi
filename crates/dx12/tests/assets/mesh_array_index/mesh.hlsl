// dxc -T ms_6_5 -E main -Qstrip_debug -Qstrip_reflect -Fo mesh.dxil mesh.hlsl
// Add -D BASELINE_ARRAY_INDEX=1 and use mesh_baseline.dxil for the baseline.
struct Vertex {
    float4 position : SV_Position;
    float4 color : COLOR0;
};

struct Primitive {
    uint layer : SV_RenderTargetArrayIndex;
};

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(
    uint3 group_id : SV_GroupID,
    out vertices Vertex vertices[3],
    out primitives Primitive primitives[1],
    out indices uint3 triangles[1]) {
    SetMeshOutputCounts(3, 1);
    float4 color = group_id.x == 0
        ? float4(1.0, 0.0, 0.0, 1.0)
        : float4(0.0, 1.0, 0.0, 1.0);
    vertices[0].position = float4(-1.0, -1.0, 0.0, 1.0);
    vertices[1].position = float4(0.0, 1.0, 0.0, 1.0);
    vertices[2].position = float4(1.0, -1.0, 0.0, 1.0);
    vertices[0].color = color;
    vertices[1].color = color;
    vertices[2].color = color;
#ifdef BASELINE_ARRAY_INDEX
    primitives[0].layer = 7;
#else
    primitives[0].layer = group_id.x + 7;
#endif
    triangles[0] = uint3(0, 1, 2);
}
