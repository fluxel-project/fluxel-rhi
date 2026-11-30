// dxc -T ms_6_5 -E main -Qstrip_debug -Qstrip_reflect -Fo line.dxil line.hlsl

struct Vertex {
    float4 position : SV_Position;
};

[outputtopology("line")]
[numthreads(1, 1, 1)]
void main(out vertices Vertex endpoints[2], out indices uint2 segments[1]) {
    SetMeshOutputCounts(2, 1);
    endpoints[0].position = float4(-0.75, -0.0625, 0.0, 1.0);
    endpoints[1].position = float4(0.75, -0.0625, 0.0, 1.0);
    segments[0] = uint2(0, 1);
}
