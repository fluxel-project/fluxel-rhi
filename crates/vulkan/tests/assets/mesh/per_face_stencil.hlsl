struct Vertex { float4 pos : SV_Position; };

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices Vertex v[8], out indices uint3 t[4]) {
    SetMeshOutputCounts(8, 4);
    v[0].pos = float4(-1, -1, 0, 1);
    v[1].pos = float4(0, -1, 0, 1);
    v[2].pos = float4(-1, 1, 0, 1);
    v[3].pos = float4(0, 1, 0, 1);
    v[4].pos = float4(0, -1, 0, 1);
    v[5].pos = float4(1, -1, 0, 1);
    v[6].pos = float4(0, 1, 0, 1);
    v[7].pos = float4(1, 1, 0, 1);
    t[0] = uint3(0, 1, 2);
    t[1] = uint3(2, 1, 3);
    t[2] = uint3(4, 6, 5);
    t[3] = uint3(6, 7, 5);
}
