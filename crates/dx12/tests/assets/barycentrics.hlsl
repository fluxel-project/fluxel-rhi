float4 position(uint index) {
    static const float4 vertices[3] = {
        float4(-0.75, 0.75, 0.5, 1.0),
        float4(1.5, 1.5, 1.0, 2.0),
        float4(-3.0, -3.0, 2.0, 4.0),
    };
    return vertices[index];
}

float4 vs(uint index : SV_VertexID) : SV_Position {
    return position(index);
}

struct Vertex { float4 pos : SV_Position; };

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void ms(out vertices Vertex v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    v[0].pos = position(0);
    v[1].pos = position(1);
    v[2].pos = position(2);
    t[0] = uint3(0, 1, 2);
}

struct Weights {
    float4 perspective : SV_Target0;
    float4 affine : SV_Target1;
};

Weights ps(float3 perspective : SV_Barycentrics0,
           noperspective float3 affine : SV_Barycentrics1) {
    Weights result;
    result.perspective = float4(perspective, 1);
    result.affine = float4(affine, 1);
    return result;
}
