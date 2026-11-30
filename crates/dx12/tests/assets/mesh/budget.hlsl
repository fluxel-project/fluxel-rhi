// dxc -T ms_6_5 -E mesh -Qstrip_debug -Qstrip_reflect -Fo budget.ms.dxil budget.hlsl
// dxc -T as_6_5 -E task -Qstrip_debug -Qstrip_reflect -Fo budget.as.dxil budget.hlsl
// The mesh compile fails validation with -D PAYLOAD_WORDS=4096 (48 KiB combined).

#ifndef PAYLOAD_WORDS
#define PAYLOAD_WORDS 3840
#endif

struct Payload {
    uint words[PAYLOAD_WORDS];
};

struct Vertex {
    float4 position : SV_Position;
    float4 a0 : TEXCOORD0;
    float4 a1 : TEXCOORD1;
    float4 a2 : TEXCOORD2;
    float4 a3 : TEXCOORD3;
    float4 a4 : TEXCOORD4;
    float4 a5 : TEXCOORD5;
    float4 a6 : TEXCOORD6;
};

[numthreads(1, 1, 1)]
void task() {
    Payload payload;
    payload.words[0] = 37;
    DispatchMesh(1, 1, 1, payload);
}

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void mesh(
    uint3 group : SV_GroupID,
    in payload Payload payload,
    out vertices Vertex vertices[256],
    out indices uint3 triangles[1]
) {
    float value = float(payload.words[group.x % PAYLOAD_WORDS]);
    bool visible = value == 37.0;
    SetMeshOutputCounts(visible ? 3 : 0, visible ? 1 : 0);
    if (!visible) return;

    const float2 positions[3] = {float2(-1, -1), float2(0, 1), float2(1, -1)};
    for (uint i = 0; i < 3; ++i) {
        vertices[i].position = float4(positions[i], 0.0, 1.0);
        vertices[i].a0 = value;
        vertices[i].a1 = value + 1;
        vertices[i].a2 = value + 2;
        vertices[i].a3 = value + 3;
        vertices[i].a4 = value + 4;
        vertices[i].a5 = value + 5;
        vertices[i].a6 = value + 6;
    }
    triangles[0] = uint3(0, 1, 2);
}
