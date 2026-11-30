// Native DX12 classic-stage demo. TESS_FACTOR is specialized by the pipeline.
#ifndef TESS_FACTOR
#define TESS_FACTOR 4
#endif
struct Position { float4 position : SV_Position; };
struct Varying { float4 position : SV_Position; float value : COLOR0; };
Position vs(uint i : SV_VertexID) {
    Position o; const float2 p[3] = { float2(-0.8,-0.8), float2(0.8,-0.8), float2(0.0,0.8) };
    o.position = float4(p[i % 3], 0.5, 1.0); return o;
}
struct Factors { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
Factors patch_constants(InputPatch<Position,3> patch) {
    Factors f; f.edges[0] = f.edges[1] = f.edges[2] = TESS_FACTOR; f.inside = TESS_FACTOR; return f;
}
[domain("tri")][partitioning("integer")][outputtopology("triangle_cw")]
[outputcontrolpoints(3)][patchconstantfunc("patch_constants")]
Position hs(InputPatch<Position,3> patch, uint i : SV_OutputControlPointID) { return patch[i]; }
[domain("tri")]
Varying ds(Factors f, float3 uvw : SV_DomainLocation, const OutputPatch<Position,3> patch) {
    Varying o; o.position = uvw.x*patch[0].position + uvw.y*patch[1].position + uvw.z*patch[2].position;
    o.value = 27.0 * uvw.x * uvw.y * uvw.z; return o;
}
[maxvertexcount(3)]
void gs(triangle Varying input[3], inout TriangleStream<Varying> stream) {
    for (uint i=0; i<3; ++i) { Varying o=input[i]; o.value*=0.5; stream.Append(o); }
}
float4 ps(Varying input) : SV_Target { return float4(input.value, 0.25, 0.0, 1.0); }
