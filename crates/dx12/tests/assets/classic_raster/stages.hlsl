// The HS factor is specialized by the test when compiling HLSL.
#ifndef TESS_FACTOR
#define TESS_FACTOR 4
#endif

struct Position { float4 position : SV_Position; };
struct Varying { float4 position : SV_Position; float value : COLOR0; };
Position vs(uint i : SV_VertexID) {
    Position output;
    const float2 xy[3] = {float2(-0.8,-0.8),float2(0.8,-0.8),float2(0.0,0.8)};
    output.position = float4(xy[i % 3], 0.5, 1.0);
    return output;
}
[maxvertexcount(6)]
void gs(point Position input[1], inout TriangleStream<Varying> stream) {
    const float2 xy[3] = {float2(-0.25,-0.4),float2(0.25,-0.4),float2(0.0,0.4)};
    for (uint patch=0; patch<2; ++patch) {
        for (uint i=0; i<3; ++i) {
            Varying output;
            output.position = float4(xy[i]+float2(patch ? 0.5 : -0.5,0.0), 0.5, 1.0);
            output.value = patch ? 1.0 : 0.5;
            stream.Append(output);
        }
        stream.RestartStrip();
    }
}
struct Factors { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
Factors patch_constants(InputPatch<Position,3> patch) {
    Factors factors;
    factors.edges[0] = factors.edges[1] = factors.edges[2] = TESS_FACTOR;
    factors.inside = TESS_FACTOR;
    return factors;
}
[domain("tri")][partitioning("integer")][outputtopology("triangle_cw")]
[outputcontrolpoints(3)][patchconstantfunc("patch_constants")]
Position hs(InputPatch<Position,3> patch, uint i : SV_OutputControlPointID) { return patch[i]; }
[domain("tri")]
Varying ds(Factors factors, float3 uvw : SV_DomainLocation, const OutputPatch<Position,3> patch) {
    Varying output;
    output.position = uvw.x * patch[0].position + uvw.y * patch[1].position + uvw.z * patch[2].position;
    output.value = 27.0 * uvw.x * uvw.y * uvw.z;
    return output;
}
float4 ps(Varying input) : SV_Target { return float4(input.value, 0.25, 0.0, 1.0); }

[maxvertexcount(3)]
void gs_triangle(triangle Varying input[3], inout TriangleStream<Varying> stream)
{
    for (uint i = 0; i < 3; ++i) {
        Varying output = input[i];
        output.value *= 0.5;
        stream.Append(output);
    }
}

[maxvertexcount(3)]
void gs_adjacency(lineadj Position input[4], inout TriangleStream<Varying> stream)
{
    const float2 xy[3] = {float2(-0.5,-0.5), float2(0.5,-0.5), float2(0,0.5)};
    for (uint i = 0; i < 3; ++i) {
        Varying output;
        output.position = float4(xy[i], 0.5, 1.0);
        output.value = 1.0;
        stream.Append(output);
    }
}
