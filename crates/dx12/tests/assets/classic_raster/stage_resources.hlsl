// Combined classic-stage resource visibility fixture.
//
// The three cbuffers intentionally belong to HS, DS, and GS respectively.
// A zero hull factor culls the patch; a factor of four produces visible
// subdivision. The transparent clear colour remains visible outside the patch.

cbuffer HullParameters : register(b0)
{
    float hull_factor;
    float3 hull_padding;
};

cbuffer DomainParameters : register(b1)
{
    float domain_green;
    float3 domain_padding;
};

cbuffer GeometryParameters : register(b2)
{
    float geometry_blue;
    float3 geometry_padding;
};

struct Position
{
    float4 position : SV_Position;
};

struct Varying
{
    float4 position : SV_Position;
    float red : COLOR0;
    float green : COLOR1;
    float blue : COLOR2;
};

Position vs(uint vertex : SV_VertexID)
{
    Position output;
    const float2 xy[3] = {
        float2(-0.8, -0.8),
        float2( 0.8, -0.8),
        float2( 0.0,  0.8),
    };
    output.position = float4(xy[vertex % 3], 0.5, 1.0);
    return output;
}

struct Factors
{
    float edges[3] : SV_TessFactor;
    float inside : SV_InsideTessFactor;
};

Factors patch_constants(InputPatch<Position, 3> patch)
{
    Factors factors;
    // Integer partitioning consumes integral float factors. Zero is the
    // native tessellation cull value; positive values are rounded explicitly
    // so the fixture's uniform has an unambiguous contract.
    float factor = floor(hull_factor + 0.5);
    factors.edges[0] = factor;
    factors.edges[1] = factor;
    factors.edges[2] = factor;
    factors.inside = factor;
    return factors;
}

[domain("tri")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("patch_constants")]
Position hs(InputPatch<Position, 3> patch, uint index : SV_OutputControlPointID)
{
    return patch[index];
}

[domain("tri")]
Varying ds(
    Factors factors,
    float3 uvw : SV_DomainLocation,
    const OutputPatch<Position, 3> patch)
{
    Varying output;
    output.position = uvw.x * patch[0].position
        + uvw.y * patch[1].position
        + uvw.z * patch[2].position;
    output.red = 27.0 * uvw.x * uvw.y * uvw.z;
    output.green = domain_green;
    output.blue = 0.0;
    return output;
}

[maxvertexcount(3)]
void gs(triangle Varying input[3], inout TriangleStream<Varying> stream)
{
    for (uint index = 0; index < 3; ++index)
    {
        Varying output = input[index];
        output.blue = geometry_blue;
        stream.Append(output);
    }
}

float4 ps(Varying input) : SV_Target
{
    return float4(input.red, input.green, input.blue, 1.0);
}
