// Regenerate the stripped raster fixtures with:
// dxc -T vs_6_0 -E vs_main -Qstrip_debug -Qstrip_reflect -Fo vertex.dxil stages.hlsl
// dxc -T ps_6_0 -E fs_main -Qstrip_debug -Qstrip_reflect -Fo fragment.dxil stages.hlsl

RWByteAddressBuffer output : register(u3, space0);
Texture2D<float4> colors[2] : register(t5, space0);
SamplerState color_sampler : register(s7, space0);
cbuffer Position : register(b9, space0) { float x; };

[numthreads(1, 1, 1)]
void cs_main() { output.Store(0, 1); }

float4 vs_main(uint vertex : SV_VertexID) : SV_POSITION {
    float px = vertex == 1 ? 3.0 : -1.0;
    return float4(px + x, vertex == 2 ? 3.0 : -1.0, 0.0, 1.0);
}

float4 fs_main() : SV_TARGET {
    return colors[1].SampleLevel(color_sampler, float2(0.5, 0.5), 0.0);
}
